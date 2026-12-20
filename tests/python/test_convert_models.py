from contextlib import redirect_stdout
import importlib.util
import io
import json
import struct
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import gguf


CONVERTER_PATH = (
    Path(__file__).resolve().parents[2]
    / "tools-py"
    / "acestep_models_converter"
    / "acestep_convert_models.py"
)
SPEC = importlib.util.spec_from_file_location("convert_models", CONVERTER_PATH)
convert_models = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = convert_models
SPEC.loader.exec_module(convert_models)


def write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    header = {}
    payload = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        start = len(payload)
        payload.extend(raw)
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [start, len(payload)],
        }
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * ((8 - len(encoded) % 8) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)


class ConvertModelsTests(unittest.TestCase):
    def test_converts_sharded_checkpoint_to_readable_gguf(self) -> None:
        spec = next(
            item for item in convert_models.MODEL_SPECS
            if item.name == "acestep-v15-xl-base"
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_dir = root / "models" / "py"
            model_dir = input_dir / spec.relative_path
            model_dir.mkdir(parents=True)
            (model_dir / "config.json").write_text('{"hidden_size":2}', encoding="utf-8")

            first = "model-00001-of-00002.safetensors"
            second = "model-00002-of-00002.safetensors"
            write_safetensors(
                model_dir / first,
                {"weight_a": ("F32", [2, 2], struct.pack("<4f", 1, 2, 3, 4))},
            )
            write_safetensors(
                model_dir / second,
                {"weight_b": ("F32", [2, 2], struct.pack("<4f", 5, 6, 7, 8))},
            )
            (model_dir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"weight_a": first, "weight_b": second}}),
                encoding="utf-8",
            )

            output_dir = root / "models" / "gguf"
            converted = convert_models.convert(
                spec,
                input_dir,
                output_dir,
                force=False,
                quantization=convert_models.BF16,
                quant_name="bf16",
            )

            output_path = output_dir / "dit" / "acestep-v15-xl-base-BF16.gguf"
            self.assertTrue(converted)
            reader = gguf.GGUFReader(output_path)
            try:
                self.assertEqual({tensor.name for tensor in reader.tensors}, {"weight_a", "weight_b"})
            finally:
                reader.data._mmap.close()

    def test_quantizes_eligible_tensor_to_each_supported_gguf_type(self) -> None:
        spec = next(
            item for item in convert_models.MODEL_SPECS
            if item.name == "acestep-v15-base"
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_dir = root / "models" / "py"
            model_dir = input_dir / spec.relative_path
            model_dir.mkdir(parents=True)
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            values = [float(index % 256) / 256 for index in range(256 * 256)]
            write_safetensors(
                model_dir / "model.safetensors",
                {
                    "a.weight": ("F32", [256, 256], struct.pack("<65536f", *values)),
                    "z.small": ("F32", [2], struct.pack("<2f", 1.5, 2.5)),
                    "z.vector": ("F32", [256], struct.pack("<256f", *([1.5] * 256))),
                    "null_condition_emb": (
                        "F32",
                        [1, 1, 256],
                        struct.pack("<256f", *([1.5] * 256)),
                    ),
                },
            )

            output_dir = root / "models" / "gguf"
            quantizations = {
                "q8_0": convert_models.QUANTIZATIONS["q8_0"],
            }
            quantizer = convert_models.find_native_quantizer()
            if quantizer is not None:
                quantizations.update({
                    name: convert_models.QUANTIZATIONS[name]
                    for name in ("q4_k", "q5_k", "q6_k")
                })
            for quant_name, quant_type in quantizations.items():
                with self.subTest(quantization=quant_name):
                    self.assertTrue(
                        convert_models.convert(
                            spec,
                            input_dir,
                            output_dir,
                            False,
                            quant_type,
                            quant_name,
                            quantizer,
                        )
                    )

                    reader = gguf.GGUFReader(
                        output_dir / "dit" / f"acestep-v15-base-{quant_name.upper()}.gguf"
                    )
                    try:
                        tensors = {tensor.name: tensor for tensor in reader.tensors}
                        self.assertEqual(
                            set(tensors),
                            {"a.weight", "z.small", "z.vector", "null_condition_emb"},
                        )
                        self.assertEqual(tensors["a.weight"].tensor_type, quant_type)
                        self.assertEqual(
                            tuple(int(dim) for dim in tensors["a.weight"].shape[:2]),
                            (256, 256),
                        )
                        self.assertTrue(
                            all(int(dim) == 1 for dim in tensors["a.weight"].shape[2:])
                        )
                        self.assertEqual(
                            tensors["null_condition_emb"].tensor_type,
                            convert_models.BF16,
                        )
                        self.assertEqual(
                            tensors["null_condition_emb"].data.view("<u2").reshape(-1).tolist(),
                            [0x3FC0] * 256,
                        )
                        self.assertEqual(
                            tensors["null_condition_emb"].data.view("<u2").size,
                            256,
                        )
                        self.assertEqual(tensors["z.small"].tensor_type, convert_models.BF16)
                        small_tensor = tensors["z.small"]
                        self.assertEqual(
                            small_tensor.data.view("<u2").reshape(-1).tolist(),
                            [0x3FC0, 0x4020],
                        )
                        vector_type = (
                            convert_models.QUANTIZATIONS["q8_0"]
                            if quant_name == "q8_0"
                            else convert_models.BF16
                        )
                        self.assertEqual(tensors["z.vector"].tensor_type, vector_type)
                        if quant_name != "q8_0":
                            self.assertEqual(
                                tensors["z.vector"].data.view("<u2").reshape(-1).tolist(),
                                [0x3FC0] * 256,
                            )
                    finally:
                        reader.data._mmap.close()

    def test_rejects_unsupported_tensor_dtype_before_creating_output(self) -> None:
        spec = next(
            item for item in convert_models.MODEL_SPECS
            if item.name == "acestep-v15-base"
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_dir = root / "models" / "py"
            model_dir = input_dir / spec.relative_path
            model_dir.mkdir(parents=True)
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            write_safetensors(
                model_dir / "model.safetensors",
                {"weight": ("F8_E4M3", [1], b"\x00")},
            )

            output_dir = root / "models" / "gguf"
            with self.assertRaisesRegex(ValueError, "unsupported dtype F8_E4M3"):
                convert_models.convert(
                    spec,
                    input_dir,
                    output_dir,
                    force=False,
                    quantization=convert_models.BF16,
                    quant_name="bf16",
                )
            self.assertFalse(output_dir.exists())

    def test_rejects_truncated_checkpoint_before_creating_output(self) -> None:
        spec = next(
            item for item in convert_models.MODEL_SPECS
            if item.name == "acestep-v15-base"
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_dir = root / "models" / "py"
            model_dir = input_dir / spec.relative_path
            model_dir.mkdir(parents=True)
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            checkpoint = model_dir / "model.safetensors"
            write_safetensors(
                checkpoint,
                {"weight": ("F32", [2], struct.pack("<2f", 1.0, 2.0))},
            )
            checkpoint.write_bytes(checkpoint.read_bytes()[:-1])

            output_dir = root / "models" / "gguf"
            with self.assertRaisesRegex(ValueError, "extends beyond"):
                convert_models.convert(
                    spec,
                    input_dir,
                    output_dir,
                    False,
                    convert_models.BF16,
                    "bf16",
                )
            self.assertFalse(output_dir.exists())

    def test_native_quantization_requires_built_ggml_tool(self) -> None:
        spec = next(
            item for item in convert_models.MODEL_SPECS
            if item.name == "acestep-v15-base"
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_dir = root / "models" / "py"
            model_dir = input_dir / spec.relative_path
            model_dir.mkdir(parents=True)
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            write_safetensors(
                model_dir / "model.safetensors",
                {"weight": ("F32", [256, 256], bytes(256 * 256 * 4))},
            )

            output_dir = root / "models" / "gguf"
            with patch.object(convert_models, "find_native_quantizer", return_value=None):
                with self.assertRaisesRegex(FileNotFoundError, "requires"):
                    convert_models.convert(
                        spec,
                        input_dir,
                        output_dir,
                        False,
                        convert_models.QUANTIZATIONS["q4_k"],
                        "q4_k",
                    )
            self.assertFalse(
                (output_dir / "dit" / "acestep-v15-base-Q4_K.gguf").exists()
            )

    def test_converts_vae_layout_and_dit_silence_latent(self) -> None:
        vae_spec = next(item for item in convert_models.MODEL_SPECS if item.name == "vae")
        dit_spec = next(
            item for item in convert_models.MODEL_SPECS
            if item.name == "acestep-v15-turbo"
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_dir = root / "models" / "py"
            output_dir = root / "models" / "gguf"

            vae_dir = input_dir / vae_spec.relative_path
            vae_dir.mkdir(parents=True)
            (vae_dir / "config.json").write_text("{}", encoding="utf-8")
            write_safetensors(
                vae_dir / "diffusion_pytorch_model.safetensors",
                {"decoder.weight": ("F32", [2, 2], struct.pack("<4f", 1, 2, 3, 4))},
            )
            self.assertTrue(
                convert_models.convert(
                    vae_spec, input_dir, output_dir, False, convert_models.BF16, "bf16"
                )
            )

            dit_dir = input_dir / dit_spec.relative_path
            dit_dir.mkdir(parents=True)
            (dit_dir / "config.json").write_text('{"is_turbo":true}', encoding="utf-8")
            write_safetensors(
                dit_dir / "model.safetensors",
                {"weight": ("F32", [2, 2], struct.pack("<4f", 1, 2, 3, 4))},
            )
            with zipfile.ZipFile(dit_dir / "silence_latent.pt", "w") as archive:
                archive.writestr("silence_latent/data/0", bytes(64 * 15000 * 4))
            self.assertTrue(
                convert_models.convert(
                    dit_spec, input_dir, output_dir, False, convert_models.BF16, "bf16"
                )
            )

            vae_reader = gguf.GGUFReader(output_dir / "vae" / "vae-BF16.gguf")
            dit_reader = gguf.GGUFReader(
                output_dir / "dit" / "acestep-v15-turbo-BF16.gguf"
            )
            try:
                self.assertEqual({tensor.name for tensor in vae_reader.tensors}, {"decoder.weight"})
                self.assertIn("silence_latent", {tensor.name for tensor in dit_reader.tensors})
            finally:
                vae_reader.data._mmap.close()
                dit_reader.data._mmap.close()

    def test_strips_huggingface_model_prefix_for_text_encoder(self) -> None:
        spec = next(
            item for item in convert_models.MODEL_SPECS
            if item.name == "Qwen3-Embedding-0.6B"
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_dir = root / "models" / "py"
            model_dir = input_dir / spec.relative_path
            model_dir.mkdir(parents=True)
            (model_dir / "config.json").write_text('{"hidden_size":2}', encoding="utf-8")
            write_safetensors(
                model_dir / "model.safetensors",
                {
                    "model.embed_tokens.weight": ("F32", [2, 2], struct.pack("<4f", 1, 2, 3, 4)),
                    "model.layers.0.input_layernorm.weight": ("F32", [2], struct.pack("<2f", 1, 1)),
                    "model.norm.weight": ("F32", [2], struct.pack("<2f", 1, 1)),
                },
            )

            output_dir = root / "models" / "gguf"
            self.assertTrue(
                convert_models.convert(
                    spec, input_dir, output_dir, False, convert_models.BF16, "bf16"
                )
            )

            reader = gguf.GGUFReader(
                output_dir / "text-encoder" / "Qwen3-Embedding-0.6B-BF16.gguf"
            )
            try:
                self.assertEqual(
                    {tensor.name for tensor in reader.tensors},
                    {
                        "embed_tokens.weight",
                        "layers.0.input_layernorm.weight",
                        "norm.weight",
                    },
                )
            finally:
                reader.data._mmap.close()

    def test_lists_native_recommended_stack_preset(self) -> None:
        output = io.StringIO()
        with patch.object(sys, "argv", ["convert_models.py", "--preset", "recommended", "--list"]):
            with redirect_stdout(output):
                self.assertEqual(convert_models.main(), 0)

        listing = output.getvalue()
        self.assertIn("[vae] vae (BF16)", listing)
        self.assertIn("[text-encoder] Qwen3-Embedding-0.6B (Q8_0)", listing)
        self.assertIn("[lm] acestep-5Hz-lm-1.7B (Q8_0)", listing)
        self.assertIn("[dit] acestep-v15-turbo (Q8_0)", listing)

    def test_quantization_names_match_gguf_types(self) -> None:
        self.assertIn("q4_k", convert_models.QUANTIZATIONS)
        self.assertIn("q5_k", convert_models.QUANTIZATIONS)
        self.assertNotIn("q4_k_m", convert_models.QUANTIZATIONS)
        self.assertNotIn("q5_k_m", convert_models.QUANTIZATIONS)


if __name__ == "__main__":
    unittest.main()
