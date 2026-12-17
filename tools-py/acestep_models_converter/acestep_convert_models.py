#!/usr/bin/env python3
"""Convert ACE-Step Python checkpoints to the GGUF layout used by this project."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import gguf


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / ".models" / "py"
DEFAULT_OUTPUT = PROJECT_ROOT / ".models" / "gguf"
BF16 = gguf.GGMLQuantizationType.BF16
QUANTIZATIONS = {
    "bf16": BF16,
    "q8_0": gguf.GGMLQuantizationType.Q8_0,
    "q4_k": gguf.GGMLQuantizationType.Q4_K,
    "q5_k": gguf.GGMLQuantizationType.Q5_K,
    "q6_k": gguf.GGMLQuantizationType.Q6_K,
}
NATIVE_QUANTIZATIONS = {"q4_k", "q5_k", "q6_k"}
QUANTIZER_NAME = "acestep-gguf-quantize.exe" if os.name == "nt" else "acestep-gguf-quantize"
SUPPORTED_DTYPES = {"BF16", "F16", "F32"}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    role: str
    relative_path: str


MODEL_SPECS = (
    ModelSpec("acestep-5Hz-lm-0.6B", "lm", "lm-0.6B"),
    ModelSpec("acestep-5Hz-lm-1.7B", "lm", "core/acestep-5Hz-lm-1.7B"),
    ModelSpec("acestep-5Hz-lm-4B", "lm", "lm-4B"),
    ModelSpec("acestep-v15-turbo", "dit", "core/acestep-v15-turbo"),
    ModelSpec("acestep-v15-base", "dit", "dit-base"),
    ModelSpec("acestep-v15-sft", "dit", "dit-sft"),
    ModelSpec("acestep-v15-turbo-shift1", "dit", "dit-shift1"),
    ModelSpec("acestep-v15-turbo-shift3", "dit", "dit-shift3"),
    ModelSpec("acestep-v15-turbo-continuous", "dit", "dit-continuous"),
    ModelSpec("acestep-v15-xl-base", "dit", "dit-xl-base"),
    ModelSpec("acestep-v15-xl-sft", "dit", "dit-xl-sft"),
    ModelSpec("acestep-v15-xl-turbo", "dit", "dit-xl-turbo"),
    ModelSpec("Qwen3-Embedding-0.6B", "text-encoder", "core/Qwen3-Embedding-0.6B"),
    ModelSpec("vae", "vae", "core/vae"),
)

PRESETS: dict[str, tuple[tuple[str, str], ...]] = {
    "recommended": (
        ("vae", "bf16"),
        ("Qwen3-Embedding-0.6B", "q8_0"),
        ("acestep-5Hz-lm-1.7B", "q8_0"),
        ("acestep-v15-turbo", "q8_0"),
    ),
    "studio": (
        ("vae", "bf16"),
        ("Qwen3-Embedding-0.6B", "q8_0"),
        ("acestep-5Hz-lm-4B", "q8_0"),
        ("acestep-v15-base", "q8_0"),
    ),
    "xl-studio": (
        ("vae", "bf16"),
        ("Qwen3-Embedding-0.6B", "bf16"),
        ("acestep-5Hz-lm-4B", "q8_0"),
        ("acestep-v15-xl-base", "q8_0"),
    ),
    "lite": (
        ("vae", "bf16"),
        ("Qwen3-Embedding-0.6B", "q8_0"),
        ("acestep-5Hz-lm-0.6B", "q8_0"),
        ("acestep-v15-turbo", "q4_k"),
    ),
}


def log(tag: str, message: str) -> None:
    print(f"[{tag}] {message}", file=sys.stderr, flush=True)


def find_native_quantizer(explicit: Path | None = None) -> Path | None:
    configured = explicit or (
        Path(os.environ["ACESTEP_GGUF_QUANTIZER"])
        if os.environ.get("ACESTEP_GGUF_QUANTIZER")
        else None
    )
    if configured is not None:
        path = configured.expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"native GGUF quantizer not found: {path}")
        return path

    installed = shutil.which(QUANTIZER_NAME)
    if installed:
        return Path(installed).resolve()

    build_root = PROJECT_ROOT / ".builds"
    build_dirs = (
        sorted(path for path in build_root.iterdir() if path.is_dir())
        if build_root.is_dir()
        else []
    )
    relative_paths = (
        Path(QUANTIZER_NAME),
        Path("Release") / QUANTIZER_NAME,
        Path("bin") / QUANTIZER_NAME,
        Path("bin") / "Release" / QUANTIZER_NAME,
        Path("Release") / "bin" / QUANTIZER_NAME,
        Path("Release") / "bin" / "Release" / QUANTIZER_NAME,
        Path("Debug") / "bin" / QUANTIZER_NAME,
        Path("Debug") / "bin" / "Debug" / QUANTIZER_NAME,
    )
    candidates = tuple(
        build_dir / relative_path
        for build_dir in build_dirs
        for relative_path in relative_paths
    )
    return next((path.resolve() for path in candidates if path.is_file()), None)


def read_safetensors_header(path: Path) -> tuple[dict, int]:
    with path.open("rb") as stream:
        file_size = path.stat().st_size
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError(f"{path}: truncated Safetensors header")
        header_size = struct.unpack("<Q", prefix)[0]
        if header_size > file_size - 8:
            raise ValueError(f"{path}: incomplete Safetensors header")
        encoded_header = stream.read(header_size)
        if len(encoded_header) != header_size:
            raise ValueError(f"{path}: incomplete Safetensors header")
        try:
            header = json.loads(encoded_header)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}: invalid Safetensors header: {error}") from error
    if not isinstance(header, dict):
        raise ValueError(f"{path}: Safetensors header must be a JSON object")
    header.pop("__metadata__", None)
    data_start = 8 + header_size
    data_size = file_size - data_start
    for name, info in header.items():
        offsets = info.get("data_offsets") if isinstance(info, dict) else None
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(type(offset) is int for offset in offsets)
        ):
            raise ValueError(f"{path}:{name} has invalid Safetensors data offsets")
        start, end = offsets
        if start < 0 or end < start or end > data_size:
            raise ValueError(f"{path}:{name} tensor data extends beyond the checkpoint")
    return header, data_start


def find_safetensors(model_dir: Path) -> list[Path]:
    single = model_dir / "model.safetensors"
    if single.exists():
        return [single]

    index = model_dir / "model.safetensors.index.json"
    if index.exists():
        data = json.loads(index.read_text(encoding="utf-8"))
        names = sorted(set(data["weight_map"].values()))
        return [model_dir / name for name in names]

    diffusers = model_dir / "diffusion_pytorch_model.safetensors"
    if diffusers.exists():
        return [diffusers]
    return []


def validate_safetensors(files: list[Path]) -> None:
    for path in files:
        metadata, _ = read_safetensors_header(path)
        if not metadata:
            raise ValueError(f"{path}: checkpoint contains no tensors")
        for name, info in metadata.items():
            if info["dtype"] not in SUPPORTED_DTYPES:
                raise ValueError(f"{path}:{name} uses unsupported dtype {info['dtype']}")


def add_metadata(writer: gguf.GGUFWriter, config: dict, role: str) -> None:
    methods = {
        "num_hidden_layers": writer.add_block_count,
        "hidden_size": writer.add_embedding_length,
        "intermediate_size": writer.add_feed_forward_length,
        "num_attention_heads": writer.add_head_count,
        "num_key_value_heads": writer.add_head_count_kv,
        "head_dim": writer.add_key_length,
        "vocab_size": writer.add_vocab_size,
        "max_position_embeddings": writer.add_context_length,
        "rms_norm_eps": writer.add_layer_norm_rms_eps,
    }
    for key, method in methods.items():
        if key in config:
            method(config[key])

    if config.get("rope_theta"):
        writer.add_rope_freq_base(float(config["rope_theta"]))
    if role == "lm" and config.get("tie_word_embeddings"):
        writer.add_bool("acestep.tie_word_embeddings", True)

    if role == "dit":
        for key in (
            "in_channels", "audio_acoustic_hidden_dim", "patch_size", "sliding_window",
            "fsq_dim", "text_hidden_dim", "timbre_hidden_dim",
            "num_lyric_encoder_hidden_layers", "num_timbre_encoder_hidden_layers",
            "num_audio_decoder_hidden_layers", "num_attention_pooler_hidden_layers",
            "encoder_hidden_size", "encoder_intermediate_size",
            "encoder_num_attention_heads", "encoder_num_key_value_heads",
        ):
            if key in config:
                writer.add_uint32(f"acestep.{key}", config[key])
        if config.get("is_turbo"):
            writer.add_bool("acestep.is_turbo", True)
        if config.get("fsq_input_levels"):
            writer.add_array("acestep.fsq_input_levels", config["fsq_input_levels"])

    writer.add_string("acestep.config_json", json.dumps(config, separators=(",", ":")))


def add_tokenizer(writer: gguf.GGUFWriter, model_dir: Path) -> bool:
    vocab_path = model_dir / "vocab.json"
    merges_path = model_dir / "merges.txt"
    if not vocab_path.exists() or not merges_path.exists():
        return False

    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    tokens = [""] * len(vocab)
    for token, token_id in vocab.items():
        if 0 <= token_id < len(tokens):
            tokens[token_id] = token
    merges = [
        line for line in merges_path.read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#version:")
    ]
    writer.add_tokenizer_model("gpt2")
    writer.add_token_list(tokens)
    writer.add_token_merges(merges)
    return True


def add_silence_latent(writer: gguf.GGUFWriter, model_dir: Path) -> bool:
    latent_path = model_dir / "silence_latent.pt"
    if not latent_path.exists():
        return False
    with zipfile.ZipFile(latent_path) as archive:
        entry = next((name for name in archive.namelist() if name.endswith("/data/0")), None)
        if entry is None:
            return False
        source = np.frombuffer(archive.read(entry), dtype=np.float32).reshape(64, 15000)
    writer.add_tensor("silence_latent", source.T.copy())
    return True


def as_float32(raw: bytes, dtype: str, shape: list[int]) -> np.ndarray:
    if dtype == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(shape)
    if dtype == "F16":
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
    if dtype == "BF16":
        values = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
        return values.view(np.float32).reshape(shape)
    raise ValueError(f"unsupported dtype {dtype}")


def gguf_tensor_name(name: str, role: str) -> str:
    if role == "lm":
        return name if name.startswith("model.") else f"model.{name}"
    if role == "text-encoder" and name.startswith("model."):
        return name.removeprefix("model.")
    return name


def select_jobs(
    model: str | None,
    preset: str | None,
    quantization: str | None,
) -> list[tuple[ModelSpec, str]]:
    specs_by_name = {spec.name: spec for spec in MODEL_SPECS}
    if preset:
        return [(specs_by_name[name], quant_name) for name, quant_name in PRESETS[preset]]

    quant_name = quantization or "bf16"
    selected = MODEL_SPECS if model in (None, "all") else (specs_by_name[model],)
    return [(spec, quant_name) for spec in selected]


def add_safetensors(
    writer: gguf.GGUFWriter,
    files: list[Path],
    role: str,
    quantization: gguf.GGMLQuantizationType,
) -> int:
    count = 0
    for path in files:
        metadata, header_size = read_safetensors_header(path)
        with path.open("rb") as stream:
            for name in sorted(metadata):
                info = metadata[name]
                name = gguf_tensor_name(name, role)
                start, end = info["data_offsets"]
                stream.seek(header_size + start)
                raw = stream.read(end - start)
                if len(raw) != end - start:
                    raise ValueError(f"{path}:{name} tensor data is truncated")
                shape = info["shape"]
                dtype = info["dtype"]
                if dtype not in SUPPORTED_DTYPES:
                    raise ValueError(f"{path}:{name} uses unsupported dtype {dtype}")
                if quantization == BF16 or (role == "dit" and name == "null_condition_emb"):
                    if dtype == "BF16":
                        array = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
                    else:
                        values = as_float32(raw, dtype, shape)
                        array = (values.view(np.uint32) >> 16).astype(np.uint16)
                    writer.add_tensor(name, array, raw_dtype=BF16)
                else:
                    values = as_float32(raw, dtype, shape)
                    block_size = gguf.GGML_QUANT_SIZES[quantization][0]
                    if values.ndim == 0 or values.shape[-1] % block_size != 0:
                        reason = f"row size is not divisible by quantization block size {block_size}"
                        log("INFO", f"{name}: kept BF16 ({reason})")
                        fallback = (values.view(np.uint32) >> 16).astype(np.uint16)
                        writer.add_tensor(name, fallback, raw_dtype=BF16)
                    else:
                        packed = gguf.quants.quantize(values, quantization)
                        writer.add_tensor(name, packed, raw_dtype=quantization)
                count += 1
    return count


def convert(
    spec: ModelSpec,
    input_dir: Path,
    output_dir: Path,
    force: bool,
    quantization: gguf.GGMLQuantizationType,
    quant_name: str,
    quantizer: Path | None = None,
    profile: bool = False,
) -> bool:
    total_started = time.perf_counter()
    model_dir = input_dir / spec.relative_path
    config_path = model_dir / "config.json"
    if not model_dir.is_dir() or not config_path.exists():
        log("MISS", f"{spec.name}: expected {model_dir}")
        return False

    safetensors = find_safetensors(model_dir)
    if not safetensors or not all(path.exists() for path in safetensors):
        log("SKIP", f"{spec.name}: no complete safetensors checkpoint found")
        return False

    output_path = output_dir / spec.role / f"{spec.name}-{quant_name.upper()}.gguf"
    if output_path.exists() and not force:
        log("EXISTS", str(output_path))
        return True

    validate_safetensors(safetensors)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output_path.parent.mkdir(parents=True, exist_ok=True)

    native_quantizer = None
    writer_path = output_path
    writer_quantization = quantization
    temporary_path = None
    quantized_temporary_path = None
    if quant_name in NATIVE_QUANTIZATIONS:
        native_quantizer = find_native_quantizer(quantizer)
        if native_quantizer is None:
            raise FileNotFoundError(
                f"{quant_name} requires {QUANTIZER_NAME}; build the project with "
                "ACESTEP_BUILD_MODEL_TOOLS=ON or pass --quantizer <path>"
            )
        writer_quantization = BF16

    log("CONVERT", f"{spec.name}: {len(safetensors)} shard(s) -> {output_path}")
    writer_seconds = 0.0
    native_quantizer_seconds = 0.0
    try:
        if native_quantizer is not None:
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{output_path.stem}.bf16-",
                suffix=".gguf",
                dir=output_path.parent,
            )
            os.close(descriptor)
            temporary_path = Path(temporary_name)
            descriptor, quantized_temporary_name = tempfile.mkstemp(
                prefix=f".{output_path.stem}.quantized-",
                suffix=".gguf",
                dir=output_path.parent,
            )
            os.close(descriptor)
            quantized_temporary_path = Path(quantized_temporary_name)
            writer_path = temporary_path

        writer_started = time.perf_counter()
        writer = gguf.GGUFWriter(str(writer_path), f"acestep-{spec.role}", use_temp_file=True)
        writer.add_name(spec.name)
        add_metadata(writer, config, spec.role)
        if spec.role in ("lm", "text-encoder"):
            add_tokenizer(writer, model_dir)
        tensor_count = add_safetensors(writer, safetensors, spec.role, writer_quantization)
        if spec.role == "dit":
            add_silence_latent(writer, model_dir)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file(progress=True)
        writer.close()
        writer_seconds = time.perf_counter() - writer_started
        if (
            native_quantizer is not None
            and temporary_path is not None
            and quantized_temporary_path is not None
        ):
            quantizer_started = time.perf_counter()
            subprocess.run(
                [
                    str(native_quantizer),
                    str(temporary_path),
                    str(quantized_temporary_path),
                    quant_name,
                ],
                check=True,
            )
            native_quantizer_seconds = time.perf_counter() - quantizer_started
            os.replace(quantized_temporary_path, output_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        if quantized_temporary_path is not None:
            quantized_temporary_path.unlink(missing_ok=True)
    log("OK", f"{output_path} ({tensor_count} weight tensors)")
    if profile:
        log(
            "TIMING",
            f"{spec.name} {quant_name}: writer_seconds={writer_seconds:.3f}, "
            f"native_quantizer_seconds={native_quantizer_seconds:.3f}, "
            f"total_seconds={time.perf_counter() - total_started:.3f}",
        )
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert ACE-Step Python checkpoints to project GGUF files.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Python model root (default: ./.models/py)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="GGUF root (default: ./.models/gguf)")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--model", choices=[spec.name for spec in MODEL_SPECS] + ["all"])
    selection.add_argument("--preset", choices=tuple(PRESETS))
    parser.add_argument("--quantization", choices=tuple(QUANTIZATIONS))
    parser.add_argument("--quantizer", type=Path, help="Path to the native GGUF K-quantizer")
    parser.add_argument("--force", action="store_true", help="Overwrite existing GGUF files")
    parser.add_argument("--profile", action="store_true", help="Print conversion stage timings")
    parser.add_argument("--list", action="store_true", help="List expected source and output paths")
    args = parser.parse_args()

    if args.preset and args.quantization:
        parser.error("--quantization cannot be combined with --preset")

    input_dir = args.input.resolve()
    output_dir = args.output.resolve()
    selected = select_jobs(args.model, args.preset, args.quantization)
    print(f"Input:  {input_dir}")
    print(f"Output: {output_dir}")
    if args.preset:
        print(f"Preset: {args.preset}")
    for spec, quant_name in selected:
        filename = f"{spec.name}-{quant_name.upper()}.gguf"
        print(
            f"[{spec.role}] {spec.name} ({quant_name.upper()}): "
            f"{input_dir / spec.relative_path} -> {output_dir / spec.role / filename}"
        )
    if args.list:
        return 0

    converted = 0
    failed = 0
    try:
        quantizer = find_native_quantizer(args.quantizer) if any(
            quant_name in NATIVE_QUANTIZATIONS for _, quant_name in selected
        ) else None
    except OSError as error:
        log("ERROR", str(error))
        return 1
    for spec, quant_name in selected:
        try:
            success = convert(
                spec, input_dir, output_dir, args.force,
                QUANTIZATIONS[quant_name], quant_name,
                quantizer, args.profile,
            )
        except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
            log("ERROR", f"{spec.name}: {error}")
            success = False
        if success:
            converted += 1
        else:
            failed += 1
    print(f"Completed: {converted} converted/available, {failed} missing or failed.")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
