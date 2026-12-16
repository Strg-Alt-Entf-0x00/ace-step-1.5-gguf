# ACE-Step 1.5 GGUF

Standalone C++23 inference library for ACE-Step 1.5 GGUF models.

The project is an embeddable engine, not a desktop application. It has no GUI,
HTTP server, audio-device layer, or bundled model weights. Host applications
provide decoded audio buffers and explicit model paths through the public API.

## Features

- Text-to-music, cover, repaint, and extension workflows
- Reference-audio style and timbre conditioning
- Base and XL model task support, including extract, lego, and complete modes
- Audio understanding, LM planning, metadata, and constrained decoding
- Euler, Heun, SDE, DPM3M, and STORK4 sampling
- LoRA, LoKr, and supported DoRA adapter inference
- CPU inference, with optional CUDA and Vulkan backends

The public headers are `include/acestep/engine.hpp` and
`include/acestep/model_converter.hpp`. Version `1.x` preserves the public API;
incompatible API changes require a new major version.

## Requirements

- CMake 3.21 or newer
- A C++23 compiler
- Python 3.10 or newer for the optional model tools
- Optional CUDA or Vulkan SDKs for accelerated builds
- ACE-Step GGUF model files for inference

Model weights, reference audio, and other upstream assets are not included.

## Build and test

The default configuration builds the portable CPU backend:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\build.ps1
```

Every invocation records configure, build, and test output in a timestamped
UTF-8 log. After tests pass, it stages the installable CMake package, verifies
it with a separate consumer build, and creates a ZIP archive. Select another
profile when needed:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\build.ps1 -Profile CUDA
powershell -NoProfile -ExecutionPolicy Bypass -File .\build.ps1 -Profile DEBUG
```

The CUDA profile requires its SDK and drivers. The optional model-backed E2E
profile uses a deterministic synthetic reference-audio fixture by default.
Override the WAV or model filenames with the corresponding parameters:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\build.ps1 `
  -Profile E2E `
  -ReferenceAudio "path\to\reference.wav" `
  -LmModel "acestep-5Hz-lm-0.6B-Q8_0.gguf" `
  -DitModel "acestep-v15-turbo-Q8_0.gguf"
```

## Install and consume

Install the library and its CMake package:

```powershell
cmake --install path\to\build --config Release --prefix path\to\install
```

An installed consumer can use:

```cmake
find_package(acestep 1.0 CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE acestep::core)
```

Link `acestep::converter` as well when the host app should convert original
Safetensors checkpoints itself.

For source integration with CMake `FetchContent`:

```cmake
include(FetchContent)
FetchContent_Declare(
  acestep
  GIT_REPOSITORY https://github.com/Strg-Alt-Entf-0x00/ace-step-1.5-gguf.git
  GIT_TAG main
)
FetchContent_MakeAvailable(acestep)

target_link_libraries(my_app PRIVATE acestep::core)
```

This example follows the latest `main` commit. For reproducible downstream builds, use a tested release tag or commit instead.

## Model files

The public API takes explicit model paths, so the host may use any storage
layout:

```cpp
acestep::ModelPaths paths{
    "path/to/acestep-5Hz-lm-0.6B-Q8_0.gguf",
    "path/to/Qwen3-Embedding-0.6B-Q8_0.gguf",
    "path/to/acestep-v15-turbo-Q8_0.gguf",
    "path/to/vae-BF16.gguf",
};
acestep::Engine engine(paths);
auto result = engine.generate(request);
```

### Model residency

The default model-store policy unloads inactive GPU models between pipeline
stages. `EngineOptions::keep_text_encoder_loaded` can retain the text-encoder
weights between requests; it can be combined with
`EngineOptions::keep_vae_decoder_loaded`. These flags retain model weights, not
the inference graph or its activation workspace. `keep_loaded` has precedence
and retains every model, so callers should use it only when their device has
sufficient headroom.

`AudioBuffer` uses interleaved stereo `float` samples; `GeneratedAudio` uses
planar stereo `float` samples. File decoding, encoding, and audio-device
integration belong to the host application.

## Download original checkpoints and convert

The Python model downloader fetches source assets from the ACE-Step Hugging Face
repositories. It does not redistribute weights. Install the optional tool
dependencies separately: the downloader uses
`tools-py/acestep_models_downloader/requirements.txt`, and the converter uses
`tools-py/acestep_models_converter/requirements.txt`. Their Windows batch wrappers
create separate virtual environments in their respective folders and install
only that tool's dependencies.

Download the configured model catalog:

```powershell
tools-py\acestep_download_models_py.bat --model all
```

The catalog includes runtime checkpoints and auxiliary assets. The converter
supports these 14 runtime components: the 0.6B, 1.7B, and 4B LMs; Turbo, Base,
SFT, Shift1, Shift3, Continuous, XL-Base, XL-SFT, and XL-Turbo DiTs; the
Qwen3-Embedding text encoder; and the VAE. Diffusers snapshots, LoRAs,
captioning/transcription models, and other auxiliary assets remain in their
original format.

Convert all supported checkpoints to BF16:

```powershell
tools-py\acestep_convert_all_models.bat --model all
```

For the Q8_0 baseline used by the model-backed test matrix, run:

```powershell
tools-py\acestep_convert_all_models.bat --model all --quantization q8_0
```

For ready-to-use bundles with per-component formats, download the matching
official checkpoints first, then convert a preset:

```powershell
tools-py\acestep_download_models_py.bat --model core
tools-py\acestep_convert_all_models.bat --preset recommended
```

The `studio` preset additionally needs `lm-4B` and `dit-base`;
`xl-studio` needs `lm-4B` and `dit-xl-base`; `lite` needs `lm-0.6B`.
Download those sources with `acestep_download_models_py.bat --model <name>`. The
`lite` preset uses pure `Q4_K` for Turbo. Q4_K, Q5_K, and Q6_K are generated
with the native ggml quantizer. Build it with the project before using these
formats:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\build.ps1 -Profile CPU
```

The target is enabled by default. If using a non-default build directory, pass
`--quantizer <path>` or set `ACESTEP_GGUF_QUANTIZER`. The converter fails if
the native quantizer is missing or no tensor can be quantized; it never
silently writes BF16 under a quantized filename. Tensors that are too small
for a quantization block remain BF16, and one-dimensional vectors stay BF16
for K-quant formats. The converter does not claim to produce the mixed
`Q4_K_M` or `Q5_K_M` formats.
Community-only SFT/Turbo50 weight merges are not part of the official source
catalog and are not generated by this tool.

The converter also accepts `--preset {recommended,studio,xl-studio,lite}`,
`--model <name>`, `--input <directory>`, `--output <directory>`, `--force`,
and these uniform tensor quantizations: `bf16`, `q8_0`, `q4_k`, `q5_k`, and
`q6_k`. `Q4_K` and `Q5_K` are not the
mixed `Q4_K_M` and `Q5_K_M` schemes. Unsupported Safetensors dtypes fail
explicitly rather than producing a partial model. Q8_0 is quantized by the
Python converter; K-quant formats use the bundled native ggml tool.

### Native C++ converter API

The reusable converter is a C++ library target, independent of the Python
converter environment. Link it from a host application with:

```powershell
target_link_libraries(my_app PRIVATE acestep::converter)
```

The host can reuse an existing GGUF or convert the official Python checkpoint
on first use:

```cpp
#include <filesystem>
#include <stdexcept>
#include <acestep/model_converter.hpp>

const auto output = acestep::converter_output_path(
    "acestep-v15-turbo", gguf_root, acestep::ConverterQuantization::q8_0);
if (!output) {
    throw std::runtime_error(output.error());
}
if (!std::filesystem::exists(*output)) {
    acestep::ConverterOptions options;
    options.model_name = "acestep-v15-turbo";
    options.input_root = python_model_root;
    options.output_root = gguf_root;
    options.quantization = acestep::ConverterQuantization::q8_0;
    const auto converted = acestep::convert_model(options);
    if (!converted) {
        throw std::runtime_error(converted.error());
    }
}
```

`convert_model` also returns the output path and whether it converted or reused
an existing file; it validates an existing GGUF's model and precision before
reusing it, and accepts log and progress callbacks for application UI.
Its model catalog and presets match the Python converter, and it handles
tokenizer/config metadata, BF16/F16/F32 Safetensors, and BF16, Q8_0, Q4_K,
Q5_K, and Q6_K output types. Quantization runs directly through ggml.
The native API and CLI additionally support explicit F16/F32 storage and the
standard Q2_K/Q3_K, Q4_0/Q4_1, and Q5_0/Q5_1 profiles. Non-matrix tensors are
kept in BF16 for K-quant profiles, and higher-rank tensors remain BF16 for
block quantization. These additional profiles are native-only and are not yet
exposed by the Python converter. Converter support means GGUF generation is
implemented; validate inference compatibility and audio quality with each
model/profile before shipping it.

The optional `acestep-gguf-convert` CLI is a thin wrapper over the same library
API, useful for manual conversions and diagnostics. Build and run it with:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\build.ps1 -Profile CPU
tools-py\acestep_convert_all_models_cpp.bat --preset recommended
```

Use `--help` for command options and `--list` to print paths without
converting. When zlib is available at configure time, the converter also
imports the optional DiT `silence_latent.pt` tensor.

All presets are generated from the official Python checkpoints; no prebuilt
community GGUF repository is required. Model files remain subject to the
licenses and terms published by their original repositories.

## Conversion benchmarks

The converter benchmark records machine/build information, conversion time,
throughput, GGUF size, tensor count, and tensor types. It requires the source
checkpoints used by each job. K-quant jobs also require the native quantizer to
be built. Temporary benchmark outputs are removed by default; use `--results`
to choose where to save the JSON report.

For example, measure Qwen embedding Q4_K conversion three times:

```powershell
tools-py\acestep_benchmark_models.bat `
  --job Qwen3-Embedding-0.6B:q4_k `
  --repetitions 3 `
  --build-cache path\to\CMakeCache.txt
```

Use the same machine, build, and checkpoint inputs when comparing reports.
These conversion timings do not measure inference speed or audio quality.

## Inference benchmark

On 2026-12-12 UTC, a fresh-process text-to-music run was compared with the
official [ACE-Step 1.5 Python implementation](https://github.com/ACE-Music/ACE-Step-1.5/tree/ca1e85fe9430179831e6bc6be790c332190a3866).
This is a single-machine cold-start result, not a general performance or audio
quality claim.

| Backend | Median wall time | Range (3 runs) | Generated audio |
| --- | ---: | ---: | ---: |
| Official Python | 63.013 s | 59.578–70.251 s | 30.0 s |
| This C++ implementation | 31.536 s | 30.807–38.700 s | 29.6 s |

The Python-to-C++ median wall-time ratio was 2.00× (63.013 / 31.536) in these
runs. Wall time starts with a new process and ends when its audio file is
complete; it includes model loading, initialization, inference, and output
encoding. Python saved FLAC while C++ saved PCM WAV, so serialization costs and
file sizes are not directly comparable.

This measures one model stack (1.7B LM and Turbo DiT, BF16), one text-to-music
request, and one GPU. It is not a complete performance or quality matrix.
Other model sizes, DiT variants, quantizations, backends, and generation tasks
have not been compared publicly under the same protocol; no
cross-implementation audio-quality score is available.

### Test conditions

- **Run window:** 2026-12-12 23:38:59–23:47:17 UTC; three runs per backend,
  alternated on the same host.

| Host component | Recorded configuration |
| --- | --- |
| Operating system | Windows 11 Pro, build 26200 |
| CPU | AMD Ryzen 7 9800X3D; 8 physical cores, 8 logical processors |
| System memory | 31.1 GiB |
| GPU | NVIDIA GeForce RTX 3060; 12 GiB VRAM |
| NVIDIA driver | 591.86 |
| CUDA | Toolkit 13.3 for C++; Python used PyTorch CUDA 12.8 |

- **Sampled memory:** Python peaked at 21.9 GiB private process memory and
  10,378 MiB GPU memory used. C++ peaked at 3.45–3.65 GiB working set and
  7,829–7,957 MiB GPU memory used. Process-memory metrics differ and are not
  directly comparable. Background CPU utilization was not recorded, so these
  runs cannot be described as having measured low system load.
- **Python:** reference commit
  [`ca1e85f`](https://github.com/ACE-Music/ACE-Step-1.5/commit/ca1e85fe9430179831e6bc6be790c332190a3866),
  Python 3.12.10, PyTorch 2.7.1+cu128 (CUDA 12.8).
- **C++:** project base revision
  [`b3c874c`](https://github.com/Strg-Alt-Entf-0x00/ace-step-1.5-gguf/commit/b3c874ce19b30a979f51d42b8a5b3863bc6ff558),
  CUDA Release build with CUDA Toolkit 13.3. The example was built with
  reference audio disabled for this text-to-music request.
- **Models:** official 1.7B language model, Turbo DiT, Qwen3-Embedding 0.6B,
  and VAE; BF16 checkpoints for Python and corresponding BF16 GGUF files for
  C++. Both backends used eight CPU threads.
- **Request:** fixed text-to-music input (SHA-256
  `e1c417583477b5ae9d351b0285c2956d5ba98fe91a861263bc33fd50446f37e0`);
  30-second vocal generation, seed 123456, 8 Euler steps, guidance 1.0,
  shift 3.0, 120 BPM, C major, 4/4, English, with no reference audio.
- **Method:** fresh process and no explicit warm-up for every run. Results are
  medians and ranges, not best-case runs.

To capture another Python reference run, prepare the pinned reference
environment and provide the official model configuration directory:

```powershell
tools-py\acestep_prepare_inference_benchmark.bat
tools-py\acestep_benchmark_inference.bat python-reference `
  --mode profile --device cuda --lm-backend pt `
  --config-path <official-model-config> --lm-model acestep-5Hz-lm-1.7B `
  --example example_01.json --duration 30 --seed 123456 --no-warmup
```

The run manifest records host CPU, memory, GPU, and sampled system CPU
utilization when supported.

<details>
<summary>Model artifact SHA-256 checksums</summary>

| Model | Python checkpoint file | SHA-256 | BF16 GGUF file | SHA-256 |
| --- | --- | --- | --- | --- |
| 1.7B language model | `model.safetensors` | `F161689DA73E5ECEFA28FF780D51C2D92A00F056D021D7933C779ED5C6CD7DB8` | `acestep-5Hz-lm-1.7B-BF16.gguf` | `6E1B625CA8DC0BFE912FA7E16A563EC6E8C44E4199B612E3157E1E320A7D3077` |
| Turbo DiT | `model.safetensors` | `3F6E0797FAD420A39BD33979EB6E840E30989E34A3794E843D23B60EC6E422D7` | `acestep-v15-turbo-BF16.gguf` | `C7B463B728CDCE2F3D4E5205FC5747D0344EBFEA37F19542F5236CD8A76CF462` |
| Qwen3-Embedding 0.6B | `model.safetensors` | `0437E45C94563B09E13CB7A64478FC406947A93CB34A7E05870FC8DCD48E23FD` | `Qwen3-Embedding-0.6B-BF16.gguf` | `6F57900773FBD447B2943BC8126E2DC68ED009151BA89A47C14D1BE05D4C73DF` |
| VAE | `diffusion_pytorch_model.safetensors` | `DA17EDB604C40DEAF09E9B24974E590D1CA83A374070E5D0884CFA4BED9A99B0` | `vae-BF16.gguf` | `0599862AC5D15CD308E1D2E368373AEA6C02E25EBD1737AD4A4562A0901B0EF8` |

</details>

This measures cold-start time on one GPU only. The backends do not produce
identical waveforms, and matching a seed or request does not establish
equivalent audio quality. The result does not represent warm, long-running
services or other hardware.

## End-to-end and duration validation

The model-backed E2E profile validates generation duration and output audio
with a deterministic synthetic reference fixture by default. Run
`build.ps1 -Profile E2E` to configure, build, and run it. Set
`-ReferenceAudio`, `-LmModel`, and `-DitModel` to select other inputs. The
fixture validates pipeline behavior, not music quality. The optional profiling
build prints engine load, generation, and audio-understanding times to stderr.
The standalone E2E report also samples total system CPU utilization alongside
process-memory and GPU metrics, so background load can be reviewed rather than
assumed to be low.

## Diagnostics

Diagnostics are opt-in. The `DEBUG` profile enables runtime logging, verbose
tracing, tensor dumps, and profiling:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\build.ps1 -Profile DEBUG
```

`ACESTEP_VAE_IMPLICIT_GEMM=ON` enables an experimental VAE direct-convolution
path for controlled backend benchmarks. It changes output numerics and remains
off by default until perceptual quality is validated on supported backends.

Normal builds keep diagnostic output disabled.

## License and third-party components

The original project source is provided under the PolyForm Noncommercial
License 1.0.0 in `LICENSE`. It permits noncommercial use under its terms;
commercial use requires separate permission from the rights holder. For
commercial licensing inquiries, contact the
[project owner](https://github.com/Strg-Alt-Entf-0x00).

GGML, yyjson, model weights, reference audio, CUDA/Vulkan runtimes, and other
upstream assets retain their respective licenses and terms. This repository
does not include or redistribute model weights by default. Users are
responsible for obtaining the rights required for their use and distribution.
See [Third-Party Notices](THIRD_PARTY_NOTICES.md) for dependency and model
license references.
