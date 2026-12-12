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

The stable public header is `include/acestep/engine.hpp`. Version `1.x` preserves
the public API; incompatible API changes require a new major version.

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
UTF-8 log under `.logs/`. Select another profile when needed:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\build.ps1 -Profile CUDA
powershell -NoProfile -ExecutionPolicy Bypass -File .\build.ps1 -Profile DEBUG
```

The CUDA profile requires its SDK and drivers. The optional model-backed E2E
profile uses `.data/benchmarks/synthetic-reference.wav` by default; override
the WAV or model filenames with the corresponding parameters:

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
cmake --install .builds/release-check --config Release --prefix .dist/install
```

An installed consumer can use:

```cmake
find_package(acestep 1.0 CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE acestep::core)
```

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

Local model assets live under `.models/` and are excluded from source control:

```text
.models/
  py/                         # Original Python checkpoints
  gguf/
    dit/
    lm/
    text-encoder/
    vae/
```

The public API takes explicit paths, so the host may use any directory layout:

```cpp
acestep::ModelPaths paths{
    ".models/gguf/lm/acestep-5Hz-lm-0.6B-Q8_0.gguf",
    ".models/gguf/text-encoder/Qwen3-Embedding-0.6B-Q8_0.gguf",
    ".models/gguf/dit/acestep-v15-turbo-Q8_0.gguf",
    ".models/gguf/vae/vae-BF16.gguf",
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
measured headroom. The text-encoder cache trades roughly 1.1 GiB for about
0.46 seconds saved on warm 30-second SinfonAI generations in one RTX 3060
12 GiB test setup; it remains opt-in in SinfonAI on that GPU tier, with a
minimum 11.5 GiB reported-VRAM guard. Exact run
conditions and raw captures are recorded in
[`.data/benchmarks/report.md`](.data/benchmarks/report.md).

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

All presets are generated from the official Python checkpoints; no prebuilt
community GGUF repository is required. Model files remain subject to the
licenses and terms published by their original repositories.

## Conversion benchmarks

The converter benchmark records machine/build information, conversion time,
throughput, GGUF size, tensor count, and tensor types. It uses the converter's
isolated Python environment and requires the source checkpoints used by each
job. K-quant jobs also require the native quantizer to be built. Temporary
benchmark outputs are removed by default; JSON results are written under
`.data/benchmarks/`.

For example, measure Qwen embedding Q4_K conversion three times:

```powershell
tools-py\acestep_benchmark_models.bat `
  --job Qwen3-Embedding-0.6B:q4_k `
  --repetitions 3 `
  --results .data\benchmarks\qwen-q4.json `
  --build-cache .builds\release-check\CMakeCache.txt
```

Use the same machine, build, and checkpoint inputs when comparing reports.
These conversion timings do not measure inference speed or audio quality.

## End-to-end and duration validation

`.data/` is local and ignored by Git. Keep the fixture WAV unchanged when
comparing end-to-end inference runs; each E2E report stores its SHA-256.
Generate the deterministic synthetic fixture with
the following PowerShell commands. Python bytecode is cached under the
project-root `.pycache/` directory:

```powershell
$env:PYTHONPYCACHEPREFIX = Join-Path $PWD ".pycache"
python tests\create_benchmark_reference.py
```

The fixture exercises the pipeline only; it is not a music-quality reference.

The model-backed test also records wall time, measured WAV duration, PCM
silence/clipping metrics, real-time factor, model filenames, request
parameters, and output checksum in `release-e2e.json`. Run
`build.ps1 -Profile E2E` to configure, build, and run it. The default reference
is the synthetic fixture; set `-ReferenceAudio`, `-LmModel`, and `-DitModel`
to use other inputs or compare supported quantizations. The optional profiling
build prints engine load, generation, and audio-understanding wall times to
stderr.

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

The library source is provided under the license in `LICENSE`. GGML, yyjson,
model weights, reference audio, CUDA/Vulkan runtimes, and other upstream assets
retain their respective licenses and terms. This repository does not include
or redistribute model weights by default. Users are responsible for obtaining
the rights required for their use and distribution.
