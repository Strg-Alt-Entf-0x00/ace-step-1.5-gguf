# ACE-Step 1.5 GGUF

[![Version](https://img.shields.io/badge/version-1.0.0-blue.svg)](https://github.com/Strg-Alt-Entf-0x00/ace-step-1.5-gguf/blob/main/CMakeLists.txt)
[![License](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-blue.svg)](https://github.com/Strg-Alt-Entf-0x00/ace-step-1.5-gguf/blob/main/LICENSE)
[![CI](https://github.com/Strg-Alt-Entf-0x00/ace-step-1.5-gguf/actions/workflows/ci.yml/badge.svg)](https://github.com/Strg-Alt-Entf-0x00/ace-step-1.5-gguf/actions/workflows/ci.yml)
[![C++ standard](https://img.shields.io/badge/C%2B%2B-23-blue.svg)](https://github.com/Strg-Alt-Entf-0x00/ace-step-1.5-gguf/blob/main/CMakeLists.txt)

Standalone C++23 inference library for ACE-Step 1.5 GGUF models. Host
applications provide explicit model paths and audio buffers through the public
API. File decoding, output encoding, and audio-device integration are handled
by the host application.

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

## Adapter training

This project provides adapter inference, not training. For a separate
ACE-Step 1.5 training toolkit supporting LoRA and other adapter types, see
[Side-Step](https://github.com/koda-dernet/Side-Step). It is an independent
third-party project; compatibility of its adapter outputs with this library is
not guaranteed, so verify the target model and adapter format before use.

**Status notice (checked 2026-12-16):** Side-Step currently marks itself
deprecated and says it will receive critical maintenance only before planned
archival on 2027-03-01. Check its repository for current status.

## Requirements

- CMake 3.21 or newer
- A C++23 compiler
- GGML v1.3.0, the latest stable release checked on 2026-12-20
- Python 3.10 or newer for the optional model downloader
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
profile when needed. Release archives are placed in a timestamped directory
and accompanied by a SHA-256 checksum file:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\build.ps1 -Profile CUDA
powershell -NoProfile -ExecutionPolicy Bypass -File .\build.ps1 -Profile DEBUG
```

The CUDA profile requires its SDK and drivers. The optional model-backed E2E
profile requires a reference WAV and model files. Supply the WAV and model
filenames with the corresponding parameters:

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
stages. `EngineOptions::keep_text_encoder_loaded`,
`EngineOptions::keep_condition_encoder_loaded`, and
`EngineOptions::keep_vae_decoder_loaded` can selectively retain smaller model
weights between requests (not their transient activation workspaces).
`keep_loaded` has precedence and retains every model, so callers should use it
only when their device has sufficient headroom.

`AudioBuffer` uses interleaved stereo `float` samples; `GeneratedAudio` uses
planar stereo `float` samples. `GeneratedAudio` also exposes the resolved
lyrics and, when available, the comma-separated audio-code IDs used for that
take. File decoding, encoding, and audio-device integration belong to the host
application.

## Download original checkpoints and convert

The Python model downloader fetches source assets from the ACE-Step Hugging Face
repositories. It does not redistribute weights. Install its optional
dependencies separately from
`tools-py/acestep_models_downloader/requirements.txt`. The Windows batch wrapper
creates an isolated virtual environment in its tool folder.

Download the configured model catalog:

```powershell
tools-py\acestep_download_models_py.bat --model all
```

The catalog includes runtime checkpoints and auxiliary assets. Conversion,
including presets, is provided by the native C++ converter and quantizer.

Convert all supported checkpoints to BF16 or Q8_0:

```powershell
.dist\CPU\Release\bin\acestep-gguf-convert.exe --model all --quantization bf16
.dist\CPU\Release\bin\acestep-gguf-convert.exe --model all --quantization q8_0
```

For a preset bundle, build the native tools and run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\build.ps1 -Profile CPU
.builds\CPU\Release\bin\Release\acestep-gguf-convert.exe --preset recommended
```

The `studio` preset additionally needs `lm-4B` and `dit-base`;
`xl-studio` needs `lm-4B` and `dit-xl-base`; `lite` needs `lm-0.6B`.
Download those sources with `acestep_download_models_py.bat --model <name>`. The
`lite` preset uses pure `Q4_K` for Turbo. All supported storage and quantization
profiles (`f32`, `f16`, `bf16`, `q8_0`, `q4_k`, `q5_k`, `q6_k`, plus
`q2_k`/`q3_k`/`q4_0`/`q4_1`/`q5_0`/`q5_1`) run natively in-process through GGML
inside `acestep::converter` and `acestep-gguf-convert`. A standalone
`acestep-gguf-quantize` CLI is also built for post-conversion BF16-to-K-quant
(`q4_k`, `q5_k`, `q6_k`) GGUF quantization.

Both tools fail explicitly if no tensor is eligible for the requested
quantization; they never silently write BF16 under a quantized filename. Tensors
that are too small for a quantization block or have rank > 2 remain BF16, and
one-dimensional vectors stay BF16 for K-quant formats. The converter does not
claim to produce the mixed `Q4_K_M` or `Q5_K_M` formats. Community-only
SFT/Turbo50 weight merges are not part of the official source catalog and are
not generated by this tool.

The converter CLI accepts `--preset {recommended,studio,xl-studio,lite}`,
`--model <name>`, `--input <directory>`, `--output <directory>`,
`--quantization <type>`, `--force`, and `--list`. Unsupported Safetensors dtypes
fail explicitly rather than producing a partial model.

### Q8_0 conversion integrity record

On 2026-12-16 15:33–15:41 CET, all 14 supported runtime components were
converted or confirmed present as Q8_0 GGUF files. All 16 available GGUF files
(14 Q8_0 files, the recommended BF16 VAE, and BF16 Qwen encoder) were parsed
successfully and SHA-256 hashed. Q8_0 is the requested profile, not a claim
that every tensor uses Q8_0: some DiT and VAE tensors remain BF16 or F32. These
checks verify file structure and integrity only; they do not establish
inference compatibility or audio quality for every model. The end-to-end
sections below list the combinations with recorded generation runs.

| Component | Q8_0 GGUF file | SHA-256 |
| --- | --- | --- |
| 0.6B language model | `acestep-5Hz-lm-0.6B-Q8_0.gguf` | `60EDCB327BE6CB589087AC6F993E46F16466E03AB25CE798ECCF4AB599812588` |
| 1.7B language model | `acestep-5Hz-lm-1.7B-Q8_0.gguf` | `15D1747A057549B6D555E1E1EEAE8B8AD6F34070AD452B0829E06898289A6B64` |
| 4B language model | `acestep-5Hz-lm-4B-Q8_0.gguf` | `E30F18C26851D0234137C90CA16C342493E17E8B8247785BC293E0F3BAC85302` |
| Turbo DiT | `acestep-v15-turbo-Q8_0.gguf` | `28A90F1DF514139D54E8175A934B683980BB0526C37922062439CB27FB354976` |
| Base DiT | `acestep-v15-base-Q8_0.gguf` | `F838534CCA661CEB38ED45B6B5787CA4F8DE523DA7DCAC7F6CFF2FF6E944F5F4` |
| SFT DiT | `acestep-v15-sft-Q8_0.gguf` | `C94DAC9C9CE9587ECDEFB79CECBEA1190275AACEC4ECA2CD6773562AFD3AB3B7` |
| Turbo Shift1 DiT | `acestep-v15-turbo-shift1-Q8_0.gguf` | `1BF1367B7021EFD95E25E4A563528B2930C3643ED12AE459718DDABF6465DB9B` |
| Turbo Shift3 DiT | `acestep-v15-turbo-shift3-Q8_0.gguf` | `78B913BC70ECD66D27DAB5305220AC03561796674FDE72AA45DB98C27D9BB38F` |
| Turbo Continuous DiT | `acestep-v15-turbo-continuous-Q8_0.gguf` | `2A380ABB483871B19ABCFEAC4D821FD4017B244BD1A984D31DD78AE072918710` |
| XL Base DiT | `acestep-v15-xl-base-Q8_0.gguf` | `DB9AF4B6CE71FFA754CF300738ED4081AB8A4D5BC3F693DEF4F3AAEB059CE81F` |
| XL SFT DiT | `acestep-v15-xl-sft-Q8_0.gguf` | `CF5537A453C46F04CD85B9BC29B14E5E5F85C32E8E59B3D7FBC8B425FA8C2DAC` |
| XL Turbo DiT | `acestep-v15-xl-turbo-Q8_0.gguf` | `5B0DAD3A23BBC27137BC8D400480205702C6F0E83E48802F3F563237F5B54EE0` |
| Qwen3-Embedding 0.6B | `Qwen3-Embedding-0.6B-Q8_0.gguf` | `33EE8D63063B950F2DD7B6677BB70D1033D3D4F94D7EC260E5C484A3749ED313` |
| VAE | `vae-Q8_0.gguf` | `500F67FE69CB691708D944701632FEDFB679DAF5A1C99826D04E23BC5C54F492` |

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
Its model catalog and presets handle tokenizer/config metadata,
BF16/F16/F32 Safetensors, and BF16, Q8_0, Q4_K, Q5_K, and Q6_K output types.
Quantization runs directly through ggml.
The native API and CLI additionally support explicit F16/F32 storage and the
standard Q2_K/Q3_K, Q4_0/Q4_1, and Q5_0/Q5_1 profiles. Non-matrix tensors are
kept in BF16 for K-quant profiles, and higher-rank tensors remain BF16 for
block quantization.

The optional `acestep-gguf-convert` CLI is a thin wrapper over the same library
API, useful for manual conversions and diagnostics. Build and run it with:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\build.ps1 -Profile CPU
.builds\CPU\Release\bin\Release\acestep-gguf-convert.exe --preset recommended
```

Use `--help` for command options and `--list` to print paths without
converting. When zlib is available at configure time, the converter also
imports the optional DiT `silence_latent.pt` tensor.

All presets are generated from the official Python checkpoints; no prebuilt
community GGUF repository is required. Model files remain subject to the
licenses and terms published by their original repositories.

## Benchmarks

The optional native benchmark measures this project's engine. It is disabled
by default and excluded from normal builds and install packages. Configure with
the same backend as the build being measured:

```powershell
$buildDirectory = Join-Path $env:TEMP "ace-step-benchmark-build"
cmake -S . -B $buildDirectory -DACESTEP_BUILD_BENCHMARKS=ON -DACESTEP_USE_CUDA=ON
cmake --build $buildDirectory --target acestep-benchmark --config Release
```

For detailed stage attribution, configure a separate profiling build:

```powershell
$profileBuildDirectory = Join-Path $env:TEMP "ace-step-benchmark-profile-build"
cmake -S . -B $profileBuildDirectory `
  -DACESTEP_BUILD_BENCHMARKS=ON `
  -DACESTEP_USE_CUDA=ON `
  -DACESTEP_ENABLE_PROFILING=ON
cmake --build $profileBuildDirectory --target acestep-benchmark --config Release
```

Run with the four files from one model set:

```powershell
.\benchmarks\run_native.ps1 `
  -BenchmarkExe "$buildDirectory\benchmarks\Release\acestep-benchmark.exe" `
  -LmModel "<path-to-language-model.gguf>" `
  -TextEncoderModel "<path-to-text-encoder-model.gguf>" `
  -DitModel "<path-to-diffusion-model.gguf>" `
  -VaeModel "<path-to-vae-model.gguf>"
```

The runner initializes the engine, performs warmups, then reports repeated
generation times. Model components are loaded lazily, so their first-load
measurements normally occur during warmup; initialization and warmup are
reported separately. The profiling build adds structured per-run events for text and condition
encoders, context preparation, individual DiT denoising steps, VAE decoding,
postprocessing, and lazy model loads. LM prefill/decode timings appear when the
request enables LM thinking. Events identify whether they occurred during
initialization, warmup, or a measured run. They use monotonic host wall time;
nested stage durations are inclusive and overlap, so do not sum them.
Profiling is off by default and adds instrumentation overhead; use an
unprofiled build for clean latency comparisons and a profiled build to locate
bottlenecks.

By default the runner uses `keep-loaded` residency and does not save audio
(`-Residency` selects residency mode and `-SaveWav` optionally exports run 1 as
PCM16 WAV). Reports include raw profile events, model/request/executable
SHA-256 hashes, and machine details, and are written to a local ignored report
directory. Align backend, model files, request, and build settings before
comparing measurements.

Reference source checkouts are fetched only on explicit request and stay in a
local ignored cache; they are not fetched during normal configure or build:

```powershell
.\benchmarks\fetch_reference_sources.ps1
```

The pinned revisions are official ACE-Step Python
`2e59c9d00d62c86ddb3d3b779203a20663f001f7` and `acestep.cpp`
`dea01b490beb0a58dfd6d4b8d37bfb8392236176`. Fetching only checks out source:
the current harness does not run either reference or produce a three-way
comparison. No new comparison values are claimed. Conversion timings are not
published as release-performance claims.

## Fresh clean-build verification (2026-12-21)

The project was rebuilt from clean CPU and CUDA build directories at commit
`6fce76b` using GGML 1.3.0. Each native benchmark used one warmup and three
measured runs, Q8_0 model components, and the same request seed
(`20250417`). Results are repeatability measurements on this host, not
cross-host or audio-quality claims.

| Request | Backend | Median | Range | Warmup |
| --- | --- | ---: | ---: | ---: |
| Turbo, 10 s | CPU | 10.394 s | 10.329–10.480 s | 19.241 s |
| Turbo, 10 s | CUDA | 0.527 s | 0.526–0.528 s | 2.486 s |
| Turbo Thinking, 30 s | CPU | 46.660 s | 45.361–47.124 s | 47.489 s |
| Turbo Thinking, 30 s | CUDA | 6.091 s | 6.090–6.159 s | 7.598 s |

The CUDA build used `GGML_CUDA_GRAPHS=ON`. Both backend builds passed 10/10
unit tests plus the installed-package consumer test. The generated 29.6-second
PCM output for the CUDA 30-second Thinking case was finite and unclipped,
with `0` non-finite samples and `0` clipped samples.

### Test conditions

- Windows 11 Pro
- CPU: AMD Ryzen 7 9800X3D
- GPU: NVIDIA GeForce RTX 3060, 12 GiB
- CUDA Toolkit: 13.3
- GGML: 1.3.0
- Compiler: MSVC 19.50.35722.0
- Flash attention: enabled
- Residency: `keep-loaded` for 10-second cases and `strict` for 30-second cases

### Final model-stack and conversion matrix (2026-12-21)

The native C++ converter validated 67 BF16/Q8_0/Q4_K/Q5_K/Q6_K artifacts across
all 14 supported runtime components. Three VAE K-quant combinations were
marked not applicable because the VAE has no eligible block-quantization
matrix tensors. The validation recorded SHA-256 hashes and artifact sizes.
Machine-local reports are intentionally not linked from this public README.

Native CPU and CUDA 10-second and 30-second Thinking benchmarks also completed
for lite, recommended, studio, and xl-studio stacks. These are measured
generation times, not subjective audio-quality judgments.

To reproduce the stack benchmarks on a Windows machine with the models
installed locally, run [`benchmarks/run_model_stack_matrix.ps1`](benchmarks/run_model_stack_matrix.ps1).

| Stack | CPU 10 s median | CPU 30 s median | CUDA 10 s median | CUDA 30 s median |
| --- | ---: | ---: | ---: | ---: |
| lite | 8.150 s | 37.426 s | 0.532 s | 5.567 s |
| recommended | 10.304 s | 52.955 s | 0.525 s | 7.558 s |
| studio | 15.985 s | 65.295 s | 0.671 s | 10.957 s |
| xl-studio | 32.246 s | 95.341 s | 1.063 s | 15.532 s |

The 48 measured runs across the 16 stack benchmark reports had zero clipped
samples and zero non-finite samples in their audio metrics. The matrix used
the native GGML-backed tools; no Python converter is part of the final build
or workflow.

### Extended CUDA quantization and Base-CFG coverage

Additional CUDA runs isolated the recommended Turbo DiT quantization and
measured Studio/XL-Studio with a representative 50-step Base-CFG request.
Each configuration used one warmup and three measured runs. The Base-CFG cases
use guidance 7 and shift 3; 30-second cases enable Thinking. These are separate
requests from the 8-step Turbo stack table above. In the Turbo quantization
sweep, the recommended stack's LM, text encoder, and VAE were unchanged; only
the Turbo DiT quantization varied.

| DiT profile | Request | Median | Range |
| --- | --- | ---: | ---: |
| Turbo Q4_K | 10 s Turbo | 0.524 s | 0.523–0.525 s |
| Turbo Q4_K | 30 s Turbo Thinking | 7.205 s | 7.152–7.241 s |
| Turbo Q8_0 | 10 s Turbo | 0.519 s | 0.516–0.522 s |
| Turbo Q8_0 | 30 s Turbo Thinking | 8.981 s | 8.509–9.141 s |
| Turbo BF16 | 10 s Turbo | 0.592 s | 0.587–0.603 s |
| Turbo BF16 | 30 s Turbo Thinking | 11.551 s | 11.176–12.913 s |
| Base Q8_0 (Studio) | 10 s Base-CFG | 2.315 s | 2.308–2.320 s |
| Base Q8_0 (Studio) | 30 s Base-CFG Thinking | 40.705 s | 39.331–43.051 s |
| XL-Base Q8_0 (XL-Studio) | 10 s Base-CFG | 4.759 s | 4.727–5.676 s |
| XL-Base Q8_0 (XL-Studio) | 30 s Base-CFG Thinking | 50.851 s | 50.658–51.130 s |

All 30 measured outputs were finite and unclipped; each run within a
configuration produced identical PCM. The detailed audio metrics and local
report identifiers are recorded in the benchmark reference. The Base-CFG
requests are defined in [`text2music-base-cfg-10s.json`](benchmarks/cases/text2music-base-cfg-10s.json)
and [`text2music-base-cfg-thinking-30s.json`](benchmarks/cases/text2music-base-cfg-thinking-30s.json).
These measurements do not establish subjective audio quality.

### Comparison with earlier project measurements

Earlier project measurements are useful for trend tracking but are not direct
like-for-like comparisons. In particular, model size, quantization, request
type, GGML version, and CUDA graph settings changed between runs.

- On 2026-12-17, a fresh-process CUDA 30-second all-BF16 E2E stack without
  CUDA graphs measured 10.031 s median. The fresh 2026-12-21 CUDA 30-second
  Thinking run with 0.6B LM Q8_0, Turbo DiT Q8_0, Qwen Q8_0, VAE Q8_0, and
  CUDA graphs measured 6.091 s median. This is a 39.3% lower median, but the
  stack and benchmark method differ.
- On 2026-12-16, a CUDA native compatibility run with 0.6B LM Q8_0 and a
  30-second request measured 9.883 s under GGML v1.2.0. The fresh 30-second
  Thinking run is 38.4% lower, but it is a different request and used the
  newer graphs/static-graph build.
- The older CUDA 1.7B LM native run measured 19.375 s and the 4B LM run
  measured 20.009 s. These demonstrate that larger LM stacks can dominate the
  pipeline, while the 0.6B fresh result is only the first repeated benchmark
  for that specific modern build/request.
- The CUDA/Python comparison remains a 30-second BF16 Python stack at
  63.466 s median versus 32.279 s median C++ on 2026-12-16. That result is
  not directly comparable to today's native Q8_0 benchmark stack.

## Historical inference benchmark (2026-12-16)

On 2026-12-16, five fresh-process CUDA text-to-music runs per backend were
measured against the pinned official
[ACE-Step 1.5 Python implementation](https://github.com/ACE-Music/ACE-Step-1.5/tree/ca1e85fe9430179831e6bc6be790c332190a3866).
This is a single-host result for one request, not a general performance or
audio-quality claim.

| Backend | Median fresh-process wall time | Range (5 runs) | Generated audio |
| --- | ---: | ---: | ---: |
| Official Python | 63.466 s | 59.331–69.213 s | 30.0 s |
| This C++ implementation | 32.279 s | 31.907–33.048 s | 29.6 s |

For this request, the Python-to-C++ median wall-time ratio was 1.97×; C++
median wall time was 49.1% lower. Timing starts with a new process and ends
after the audio file is written; it includes model loading, initialization,
inference, and serialization. No explicit warm-up was used. Model files were
local during the measured runs; Python was run in offline mode. An earlier
setup attempt automatically fetched a missing local asset and is excluded from
these results.

This result covers one BF16 model stack, one text-to-music request, and one
GPU. Python wrote FLAC and generated 30.0 seconds; C++ wrote PCM WAV and
generated 29.6 seconds. The output-duration and encoding differences mean the
ratio is an end-to-end invocation comparison, not a pure inference-kernel
comparison.

### Test conditions

- **Run window:** 2026-12-16 16:29:54–16:39:29 UTC; five runs per backend on
  the same host, with backend order interleaved.

| Host component | Recorded configuration |
| --- | --- |
| Operating system | Windows 11 Pro, build 26200 |
| CPU | AMD Ryzen 7 9800X3D; 8 physical cores, 8 logical processors |
| System memory | 31.1 GiB |
| GPU | NVIDIA GeForce RTX 3060; 12 GiB VRAM |
| NVIDIA driver | 591.86 |
| CUDA | Toolkit 13.3 for C++; Python used PyTorch CUDA 12.8 |

- **Sampled memory:** median process working set was 13.26 GiB for Python
  (12.89–13.61 GiB) and 3.65 GiB for C++ (3.46–3.66 GiB). Python private
  process memory had a 21.14 GiB median (20.87–21.89 GiB); private memory is
  not directly comparable to working set. Sampled GPU use is system-wide, not
  process-attributed: 10,088–10,221 MiB during Python runs and 6,457–7,927 MiB
  during C++ runs. System CPU peaks were 86–94% and 39–76%, respectively;
  background processes and changing host load limit interpretation of both
  system-wide counters.
- **Python:** reference commit
  [`ca1e85f`](https://github.com/ACE-Music/ACE-Step-1.5/commit/ca1e85fe9430179831e6bc6be790c332190a3866),
  Python 3.12.10, PyTorch 2.7.1+cu128 (CUDA 12.8).
- **C++:** project base revision
  [`f9d5f94`](https://github.com/Strg-Alt-Entf-0x00/ace-step-1.5-gguf/commit/f9d5f9429a6c33dcbe1070220d2755b8b67f8825),
  CUDA Release build with CUDA Toolkit 13.3. Tested executable SHA-256:
  `560D2E62339E066036D88C3EEFBCB614A9FACBA611AFEE20FA997C25858785BE`.
  The source tree had local modifications; the base commit alone does not
  identify this executable.
- **Models:** official 1.7B language model, Turbo DiT, Qwen3-Embedding 0.6B,
  and VAE; BF16 checkpoints for Python and corresponding BF16 GGUF files for
  C++. Both backends used eight CPU threads.
- **Request:** fixed text-to-music input (SHA-256
  `e1c417583477b5ae9d351b0285c2956d5ba98fe91a861263bc33fd50446f37e0`);
  30-second vocal generation, seed 123456, 8 Euler steps, guidance 1.0,
  effective shift 1.0, 120 BPM, C major, 4/4, English, with no reference
  audio. The upstream profiler uses its default shift; the C++ request used the
  same value.
- **Method:** fresh process, no explicit warm-up, and median plus full range
  reported. One prompt and one seed do not represent other tasks, models,
  quantizations, or hardware.

**Version scope:** the C++ result above used GGML v1.2.0. The project has since
been upgraded to GGML v1.3.0, but the Python comparison has not been rerun on
that version; the historical ratio is not a current-version comparison.


The audio files passed format, duration, and non-silence checks. A three-pair,
three-seed A/B pilot was prepared with per-pair duration and RMS matching. On
2026-12-16, one listener preferred Python in all three pairs. The engine
mapping had been disclosed before feedback, so this is an unblinded, anecdotal
observation from one prompt and one listener, not a quality result. Waveform
differences, matching seeds, RMS, and spectral statistics cannot establish
perceived music quality. No validated cross-engine perceptual score or
listening-panel result is available yet.

## End-to-end and duration validation

The model-backed E2E profile validates generation duration and output audio.
Run `build.ps1 -Profile E2E` with `-ReferenceAudio`, `-LmModel`, and
`-DitModel` to supply the required inputs. The requested duration is a ceiling
on generated audio-code frames: natural EOS can end generation earlier, but
generation cannot exceed the request. E2E allows up to 0.6 seconds or 3%
shortfall, whichever is greater. The
fixture validates pipeline behavior, not music quality. The optional profiling
build prints engine load, generation, and audio-understanding times to stderr.
Each run saves its report and audio in a uniquely timestamped local run
directory. The report samples total system CPU utilization, process memory,
and system-wide GPU counters; GPU readings are not attributed to the process.
Review sampled system load rather than assuming it was low.

### Recorded model-backed release validation (2026-12-16; GGML v1.2.0)

One CPU run completed on 2026-12-16 at 14:45:24 UTC and one CUDA run at
14:59:31 UTC. These validate generation and PCM output; they are not a
performance benchmark or an assessment of musical quality.

| Configuration | Model stack | Wall time | Audio duration | Peak process working set | Output check |
| --- | --- | ---: | ---: | ---: | --- |
| CPU Release | 1.7B LM Q8_0, Turbo DiT Q8_0, Qwen3-Embedding Q8_0, VAE BF16 | 48.149 s | 29.6 s | 5.03 GiB | PCM16 stereo, 48 kHz; non-silent; no clipped samples |
| CUDA Release, Toolkit 13.3 | Same Q8_0/BF16 stack | 19.375 s | 30.0 s | 2.00 GiB | PCM16 stereo, 48 kHz; non-silent; no clipped samples |

Both used the same 30-second English vocal request, 8 Euler steps, seed
123456, and synthetic reference-audio fixture. The host was Windows 11 Pro
(build 26200), Ryzen 7 9800X3D (8 cores / 8 logical processors), 31.1 GiB RAM,
and RTX 3060 12 GiB; NVIDIA driver 591.86. The CPU profile selects no CUDA
backend. System-wide CPU utilization peaked at 100% in the CPU run and 31% in
the CUDA run. System-wide RTX 3060 telemetry peaked at 2,181 MiB / 15% during
the CPU run and 8,092 MiB / 100% during the CUDA run; these GPU counters are
host-wide and are not attributed to an individual process. Both outputs were
within the configured 0.9-second duration tolerance. The CPU and CUDA Release
builds each passed all 9 CTest tests and the installed-package consumer test.
These are one run per backend and must not be compared directly with the
multi-run CUDA/Python benchmark above.

A CUDA multilingual and duration matrix completed on 2026-12-16 at
21:22:57 UTC. It passed all 22 cases across English, German, French, Spanish,
Italian, Portuguese, Japanese, Chinese, Korean, and Russian, including lyric
features and requested durations from 10 to 120 seconds. The stack was the
1.7B LM Q8_0, Turbo DiT Q8_0, Qwen3-Embedding Q8_0, and VAE BF16 on the host
listed above. A Portuguese 10-second CPU Release smoke passed at 21:23:46 UTC
with the same stack. These checks cover generation, duration, and output
validity; they do not assess musical quality. This matrix used the pre-upgrade
GGML v1.2.0 build and has not been rerun on v1.3.0.

### Model-variant compatibility smokes (GGML v1.2.0, 2026-12-16)

Additional single-run generation checks were completed on 2026-12-16 on the
same Windows 11 / Ryzen 7 9800X3D / RTX 3060 host. Each requested 30 seconds,
used 8 Euler steps, seed 123456, and the synthetic reference-audio fixture.
All rows below passed the duration and non-silent PCM checks.

| Backend and component | Model variant | Wall time | Audio duration |
| --- | --- | ---: | ---: |
| CUDA LM | 0.6B Q8_0, Turbo DiT Q8_0, Qwen Q8_0, VAE BF16 | 9.883 s | 29.84 s |
| CUDA LM | 1.7B Q8_0, Turbo DiT Q8_0, Qwen Q8_0, VAE BF16 | 19.375 s | 30.0 s |
| CUDA LM | 4B Q8_0, Turbo DiT Q8_0, Qwen Q8_0, VAE BF16 | 20.009 s | 29.6 s |
| CUDA DiT | Base Q8_0 | 20.374 s | 30.0 s |
| CUDA DiT | SFT Q8_0 | 13.811 s | 30.0 s |
| CUDA DiT | Turbo Shift1 Q8_0 | 16.032 s | 30.0 s |
| CUDA DiT | Turbo Shift3 Q8_0 | 16.434 s | 30.0 s |
| CUDA DiT | Turbo Continuous Q8_0 | 15.239 s | 30.0 s |
| CUDA DiT | XL Base Q8_0 | 20.799 s | 30.0 s |
| CUDA DiT | XL SFT Q8_0 | 20.618 s | 30.0 s |
| CUDA DiT | XL Turbo Q8_0 | 20.640 s | 30.0 s |
| CUDA text encoder | Qwen3-Embedding BF16; 1.7B LM and Turbo DiT Q8_0; VAE BF16 | 17.265 s | 30.0 s |
| CUDA VAE | VAE Q8_0; 1.7B LM, Turbo DiT, and Qwen text encoder Q8_0 | 14.444 s | 30.0 s |
| CPU combined | XL Base Q8_0, Qwen Q8_0, VAE Q8_0 | 81.133 s | 29.6 s |

DiT rows use the 1.7B Q8_0 language model, Qwen Q8_0 text encoder, and BF16
VAE. These are compatibility smokes, not repeated performance benchmarks or
audio-quality evaluations. They cover the listed combinations only, not every
cross-product of model variants, quantizations, samplers, and hardware.

On 2026-12-16, a component-level K-quant compatibility cross-test converted
BF16 LM, Turbo DiT, and text-encoder sources with the native converter and
generated 10-second smoke audio for Q4_K, Q5_K, and Q6_K variants on CPU and
CUDA. The VAE kept its BF16 profile because the native converter has no
eligible matrix tensors to quantize. The VAE also remains outside the K-quant
cross-test for that technical reason. LM Q5_K on CPU and LM Q6_K on CUDA produced 9.2-second natural-EOS outputs in
the first 10-second request; both were rerun with a 30-second ceiling and
passed within the configured duration tolerance. The remaining sixteen matrix
outcomes passed in the recorded 10-second smokes. These runs verify model loading, generation, PCM output, and
non-silence only; they are not audio-quality comparisons or repeated
performance benchmarks.

### GGML 1.3.0 release validation and BF16 backend timings

On 2026-12-17, the CPU and CUDA Release builds using official GGML v1.3.0 each
passed 9/9 CTest tests, the installed-package consumer test, and a consumer
test against the generated ZIP package. Three fresh-process BF16 E2E runs per
backend were completed from 01:29 to 01:34 CET on the host listed above. The
stack was the 1.7B language model, Turbo DiT, Qwen3-Embedding 0.6B, and VAE,
all BF16. Both backends used the same 30-second English vocal request without
reference audio, seed 123456, eight Euler steps, and four CPU threads.

| Backend | Median wall time | Range (3 runs) | Generated audio |
| --- | ---: | ---: | ---: |
| CPU Release | 79.733 s | 77.692–83.684 s | 29.6 s |
| CUDA Release, Toolkit 13.3 | 10.031 s | 9.934–15.321 s | 29.6 s |

These are project backend measurements, not a comparison with another
engine. Timing includes fresh-process startup, model loading, inference, and
writing the output file. Runs were grouped by backend rather than interleaved;
host or device state may affect the ranges. WAV hashes matched across repeats
within each backend; repeatability does not establish cross-backend
equivalence or audio quality. The CUDA build in this measurement used CUDA
graphs disabled. No GGML v1.3.0 comparison against the Python implementation
has been run.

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
