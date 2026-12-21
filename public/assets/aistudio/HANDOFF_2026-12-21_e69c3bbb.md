# ACE-Step 1.5 GGUF - Full Handoff

Date: 2026-12-21
Project: `D:\github-repositorys\CPP\cpp-released-components\ace-step-1.5-gguf`
Host: Windows 11 Pro, AMD Ryzen 7 9800X3D, 31.1 GiB RAM, NVIDIA RTX 3060 12 GiB, NVIDIA driver 591.86
Build: Visual Studio/MSVC 19.50.35722.0, CUDA Toolkit 13.3, GGML 1.3.0, C++23

## 1. Executive status

The project is functionally complete for native C++ conversion, native CPU/CUDA inference, benchmark collection, and validated model presets. The legacy Python converter was removed after native C++ conversion and K-quant validation passed.

Verified:

- Clean CPU build passed 10/10 unit tests and the package consumer test.
- Clean CUDA build passed 10/10 unit tests and the package consumer test.
- CUDA builds with `GGML_CUDA_GRAPHS=ON`.
- Native model conversion passed for 67 applicable component/profile combinations.
- Three VAE K-quant combinations are explicitly marked not applicable.
- All four model stacks passed 10-second and 30-second CPU/CUDA benchmark cases.
- All 16 benchmark runs recorded zero clipped PCM samples and zero non-finite PCM samples.
- Zlib fallback and local Zlib builds now support decoding `silence_latent.pt` during native conversion.

Not claimed:

- No universal audio-quality equivalence claim is made.
- No benchmark claim is made outside the listed host/request/model stack.
- No claim is made that every possible quant/sampler/back-end cross-product was benchmarked.
- The matrix validates conversion and runtime generation, not subjective musical quality.

## 2. Repository layout

Relevant source areas:

- `src/acestep/`: engine, LM, synthesis, VAE, DiT, graph, profile, model store, and request code.
- `include/acestep/`: public C++ engine and converter API.
- `tools/convert_models.cpp`: native C++ converter CLI.
- `tools/quantize_gguf.cpp`: native GGML K-quantizer.
- `src/converter/converter.cpp`: native converter implementation.
- `benchmarks/`: native benchmark executable and repeated-run runner.
- `benchmarks/run_model_stack_matrix.ps1`: four-stack CPU/CUDA benchmark automation.
- `tools/validate_model_matrix.ps1`: staged conversion-matrix automation.
- `tests/unit/`: unit tests, including graph optimization replay tests.
- `CMakeLists.txt`: build options, GGML pin, Zlib handling, CUDA graphs, tests, and benchmarks.
- `build.ps1`: CPU/CUDA/E2E/DEBUG profiles.

Excluded by the user from the code handoff: `.models/`, `.archive/`, `.builds/`, `.dist/`, `.logs/`, `.data/`, `.docs/`, and equivalent private/generated data directories.

## 3. Converter status

The native C++ converter supports:

- BF16, F16, F32
- Q8_0
- Q4_K, Q5_K, Q6_K
- native-only Q2_K, Q3_K, Q4_0, Q4_1, Q5_0, Q5_1

The native quantizer supports Q4_K, Q5_K, and Q6_K by GGML quantization. The converter keeps vectors and non-matrix tensors in BF16 where required and does not silently produce an unquantized file under a quantized name.

Supported runtime components:

- 3 language models: 0.6B, 1.7B, 4B
- 9 DiT variants: Turbo, Base, SFT, Shift1, Shift3, Continuous, XL-Base, XL-SFT, XL-Turbo
- 1 text encoder: Qwen3-Embedding 0.6B
- 1 VAE

Presets:

- `lite`: 0.6B LM Q8_0, Qwen Q8_0, Turbo DiT Q4_K, VAE BF16
- `recommended`: 1.7B LM Q8_0, Qwen Q8_0, Turbo DiT Q8_0, VAE BF16
- `studio`: 4B LM Q8_0, Qwen Q8_0, Base DiT Q8_0, VAE BF16
- `xl-studio`: 4B LM Q8_0, Qwen BF16, XL-Base DiT Q8_0, VAE BF16

The Python converter and Python converter CI/test job were removed. The downloader remains separate and may remain Python-based.

## 4. Why the VAE has no K-quant variants

There are three entries in the matrix that are not applicable:

- `vae / q4_k`
- `vae / q5_k`
- `vae / q6_k`

This is a technical eligibility result, not a failed conversion.

The post-conversion native quantizer scans BF16 tensors and quantizes only:

1. tensors not named `null_condition_emb`;
2. tensors stored as BF16;
3. tensors with more than one dimension;
4. tensors whose row size is divisible by the target GGML block size;
5. quantization types that do not require an importance matrix.

The VAE source tensor layout contains weight normalization tensors, Snake activation vectors, scale/shift vectors, biases, and conv/transpose weight tensors. In the native post-conversion K-quant scan, no BF16 tensor had the required combination of multiple dimensions, divisible row size, eligible block target, and non-vector layout for Q4_K/Q5_K/Q6_K. The quantizer therefore reports `no eligible BF16 tensors for the selected quantization`. This is an eligibility result, not evidence that a different implementation could not quantize the VAE.

In addition, direct K-quant conversion is not the same as a semantically validated VAE quantization. The project keeps VAE weights in BF16 and has a dedicated Q8_0 path that also retains ineligible tensors in BF16. The final recommendation is:

- Keep VAE BF16 as the release default.
- Keep VAE Q8_0 as a compatibility-tested profile.
- Do not present Q4_K/Q5_K/Q6_K VAE as supported release profiles unless future implementation proves a genuinely eligible tensor layout and inference-quality parity.

## 5. Benchmark methodology

Native benchmark runner:

- Host wall-clock generation timing.
- One warmup run and three measured runs per stack/duration.
- `text2music-turbo.json`: 10 seconds, 8 Euler steps, guidance 7.0, shift 1.0, thinking disabled.
- `text2music-turbo-thinking-30s.json`: 30 seconds, 8 Euler steps, guidance 1.0, shift 3.0, thinking enabled.
- Fixed seed `20250417`.
- Flash attention enabled.
- Residency `keep-loaded` for 10 seconds and `strict` for 30 seconds.
- Medians and ranges are reported in JSON benchmark reports.

No benchmark claims should be copied across models, requests, GGML versions, drivers, or GPU architectures.

## 6. Results

Three-run generation medians:

| Stack | CPU 10 s | CPU 30 s | CUDA 10 s | CUDA 30 s |
|---|---:|---:|---:|---:|
| lite | 8.150 s | 37.426 s | 0.532 s | 5.567 s |
| recommended | 10.304 s | 52.955 s | 0.525 s | 7.558 s |
| studio | 15.985 s | 65.295 s | 0.671 s | 10.957 s |
| xl-studio | 32.246 s | 95.341 s | 1.063 s | 15.532 s |

Ranges:

| Stack | CPU 10 s | CPU 30 s | CUDA 10 s | CUDA 30 s |
|---|---:|---:|---:|---:|
| lite | 8.107–8.403 s | 35.727–37.562 s | 0.531–0.543 s | 5.538–5.622 s |
| recommended | 10.296–10.364 s | 52.151–53.801 s | 0.524–0.535 s | 7.552–7.604 s |
| studio | 15.923–16.053 s | 62.848–67.407 s | 0.659–0.671 s | 10.932–11.036 s |
| xl-studio | 32.230–32.619 s | 94.607–97.627 s | 1.062–1.064 s | 15.330–15.581 s |

All 16 final stack benchmark reports and 48 measured run entries are archived in:

`ace-step-1.5-gguf/.archive/2026-12-21-final-validation/`

The detailed JSON report names are:

- `20261221T174616000Z.json` through `20261221T181231577Z.json`.

The conversion matrix is:

`ace-step-1.5-gguf/.archive/2026-12-21-final-validation/model-matrix.json`

## 7. Historical comparison

On 2026-12-16, an official Python-vs-C++ CUDA 30-second BF16 comparison measured:

- Python: 63.466 s median, 59.331–69.213 s.
- C++: 32.279 s median, 31.907–33.048 s.

That result was GGML v1.2.0-era C++ work and a fresh-process comparison. It is not directly comparable to the fresh 2026-12-21 native repeated-run Q8_0 stack.

On 2026-12-17, a GGML 1.3.0 all-BF16 CUDA 30-second E2E stack without CUDA graphs measured 10.031 s median. The 2026-12-21 30-second CUDA Thinking Q8_0 stack with CUDA graphs measured 6.091 s median, but the request, quantization, benchmark method, and generated output stack differ.

## 8. Known issues and risks

- The matrix test proves conversion, loading, and generation; it does not prove subjective quality.
- VAE K-quant profiles are not supported.
- Native-only Q2_K/Q3_K/Q4_0/Q4_1/Q5_0/Q5_1 profiles exist, but require dedicated inference/audio validation before release.
- The XL and Studio presets may require 12 GiB VRAM, strict residency behavior, or model paging depending on system state.
- The old 2026-12-16 pre-GGML-v1.3.0 matrices are not current-version evidence.
- The benchmark reports measure model and output generation; they do not include an independent perceptual/audio-quality metric.
- Conversion of all XL variants can require substantial temporary and persistent disk space.

## 9. External review request

Ask the external AI to review source and tests, especially:

1. Root-cause optimization beyond the already reported graph/StaticGraph fixes.
2. CUDA graph correctness and actual capture/replay behavior.
3. LM, DiT, and VAE static graph lifetime and buffer reuse.
4. Quantization eligibility and numerical correctness.
5. VAE weight layout and whether a genuine, safe K-quant route exists.
6. Scheduler and backend split overhead.
7. Memory residency and 12 GiB VRAM behavior.
8. Potential data races, graph cache key issues, stale resident constants, and fallback correctness.
9. Windows-specific build/export/package issues.
10. Whether each public claim is supported by the archived evidence.

The external AI should distinguish: already fixed, likely issue, unverified hypothesis, benchmark-only observation, and breaking change.
