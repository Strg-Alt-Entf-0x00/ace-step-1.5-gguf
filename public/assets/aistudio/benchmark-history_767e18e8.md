# ACE-Step 1.5 benchmark report

**Updated:** 2026-12-17; earlier experiments retain their original dates.  
**Status:** the active comparison is this project against refreshed upstream `acestep.cpp` on CPU and CUDA. The earlier tables below are revision-specific historical evidence, not results for the refreshed reference or the current GGML upgrade. No other engine is in the active comparison. Same-code replay and perceptual quality remain separate from timing.

## Scope and method

Historical measurements below include different request lengths and timing boundaries; do not combine medians across these experiments. The active refresh uses one fixed text-to-music request, eight Euler steps, batch size one, seed 123456, and the same prompt and lyrics. Warmup and measured generation are distinguished in the older Python profiles.

This is a **golden benchmark case**, not an exact-waveform golden test: it fixes the request and captures timings, environment, revisions, and audio hashes. A seed does not guarantee bit-identical output across Python CUDA runs. Exact output equality is meaningful only within repeated runs using the same engine, model files, backend, and build; cross-engine WAV hashes are not expected to match and are not a quality metric.

Historical raw logs, resource samples, audio, model copies, and metadata were moved intact to [`the timestamped archive`](../.archive/2026-12-17_01-19-43_benchmarks/). New GGML 1.3.0 runs belong under [`the fresh run directory`](../.data/benchmarks/runs/). The active C++ reference harness is [`run_acestep_cpp_reference.py`](../.tools-py/benchmark-dev/run_acestep_cpp_reference.py); the official Python implementation is a behavior reference, not an active performance target.

## Active GGML v1.3.0 validation and comparison (2026-12-17)

The project is pinned to official GGML v1.3.0, commit
`1b7fc2e968acd728a254926a97e673ce375e0942`. CPU and CUDA Release builds each
passed 9/9 CTest tests, the installed CMake-package consumer test, and a
consumer test using the generated ZIP package. These results validate this
host and these package profiles; they do not establish support across all
hardware or toolchains.

After the public README was finalized, CPU and CUDA ZIPs were regenerated at
2026-12-17 01:50:58 CET. Their extracted CMake consumers each passed 1/1 test;
the packaged README matched the root README byte-for-byte, and the archive
entry audit found no internal reference paths. The reconfigured consumer
builds and final CTest rerun are recorded in the
[ZIP validation log](../.logs/2026-12-17_01-52-42_ggml-1.3.0_final-zip-consumer-validation.log).

| Package | Size | SHA-256 |
|---|---:|---|
| [CPU Release ZIP](../.dist/packages/2026-12-17_01-50-58_ggml-1.3.0-final-readme/cpu/acestep-1.5-gguf-1.0.0-win64.zip) | 2,719,723 bytes | `41CD8EA4DD54C0CB325423C5E4CFDA712096F89FFA41FE2FB67D8D6E28F49433` |
| [CUDA Release ZIP](../.dist/packages/2026-12-17_01-50-58_ggml-1.3.0-final-readme/cuda/acestep-1.5-gguf-1.0.0-win64.zip) | 504,151,090 bytes | `4C1092996B2F3D13F9E36A3E2559D0FF9399AFD1EDB2504E852A72EBBA8B8CD4` |

The matched BF16 request used the same four GGUF model files, prompt and lyric
text, 30-second ceiling, seed 123456, eight Euler steps, and four CPU threads.
The host was Windows 11 Pro build 26200, Ryzen 7 9800X3D (8 logical
processors), 32 GB RAM, and RTX 3060 12 GB with driver 591.86 and CUDA Toolkit
13.3. The project E2E runner starts a fresh process for every measurement and
includes process startup, model loading, inference, and output writing. The
`acestep.cpp` requests were measured after its process and models were already
loaded; measured startup was 0.529 s on CPU and 0.527 s on CUDA, and is
excluded from the request times. Do not treat these wall times as an
apples-to-apples engine ranking.

| Engine / backend | Runs | Median request / E2E wall time | Range | Output duration | CPU threads |
|---|---:|---:|---:|---:|---:|
| This project / CPU | 3 | 79.733 s | 77.692–83.684 s | 29.6 s | 4 |
| This project / CUDA, graphs OFF | 3 | 10.031 s | 9.934–15.321 s | 29.6 s | 4 |
| `acestep.cpp` / CPU | 3 | 76.123 s | 72.963–82.158 s | 30.0 s | 4 |
| `acestep.cpp` / CUDA | 3 | 8.291 s | 8.235–8.320 s | 30.0 s | 4 |

Within each engine/backend, all three output WAV files had identical hashes.
That verifies repeatability only; it is not evidence of cross-engine audio
quality or equivalence. The output duration and timing boundaries differ, and
the upstream measurements exclude process/model startup while the project
measurements include it. Report the raw measurements with these caveats and do
not derive a general performance claim.
Runs were not interleaved: project CPU preceded project CUDA, while reference
CUDA preceded reference CPU. Clock, thermal, cache, or background-load drift
may therefore affect the observed ranges.

The comparison used `acestep.cpp` revision
`dea01b490beb0a58dfd6d4b8d37bfb8392236176` with its GGML submodule at
`9b044a1dabb929ba14444fab3fdff5ddebe067ee`; the clean reference server binary
SHA-256 was
`96476c9a29eb63e9137555c472d6face576efaa7fbaa3c7d7f348e1c8a50d61d`.
Detailed model/request manifests are retained in the timestamped reference
run folders:
[CUDA](../.data/benchmarks/runs/2026-12-17_00-24-16_UTC_cpp-reference-cuda/run.json)
and [CPU](../.data/benchmarks/runs/2026-12-17_00-25-02_UTC_cpp-reference-cpu/run.json).
Project run outputs and logs retain each individual E2E result.

An initial CUDA reference run was excluded: its runner expected eight CPU
threads but the reference process reported four. It was not included in the
three valid runs; the retry used the observed four-thread configuration.

### GGML 1.3.0 CUDA graphs A/B (2026-12-17)

The graphs-ON CUDA Release build completed and passed 9/9 CTest tests. Three
fresh-process BF16 E2E runs were then compared with the three graphs-OFF runs
above, using the same model files, request, seed, thread count and host.

| CUDA graph setting | Runs | Median E2E wall time | Range | Output duration |
|---|---:|---:|---:|---:|
| OFF | 3 | 10.031 s | 9.934–15.321 s | 29.6 s |
| ON | 3 | 10.717 s | 10.451–32.922 s | 29.6 s |

All six WAVs had the same SHA-256,
`AF69918A63826C403054BD557A31FB0D1A944960B6510F00A9897CE58C30B5B9`, so this
request showed no byte-level output change. Graphs ON did not improve the
median: it was 6.8% slower in this small,
non-interleaved sample. Its first run took 32.922 s; the two later runs took
10.717 s and 10.451 s. This does not establish why the first run was slower,
nor does it support a general timing conclusion.

**Decision:** keep CUDA graphs OFF. The experiment found no repeatable
performance benefit for this workload, and the GGML option is not documented
as a generally supported ACE-Step optimization. Revisit only with a
repeatable advantage across longer runs and additional GPUs. See the
[graphs-ON build log](../.logs/2026-12-17_01-34-32_ggml-1.3.0_cuda_graphs-on-build.log)
and the three
[graphs-ON E2E reports](../.data/e2e-runs/2026-12-17_01-43-45_ggml-1.3.0_cuda_graphs-on_bf16_r01/release-e2e.json),
[run 2](../.data/e2e-runs/2026-12-17_01-44-26_ggml-1.3.0_cuda_graphs-on_bf16_r02/release-e2e.json),
and [run 3](../.data/e2e-runs/2026-12-17_01-44-37_ggml-1.3.0_cuda_graphs-on_bf16_r03/release-e2e.json).

## Historical experiment environment

The following environment and results describe the earlier experiments in
the archived record, not the current GGML v1.3.0 comparison.

- Windows 11 Pro, build 26200; AMD Ryzen 7 9800X3D, 8 physical / 8 logical processors reported to the benchmark; 32 GB RAM.
- NVIDIA GeForce RTX 3060, 12 GB VRAM, driver 591.86; CUDA toolkit 13.3. Python uses PyTorch 2.7.1+cu128 (CUDA runtime 12.8).
- SinfonAI: `ee69f0a33117194996b67f0258fc590a5ed0442b`; local ACE-Step engine: `2c9d87208e420b901308f75ff3e49bafc824e71c`; ggml 1.2.0. Built with the repository `build.bat` and local engine override.
- Official Python reference: `ca1e85fe9430179831e6bc6be790c332190a3866`.
- Historical `acestep.cpp`: `973517be024ff8b6bbd50e0adc9e308ab2ed71b3`; ggml submodule `ef4555b7aede4467a5de803b103615e0a5f30dd8`.
- HOT-Step-CPP's benchmark revision and the later upstream HEAD are tracked separately in the internal implementation survey; the benchmark applies only to the exact local revision and binary recorded in its run manifest.
- Earlier comparisons used BF16 for SinfonAI / Python and Q8_0 LM/DiT/text encoder with BF16 VAE for `acestep.cpp`; their precision caveat applies to those historical tables. The final three-engine comparison uses BF16 GGUF models for both native engines and BF16 Safetensors for Python.

## Historical results (pre GGML v1.3.0 upgrade)

**Table note:** the first table records the original pre-optimization baseline. It mixes older residency behavior and, for the C++ row, Q8 weights; it is not a current apples-to-apples ranking. Later sections record the 1.7B BF16 SinfonAI cache and persistent-server C++ measurements; the final section contains the separate three-engine fresh-process comparison. Timing boundaries still differ slightly, and the sample is too small to establish a general engine ranking.

| Engine / device | Request | Warm generation / pipeline | Cold process wall | Peak memory observed | Notes |
|---|---:|---:|---:|---:|---|
| Official Python / CUDA | 30 s, 8 steps | median **9.547 s** (three profiles) | 41.5–41.6 s | ~10.9 GiB VRAM; ~11.6 GB RSS | LM 4.57 s; DiT+VAE 2.55 s; VAE ~1.71 s; I/O and other overhead ~2.4 s. |
| SinfonAI / CUDA | 30 s, 8 steps | runs 2–3 **16.794–16.818 s**; run 1 27.753 s | ~18.8 s warm process wall | ~12.0 GiB VRAM; ~6.6 GB RSS | VAE decode ~9.14 s; DiT ~0.62 s. Runs 1–3 produce identical WAV hashes. |
| `acestep.cpp` / CUDA | 30 s, 8 steps | median **6.03 s** (three runs) | See per-run logs | See per-run resource samples | LM ~2.44–2.56 s; DiT ~0.47–0.50 s; VAE ~0.75–0.78 s. Same output hash across repeats. Q8 precision. |
| Official Python / CPU | 10 s, 8 steps | profile **24.418 s** | **70.458 s** | ~22.8 GB RSS | LM 12.782 s; DiT+VAE 7.419 s (VAE ~2.891 s); cold imports/model load dominate extra wall time. |
| SinfonAI / CPU, 4 threads | 10 s, 8 steps | warm median **32.375 s** | 52.459 s on cold run | ~7.4 GB RSS cold | First cold-cache output differed; warm runs are bit-identical to 8-thread output. |
| SinfonAI / CPU, 8 threads / auto physical cores | 10 s, 8 steps | explicit 8-thread median **22.662 s**; auto **22.619 s** | ~23.3–23.5 s | ~5.2 GB RSS | 1.43× faster than warm 4-thread baseline; output PCM hash is identical across warm 4/8-thread runs. |
| `acestep.cpp` / CPU, 4 threads | 10 s, 8 steps | **23.85 s** median | See per-run logs | See per-run resource samples | Q8. |
| `acestep.cpp` / CPU, 8 threads | 10 s, 8 steps | **14.9 s** (two measured repeats) | See per-run logs | See per-run resource samples | About 1.60× faster than its 4-thread run; output is bit-identical across thread counts. Q8. |

The requested 30-second audio decodes to about 29.6 s in the BF16 SinfonAI/Python paths and about 29.2 s in the tested C++ Q8 path. Use the per-run logs for exact request/output lengths and stage timings.

## Historical findings and safe changes

1. **The original 12 GB SinfonAI CUDA slowdown was VRAM residency pressure.** The 30 s BF16 model set was configured to keep every model resident from the 10 GB VRAM tier upward. Disabling persistent residency while preserving the same BF16 weights, output, and inference settings cuts the measured VAE stage by about 10.4×. This is a memory-policy result, not evidence that the underlying convolution kernel itself was 10× slower.
2. **Thread selection mattered on CPU.** The previous 4-thread SinfonAI default underused this host. The engine now passes its chosen thread count through to the local ACE-Step backend; automatic selection uses detected physical cores, and an environment override supports controlled runs. 8 threads gave ~30% lower warm generation time than 4 threads with identical PCM on repeated warm runs.
3. **The release-default VAE path remains `ggml_conv_1d`.** A prior direct-convolution comparison was confounded by a different precision/residency configuration. A separate opt-in candidate has now been evaluated under matched settings below; it changes audio numerics and remains disabled by default pending perceptual review.
4. **Do not claim equal quality from speed alone.** The C++ reference uses Q8 for major networks while the comparable SinfonAI/Python runs use BF16. No blinded listening panel or validated perceptual metric has been run. The deterministic hash checks show repeatability, not fidelity to another engine.
5. **The old resident policy exhausted practical VRAM headroom.** Its sampled peak was about 12,002 MiB on a 12,288 MiB device. The validated strict-residency build peaked at 6,595–6,889 MiB across four equivalent BF16 runs, leaving substantially more room for desktop load and longer work. The current model-size reserve is still only validated on this one GPU.

## Reproduction

For Python, prepare the pinned reference once; each run gets a new timestamped output folder:

```bat
tools-py\acestep_prepare_inference_benchmark.bat
tools-py\acestep_benchmark_inference.bat python-cuda-new --mode profile --device cuda --lm-backend pt --config-path <official-model-config> --lm-model acestep-5Hz-lm-1.7B --example example_01.json --thinking --use-cot-metas --use-cot-caption --use-cot-language --seed 123456 --inference-steps 8 --guidance-scale 1.0
```

The locally preserved benchmark request is [`inputs/sinfonai-golden-v1.json`](../.archive/2026-12-17_01-19-43_benchmarks/inputs/sinfonai-golden-v1.json); the private runner resolves it without modifying the reference checkout. The public launcher can instead use an example included in the pinned reference. Run each comparison at least three times after model loading, retain raw logs, and report median plus range.

## Validation status and limits

- SinfonAI was rebuilt using `build.bat`; all six CTest groups passed. The full audio-io pipeline smoke reported 269,175 assertions passed.
- CPU thread-count outputs were compared at PCM level; warm SinfonAI 4/8-thread output hashes match. CUDA SinfonAI and C++ reference repeats also have identical full-file hashes within each engine.
- Python CUDA runs with the same seed did **not** produce identical PCM. Treat Python's fixture as a fixed benchmark request, not an exact-byte golden output.
- One CPU/GPU host is insufficient to claim broad CPU-family or GPU-vendor performance. No Ryzen 9800X3D cache-specific tuning has been attempted. No official perceptual quality evaluation has been completed.
- The Python profiler emits a warning that torchao's compiled extension is incompatible with the installed PyTorch build; this benchmark uses the official PyTorch backend and its observed fallback path. The Python and C++ model precision/backend differences need to be held constant in any quality-focused follow-up.
- A wrapper invocation initially used a relative checkpoint path that resolved inside the Python clone and failed; the successful reference run uses the absolute, existing checkpoint path. No model download was required for the successful run.

## Next profiling targets

1. Re-profile the current strict-residency BF16 path with Nsight Systems/Compute to separate VAE kernel time, allocation/paging, and synchronization now that residency pressure is removed. Validate every candidate against the BF16 baseline PCM/hash; do not retain candidates that alter audio without a justified quality study.
2. Profile the Python and reference VAE implementations under the same output length and precision where supported, then compare graph structure, convolution layouts, activation dtype, and backend kernel selection.
3. Repeat CPU tests with SMT enabled/disabled and a second CPU family, and GPU tests on a second NVIDIA architecture plus one supported non-NVIDIA backend. Record power, clock, thermals, and competing GPU use.
4. Establish a controlled quality protocol before evaluating Q8, lower precision, step reduction, or architecture/kernel substitutions.

## CUDA graph toggle experiment (2026-12-10)

A/B checked the local GGML CUDA graph option with the same SinfonAI release harness, local ACE-Step checkout, BF16 model set, CUDA0 (RTX 3060), 30-second request, seed 123456, 8 steps, batch size one, and four CPU threads. The option was toggled through CMake and each build used `build.bat`; the historical notes record both builds passing all six CTest groups. The original timestamped build logs are no longer retained, so this is historical evidence rather than independently reverified build output.

| CUDA graphs | Warm repeats | Pipeline median | DiT median | VAE median | WAV SHA-256 |
|---|---:|---:|---:|---:|---|
| ON | 2 | 18.127 s | 618.95 ms | 10.461 s | `70D3566FE39586B8482718FD7BD5ED5C9B5326BDAE30790361BCC41AB72FA833` |
| OFF | 3 | 18.320 s | 632.2 ms | 10.537 s | same |

All five WAV outputs were byte-identical. Graphs ON was nominally ~1.1% faster end-to-end, ~2.1% for DiT, and ~0.7% for VAE in these short repeats. Those differences are too small to separate from clock/scheduling variation with this sample size. An initial graphs-ON cold-cache run took 39.426 s and was excluded from the warm comparison; its unusually slow load stages make it unsuitable as a steady-state measurement. No quality change was observed in the exact output artifact for this fixed seed/request.

**Decision:** retain the upstream/default OFF setting in the active release build. This experiment provides no statistically credible performance win, while enabling graphs adds another architecture-sensitive runtime path. Revisit only with a repeatable advantage across longer runs and more than one GPU. Current `build/CMakeCache.txt` has `GGML_CUDA_GRAPHS=OFF` and the local ACE-Step path set. Run artifacts are under `runs/sinfonai-cuda-graphs-{on,off}-run-*`.

## Model residency and VRAM A/B (2026-12-10)

The SinfonAI hardware policy had enabled `keep_loaded` on a 12 GB RTX 3060. The tested BF16 set contains 9.35 GiB of GGUF files; the Q8 set contains 5.26 GiB. While persistent residency avoids reloading between stages, it leaves too little working room for the VAE on this card. The same seed/request and engine build were rerun with strict stage residency (release model weights after each stage), and the WAVs were compared byte-for-byte.

| Model set / residency | Repeats | Pipeline median | VAE median | Peak GPU memory sampled | Output SHA-256 |
|---|---:|---:|---:|---:|---|
| BF16 / resident, prior build | 3 | 18.320 s | 10.537 s | 12,002 MiB | `70D3566FE39586B8482718FD7BD5ED5C9B5326BDAE30790361BCC41AB72FA833` |
| BF16 / strict, current policy | 4 | 8.861 s | 1.016 s | 6,740 MiB median | same |
| Q8 LM + DiT, BF16 VAE / resident | 1 | 11.976 s | 1.757 s | 11,908 MiB | `8B1A98A908E5D1D1A01BAF376EF8D074E65AACB4AA6F976F23934C279B6B8D67` |
| Q8 LM + DiT, BF16 VAE / strict | 1 | 6.522 s | 1.026 s | 7,002 MiB | same |

For BF16, strict residency reduced pipeline time by 51.6%, VAE time by 90.4%, and sampled GPU peak by 43.8%. The four strict runs ranged from 8.853 to 8.951 s pipeline time and 1.015 to 1.018 s VAE time. All four outputs have the same complete-file hash as the three earlier BF16 CUDA baselines. The Q8 diagnostic also became faster under strict residency and retained the same output hash across the cached/strict pair. The Q8 pair is one run per condition and is only indicative; it is not an audio-quality comparison between quantizations.

The application now estimates the four selected GGUF model files' combined size and allows persistent residency only when that disk-footprint estimate plus an 8 GiB activation/display reserve fits in detected dedicated VRAM. This conservatively selects strict residency for both measured sets on the 12 GB RTX 3060. The reserve is an engineering guard derived from the measured BF16 30 s VAE working set on this host; validate it on 16 GB, 24 GB, AMD, Intel, and integrated GPUs before claiming cross-device optimality. The modified code is `SinfonAI/src/ai/acestep_engine.cpp`. The historical notes report all six CTest groups passing, but the original build log is no longer retained; the run artifacts remain archived below.

Earlier Nsight profiles remain useful for locating expensive operators, but the prior comparison of the BF16 local `conv2d_implicit_gemm_f16` experiment against the Q8 reference was confounded by different model precision and the old residency policy. It must not be interpreted as a controlled kernel-to-kernel 100× comparison. The release-default local VAE path remains the original `ggml_conv_1d`; the separately controlled opt-in `ggml_conv_2d_direct` experiment is reported below.

A fresh Nsight Systems capture of the strict-residency BF16 path is retained at [`profiles/nsys/sinfonai-bf16-strict-residency/sinfonai-bf16-strict-cuda.nsys-rep`](../.archive/2026-12-16_22-50-00_benchmark-legacy/profiles/nsys/sinfonai-bf16-strict-residency/sinfonai-bf16-strict-cuda.nsys-rep), with [`stats-kernels-mem-api.txt`](../.archive/2026-12-16_22-50-00_benchmark-legacy/profiles/nsys/sinfonai-bf16-strict-residency/stats-kernels-mem-api.txt). It recorded 0.437 s in `im2col_kernel<__half>` across 32 calls, down from 6.202 s in the earlier resident BF16 profile. `mul_mat_f<__nv_bfloat162>` was the largest kernel family at 1.295 s across 16,576 calls. CUDA host-to-device copy events accumulated 2.140 s in the trace; copy/API times overlap GPU work and must not be added to pipeline time. Matrix-kernel efficiency, weight movement, and repeated-generation cache behavior are the next targets; the instrumented run itself is not used for headline timing.

## VAE decoder weight cache and workspace release (2026-12-10)

The VAE decoder is a relatively small 161.1 MB on this BF16 model but took about 0.62 s to reload for every generation. A new opt-in model-store policy retains only those decoder weights on GPUs whose detected dedicated memory is at least 11.5 GiB. After every direct or tiled decode, the GGML graph context, scheduler/gallocr activation buffers, graph metadata, and scratch input are released; the next decode reconstructs its scheduler. Other model modules still follow strict eviction. This threshold captures the tested 12 GB RTX 3060 while leaving smaller devices on strict residency. The code is in SinfonAI `src/ai/acestep_engine.cpp` and ACE-Step `src/acestep/model-store.*`, `src/acestep/engine.cpp`, and `src/acestep/vae.h`.

| Policy / request | Repeats | Warm pipeline times | GPU peak sampled | WAV SHA-256 |
|---|---:|---:|---:|---|
| Strict residency, 30 s | 3 | 9.812 / 6.525 / 6.525 s | 6,888 MiB | `D4C30C0B7B61F89430A0D955CCBDF59B0B33951CD643E255C62605AACBCCF21C` |
| Cache VAE weights + release work buffers, 30 s | 3 | 7.021 / 5.888 / 5.887 s | 6,855 MiB | same |

The two warm repetitions improved from 6.525 s to a 5.888 s median (0.637 s, about 9.8%). The measured VAE decode itself remained effectively unchanged at 1.003–1.008 s; the gain matches avoiding the 0.625 s decoder reload. The strict and cached 30 s WAVs are byte-identical across all six outputs. GPU peaks in this paired run were effectively equal. A separate cache run sampled 7,827 MiB while desktop GPU utilization varied; that shows system-wide GPU sampling is noisy and the isolated paired run is the useful memory comparison. Cold/first-repeat timing varied substantially, so the modest steady-state gain should be interpreted as decoder-load avoidance, not a general 9.8% inference acceleration.

The tiled path was exercised at 60 s: three VAE tiles produced the expected 60.00 s output. One strict-policy and two cached generations were byte-identical (SHA-256 `65DE35003AA19E0650A35EA17990EF88F34C6881FD78990562801CE1908BFBDE`). The strict pipeline took 10.492 s and cached took 10.517 / 9.396 s; VAE decode itself was 2.308 s strict and 2.289–2.321 s cached. Sampled GPU peaks were 6,985 MiB strict and 6,985 MiB / 6,993 MiB cached. This validates exact parity through the three-tile path and scheduler recreation, though the single strict run is not enough for a performance conclusion.

**Decision:** keep this limited cache on devices reporting at least 11.5 GiB dedicated VRAM. It avoids about 0.6 s of decoder loading on warm 30 s requests on this 12 GB card, leaves other modules strictly evicted, and preserved exact output in both direct and three-tile decoding. Broader GPU-memory pressure and AMD/Vulkan still need validation. The historical notes report all six SinfonAI CTest groups passing, but the original build log is no longer retained. Full run logs and audio are in [`runs/2026-12-10_06-00-23Z_sinfonai-bf16-vae-weight-cache-workspace-release-repeat3-run-02`](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_06-00-23Z_sinfonai-bf16-vae-weight-cache-workspace-release-repeat3-run-02), [`runs/2026-12-10_06-02-08Z_sinfonai-bf16-vae-weight-cache-workspace-release-repeat3-run-03`](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_06-02-08Z_sinfonai-bf16-vae-weight-cache-workspace-release-repeat3-run-03), [`runs/2026-12-10_06-03-17Z_sinfonai-bf16-vae-cache-tiled60-repeat2-run-01`](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_06-03-17Z_sinfonai-bf16-vae-cache-tiled60-repeat2-run-01), and [`runs/2026-12-10_06-05-18Z_sinfonai-bf16-vae-strict-tiled60-run-01`](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_06-05-18Z_sinfonai-bf16-vae-strict-tiled60-run-01).

## CPU thread scaling and VAE cache (2026-12-10)

The current Release build was tested on the Ryzen 7 9800X3D (8 physical / 16 logical cores) with the same SinfonAI model set, seed 123456, 10-second request, 8 Euler steps, and three repeated generations per setting. The generated full-file SHA-256 was identical for every generation at 8, 12, and 16 threads (`21010F199E4ABC8C28391103BEAED1E55FF82F71D86261E8557B574C1E2CB52C`).

| CPU threads | Pipeline times (3 repeats) | Median / range | Peak RSS |
|---:|---:|---:|---:|
| 8 | 17.464 / 16.303 / 18.132 s | 17.464 s / 1.829 s | 4.92 GiB |
| 12 | 17.320 / 16.956 / 17.234 s | 17.234 s / 0.364 s | 5.79 GiB |
| 16 | 17.237 / 16.346 / 17.028 s | 17.028 s / 0.891 s | 6.06 GiB |

Sixteen threads gave the lowest sample median, but only 2.5% below 8 threads; the small sample ranges overlap and the 16-thread peak RSS was about 1.14 GiB higher. Twelve threads were the most consistent in this run. This does not justify replacing the physical-core default with a universal logical-core setting. Keep the explicit `ACESTEP_CPU_THREADS` override and gather more controlled repetitions and another CPU family before changing automatic policy. The 8-thread DiT stage was the dominant compute stage (~5.93–6.86 s); VAE took ~3.51–3.77 s and LM decode ~2.19 s. Build records confirm GGML CPU was compiled with `/arch:AVX512`, OpenMP, and CPU repacking on this Zen 5 host. The build cache's `GGML_NATIVE=ON` therefore creates a host-specialized binary; it must not be used as evidence of safe execution on a CPU without AVX-512. An isolated runtime-dispatch build now works on this host; whether it should become the general release default remains open pending cross-hardware and memory validation.

The VAE weight cache is now also enabled for forced CPU mode when Windows reports at least 16 GiB system RAM. In the 8-thread, 10-second A/B, strict-mode pipeline times were 17.464 / 16.303 / 18.132 s; cached-mode times were 17.122 / 15.428 / 16.366 s. The cached warm median was 16.366 s, but these short serial samples are noisy; attribute only the measured 0.642 s avoided VAE load, not a statistically established overall acceleration. All six WAVs matched byte-for-byte (`21010F...2CB52C`). On the 60-second four-tile CPU path, strict took 83.487 s and cached took 83.399 s; VAE decode itself was 27.036 / 27.549 s. Both were the same exact WAV (`0188532EFC6B2E4E9D4FC8F8BE3E7441509C3CB9047F5438D3AF52111DDA12C7`). One run per condition does not resolve a pipeline speed effect, but it verifies output parity and tiled workspace recreation on CPU. Cache adds the decoder's ~161 MB to retained process RAM. The historical notes report all six CTest groups passing, but the original build log is no longer retained. Raw runs: [`CPU 8 threads, strict`](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_06-10-22Z_sinfonai-bf16-cpu-8threads-repeat3-01), [`12 threads`](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_06-15-50Z_sinfonai-bf16-cpu-12threads-repeat3-01), [`16 threads`](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_06-14-42Z_sinfonai-bf16-cpu-16threads-repeat3-01), [`CPU VAE cache repeats`](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_06-19-21Z_sinfonai-bf16-cpu-8threads-vae-cache-repeat3-01), [`CPU VAE cache 60 s`](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_06-20-36Z_sinfonai-bf16-cpu-8threads-vae-cache-tiled60-01), and [`CPU strict 60 s`](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_06-22-44Z_sinfonai-bf16-cpu-8threads-vae-strict-tiled60-01).

### Optional Windows CPU all-variants dispatch (2026-12-10)

Built with `build.bat --cpu-all-variants` and explicit local ACE-Step/Parakeet source overrides. The isolated build configured `GGML_CPU_ALL_VARIANTS=ON`, `GGML_BACKEND_DL=ON`, `GGML_NATIVE=OFF`, and `GGML_CPU_REPACK=ON`, produced nine CPU variant DLLs, and installed those alongside the CUDA and Vulkan backends. The historical notes report all five SinfonAI CTest targets passed, but the original build log is no longer retained. The [score probe](../.archive/2026-12-16_22-50-00_benchmark-legacy/validation/ggml-cpu-dispatch-score.txt) is archived.

The host was Windows 11 Pro build 26200 with an AMD Ryzen 7 9800X3D; Windows exposed eight logical processors to this run. With the same 10-second, 8-step vocal request, seed 123456, and eight CPU threads, outputs from the standard native build and the dynamic-dispatch build all had the same complete WAV SHA-256 (`21010F199E4ABC8C28391103BEAED1E55FF82F71D86261E8557B574C1E2CB52C`). Thus this case had exact waveform parity.

| Build mode | Pipeline times (3 repeats) | Median / range | Peak working set |
|---|---:|---:|---:|
| Standard native CPU build | 17.464 / 16.303 / 18.132 s | 17.464 s / 1.829 s | 4.92 GiB |
| Runtime CPU variants | 16.896 / 15.716 / 15.619 s | 15.716 s / 1.277 s | 5.79 GiB |

The runtime-dispatch median in this initial unpaired sample was 10.0% lower, but the timing ranges overlap. This was only an early signal and is superseded by the controlled paired comparison below. Its higher sampled working-set peak was not reproduced in the larger follow-up.

GGML's score probe gave the `icelake` feature tier the unique top score on this AMD host (1417; next was `cascadelake` at 1161), and direct process inspection confirmed that the smoke test loaded only `ggml-cpu-icelake.dll` among CPU plugins. These names represent GGML instruction-feature tiers, not CPU vendor detection. The patch also supplies the missing VBMI feature-score definition to the MSVC Cannon Lake/Ice Lake score objects. Raw audio and resource samples are in [`sinfonai-bf16-cpu-dispatch-8threads-repeat3-01`](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_07-16-51Z_sinfonai-bf16-cpu-dispatch-8threads-repeat3-01); loaded runtime modules are recorded in the [archived runtime probe](../.archive/2026-12-16_22-50-00_benchmark-legacy/validation/cpu-dispatch-runtime-probe).

SinfonAI supplies registry-backed compatibility implementations for the CPU entry points called by the pinned Parakeet library. The portable runtime-dispatch build exposed that Parakeet could start before GGML's dynamic backends had been registered; the shared `call_once` loader now initializes the process registry before either ACE-Step or ASR uses it. With the local Parakeet Q8 model and tagged FLAC reference file, the model-backed ASR integration test passed: 349 timed words, an 83% exact-word match estimate, and three omitted lines. This validates model loading, transcription, alignment-gate behavior, and fallback-safe output plumbing on the current host; it is not a gold-reference accuracy test or proof of word-exact singing alignment. The runtime-dispatch build log recorded CUDA, Vulkan, and selected Ice Lake-tier CPU plugins. Other CPU families and older instruction sets have not yet been exercised on physical hardware.

### Paired CPU dispatch follow-up (2026-12-10)

To resolve the noisy first comparison, ten one-generation process pairs were run in counterbalanced order (native then dispatch, then dispatch then native). Both binaries used the same SinfonAI and ACE-Step source state, fixed vocal request, models, seed 123456, 8 Euler steps, and eight CPU threads. Each of the 20 outputs had the same complete WAV hash (`21010F199E4ABC8C28391103BEAED1E55FF82F71D86261E8557B574C1E2CB52C`).

| Build mode | Mean | Median | Range |
|---|---:|---:|---:|
| Native CPU | 16.492 s | 16.420 s | 16.338–16.722 s |
| Runtime CPU variants | 16.567 s | 16.524 s | 16.414–16.822 s |

The paired dispatch-minus-native difference averaged **+74.8 ms (+0.454%)**, with an approximate paired t 95% interval of **+2.7 to +146.9 ms**. This request therefore provides no evidence that runtime dispatch speeds up generation on this host; its measured effect is slightly slower and below half a percent. For the general Windows x64 release, prefer runtime feature dispatch so the package does not assume the build host's ISA; retain `--cpu-native` as an isolated, host-specialized performance reference. This policy is now implemented in both CMake defaults and `build.bat`; Windows x64 release builds use runtime dispatch, while non-Windows defaults remain unchanged. Physical validation on older Intel/AMD processors remains necessary before claiming tested compatibility across those families.

Median one-second-sampled process peaks were effectively equal: working set 3.286 GiB native vs 3.287 GiB dispatch; private bytes 3.575 GiB for both. The earlier apparent memory gap was sampling variation. These results cover one fixed request on one Ryzen 7 9800X3D system; they do not prove behavior on Intel, older AMD, or CPUs without AVX-512. Raw captures are in [`the initial paired runs`](../.archive/2026-12-17_01-19-43_benchmarks/runs/sinfonai-cpu-dispatch-ab/) and [`the follow-up runs`](../.archive/2026-12-17_01-19-43_benchmarks/runs/sinfonai-cpu-dispatch-ab-followup/); the consolidated rows and paired analysis are [`combined-ab-summary.csv`](../.archive/2026-12-17_01-19-43_benchmarks/runs/sinfonai-cpu-dispatch-ab-followup/combined-ab-summary.csv) and [`sinfonai-cpu-dispatch-ab-analysis.txt`](benchmark-development/sinfonai-cpu-dispatch-ab-analysis.txt). The repeatable runner is [`run_sinfonai_cpu_dispatch_ab.ps1`](../.tests/benchmark-dev/run_sinfonai_cpu_dispatch_ab.ps1).

After the default-policy change, `build.bat --cpu-native` was built in its own folder and completed all five CTest targets; its deployment is isolated at `install-cpu-native`. The original build log is no longer retained. This historical result records the reference-build switch without replacing the standard or portable install trees.

## VAE direct-convolution candidate and backend routing (2026-12-10)

The upstream `acestep.cpp` implicit-GEMM idea was ported as an opt-in comparison path in the local ACE-Step VAE. `ACESTEP_VAE_IMPLICIT_GEMM` defaults to `OFF`; the existing `ggml_conv_1d` remains the release path. SinfonAI's `build.bat --cpu-native-direct-conv` builds and deploys a separate candidate package at `install-cpu-ndc` for controlled A/B runs.

The first Vulkan-labelled run was invalid. All six process logs in [`sinfonai-vae-implicit-gemm-vulkan-ab`](../.archive/2026-12-17_01-19-43_benchmarks/runs/sinfonai-vae-implicit-gemm-vulkan-ab) say `[Load] LM backend: CUDA0`; the old engine cleared the backend override for Vulkan and GGML selected CUDA. Do not use those rows as Vulkan evidence. The issue is fixed: SinfonAI now requests `CPU`, `CUDA0`, or `Vulkan0` explicitly, ACE-Step warns and falls back if a requested device is unavailable, and the smoke harness checks the active backend before recording a run. Native and runtime-dispatch builds both passed CPU/CUDA0/Vulkan0 model-backed smoke runs. The runtime-dispatch CPU run also logged the selected `ggml-cpu-icelake.dll`. Vulkan device enumeration on this host reports Vulkan0 = NVIDIA GeForce RTX 3060 and Vulkan1 = AMD Radeon Graphics (UMA); only Vulkan0 was benchmarked here. The smoke outputs and device logs are in [`backend-selection-smokes-2026-12-10`](../.archive/2026-12-17_01-19-43_benchmarks/runs/backend-selection-smokes-2026-12-10).

Counterbalanced A/B runs used the same SinfonAI harness, models, prompt, seed and output duration per row. Output hashes were stable within each variant. Paired time confidence intervals below are from the captured run analysis; signal metrics compare the VAE candidate WAV against the reference WAV and do not measure perceived musical quality.

| Backend / host | Pairs and request | Pipeline change, candidate vs reference | VAE decode change | PCM / spectral difference |
|---|---|---:|---:|---|
| CPU / Ryzen 7 9800X3D, 8 threads | 3 × 10 s | −4.10%; 95% CI [−1,548.5, +191.2] ms (includes zero) | −9.60%; 95% CI [−398.8, −247.7] ms | SNR 67.99 dB; relative spectral error 0.000284; max PCM delta 96 |
| CUDA0 / RTX 3060 | 6 × 30 s, 4 threads | −7.33%; 95% CI [−788.8, −263.6] ms | −36.61%; 95% CI [−391.4, −366.0] ms | SNR 45.72 dB; relative spectral error 0.003670; max PCM delta 2,089 |
| Vulkan0 / RTX 3060 | 8 × 30 s, 4 threads | −12.03%; 95% CI [−1,097.8, −1,052.1] ms | −49.99%; 95% CI [−1,075.4, −1,052.4] ms | SNR 41.54 dB; relative spectral error 0.006990; max PCM delta 1,849 |

CPU and CUDA analysis are in [`the CPU A/B`](../.archive/2026-12-17_01-19-43_benchmarks/runs/sinfonai-vae-implicit-gemm-cpu-ab/analysis.md) and [`the CUDA A/B`](../.archive/2026-12-17_01-19-43_benchmarks/runs/sinfonai-vae-implicit-gemm-ab/analysis.md); the corrected Vulkan results and raw samples are in [`the eight-pair Vulkan A/B`](../.archive/2026-12-17_01-19-43_benchmarks/runs/sinfonai-vae-implicit-gemm-vulkan-ab-repeat8/analysis.md). Exact backend smoke logs are in the adjacent output folder. All three builds used `build.bat`: runtime-dispatch build `09:39` (external SinfonAI build log), direct candidate `09:53` (external SinfonAI build log), and restored native/default reference `09:55` (external SinfonAI build log); each completed all five CTest groups. The runtime-dispatch build also confirms that Parakeet's CPU API references link through SinfonAI's GGML registry compatibility shim. The model-backed runtime was subsequently validated in the portable build; see the text-encoder-cache section for the current six-test result.

**Decision:** keep `ACESTEP_VAE_IMPLICIT_GEMM=OFF` for all default builds. The measured speedups are real on the tested fixed requests, but the output is numerically different on CPU, CUDA and Vulkan. SNR and spectral distance cannot establish that the generated music is perceptually unchanged or better. No blinded listening panel or validated music-quality evaluation has been completed. Do not ship the candidate as the default until that quality gate passes. Results cover Windows 11 build 26200, Ryzen 7 9800X3D, RTX 3060 12 GB, CUDA 13.3, Vulkan SDK 1.4.350 and GGML 1.2.0 commit `4b32604`; they do not establish best-in-market performance or behavior across Intel, older AMD, AMD GPU, integrated-GPU Vulkan1, or other architectures.

## Text-encoder weight cache (2026-12-10)

The ACE-Step model store can retain the BF16 text-encoder weights (~1.1 GiB) between generations while still evicting the LM, conditional encoder, DiT, and their graph/workspace allocations according to the existing strict policy. On the Windows 11 Pro build 26200 / Ryzen 7 9800X3D / RTX 3060 12 GiB test system, the same CUDA0 model set, fixed request, seed `123456`, eight Euler steps, and local ACE-Step checkout were used for each condition. All measured samples use the same test binary and backend. For 30-second requests, three counterbalanced process pairs (three generations per process) were run; all 18 WAV outputs across both policies had SHA-256 `88FE9DCEB8360F38AB90AE33F17CA674D90A58689538E4F4B68E862CF2863FA6`.

| 30 s process pair | Strict warm median | Text-cache warm median | Paired change | Sampled peak GPU memory (strict / cache) |
|---:|---:|---:|---:|---:|
| 1 | 7.747 s | 7.278 s | −469 ms | 9,157 / 10,245 MiB |
| 2 | 7.707 s | 7.263 s | −444 ms | 9,101 / 10,305 MiB |
| 3 | 7.714 s | 7.260 s | −454 ms | 9,157 / 10,240 MiB |

Across all three paired medians, the mean warm-generation reduction was 456 ms (5.90%; median 454 ms; range 444–469 ms). This is a small local sample, not a population-wide performance guarantee. All 18 WAVs have exact waveform parity. Across the three cache processes, the sampled system-wide GPU peak was 10,240–10,305 MiB, versus 9,101–9,157 MiB under strict eviction; paired deltas were about 1.1–1.2 GiB. One-second `nvidia-smi` sampling includes display/other-process allocations and is not a process-local VRAM measurement.

A separate three-generation 60-second A/B on the CPU-native reference build exercised the three-tile VAE path. Strict times were 10.539 / 9.458 / 9.460 s and cached times were 10.529 / 8.998 / 8.991 s. The two warm samples per process average 9.459 s strict and 8.994 s cached (−465 ms, −4.91%); with only one process per policy this is a validation signal, not a statistically established 60-second performance claim. The cache peak was 9,675 MiB versus 8,531 MiB strict. All six 60-second WAVs were byte-identical across policies (SHA-256 `EB60E83693DADE74902FAF2C47E9C64B9A6DC9662322C156EB25F1CD1A9F837D`) and exactly 60.00 seconds.

The portable Windows runtime-dispatch build was also tested on 30-second requests using one strict/cache process pair with three generations per process. The strict process warm mean was 6.032 s; the cache process warm mean was 5.620 s (−412 ms, −6.82%). The store logs confirm `VAE_DECODER_CACHE` and `TEXT_ENCODER_VAE_DECODER_CACHE` respectively. All six outputs were byte-identical within this pair (SHA-256 `D9BDE7DB998F7CC3476F96A6AFF0169605E89FCCCAD06E47FC880BB94ACD4A60`). Sampled GPU peaks were 8,531 MiB strict and 9,690 MiB cached (+1,159 MiB). This is one paired runtime-dispatch sample, separate from the CPU-native three-pair estimate; it confirms the feature works in the standard release build, not a cross-machine performance claim.

On that same portable runtime-dispatch build, one strict and one cached 60-second generation each decoded all three VAE tiles to exactly 60.00 s. Both WAVs shared SHA-256 `EB60E83693DADE74902FAF2C47E9C64B9A6DC9662322C156EB25F1CD1A9F837D`. Times were 11.240 s strict and 10.985 s cached, with sampled GPU peaks of 8,653 and 9,797 MiB (+1,144 MiB). One sample per condition is a tiling, parity, and memory smoke only; it is not used as a 60-second speed estimate. Neither the 60-second cache run nor the 30-second measurements guarantee safety under arbitrary concurrent GPU load.

The text-weight cache is automatic only on the existing >=16 GiB policy branch when all-model residency is not selected. On smaller GPUs it remains an explicit development opt-in, ignored below 11.5 GiB as reported by SinfonAI's hardware probe; this includes the tested 12 GiB-class RTX 3060 despite DXGI reporting slightly less than 12.0 GiB. Keep it opt-in on 12 GiB until concurrent-GPU-load and longer-duration stress testing is completed. This is an optimization for repeated generations: it adds roughly 1.1 GiB of resident weights and does not materially improve the first generation in a process. It is not evidence that ACE-Step or SinfonAI is faster than the upstream Python/C++ references, or that performance is optimal on other GPUs.

A first portable-build smoke requested the cache while the guard was still set to 12.0 GiB; the store log showed `VAE_DECODER_CACHE`, so [`the strict request`](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_11-57-27Z_sinfonai-bf16-cuda-runtime-dispatch-strict-text-cache-ab30-run-01) and [`the rejected cache request`](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_11-57-53Z_sinfonai-bf16-cuda-runtime-dispatch-cache-text-cache-ab30-run-01) are retained as an invalid activation attempt and excluded from all A/B calculations. The guard now matches the tested VAE-cache floor of 11.5 GiB, and the smoke runner rejects any cache-requested run whose store log does not confirm `TEXT_ENCODER` retention.

The local-cache implementation is in ACE-Step `include/acestep/engine.hpp`, `src/acestep/engine.cpp`, and `src/acestep/model-store.*`; SinfonAI controls the device-tier guard in `src/ai/acestep_engine.cpp`. The shared GGML loader is in SinfonAI `src/ai/ggml_runtime.*` and is used by the local ACE integration and Parakeet adapter. The 30-second CPU-native artifacts are [the initial screen](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_11-30-24Z_sinfonai-bf16-cuda-text-encoder-cache-screen-repeat3-run-01), [pair 2 cache](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_11-31-52Z_sinfonai-bf16-cuda-text-encoder-cache-pair02-run-01) / [strict](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_11-32-26Z_sinfonai-bf16-cuda-text-encoder-baseline-pair02-run-01), and [pair 3 strict](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_11-33-00Z_sinfonai-bf16-cuda-text-encoder-baseline-pair03-run-01) / [cache](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_11-33-34Z_sinfonai-bf16-cuda-text-encoder-cache-pair03-run-01). The portable runtime-dispatch pair is [strict](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_12-01-46Z_sinfonai-bf16-cuda-runtime-dispatch-strict-cache-confirmed-ab30-run-01) / [cache](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_12-02-13Z_sinfonai-bf16-cuda-runtime-dispatch-cache-confirmed-ab30-run-01). The 60-second portable artifacts are [strict](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_12-03-31Z_sinfonai-bf16-cuda-runtime-dispatch-strict-cache-confirmed-tiled60-run-01) and [cache](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_12-03-48Z_sinfonai-bf16-cuda-runtime-dispatch-cache-confirmed-tiled60-run-01); CPU-native 60-second repeats and one-generation safety captures are also retained. The final portable runtime-dispatch `build.bat` run using the local ACE checkout passed all six CTest targets, including the model-backed Parakeet integration test (`../../../../ai-projects/sinfonai/.logs/2026-12-10_13-12-33_build.log`).

### Warm-generation phase profile (2026-12-10)

The same portable CUDA0 smoke captures expose per-stage timings for the 30-second BF16 request. On warm strict-policy iterations, the logs show roughly 1.46–1.49 s for ACE-LM, 0.44–0.46 s to load the text encoder, 0.44–0.45 s to load the condition encoder, 1.08–1.10 s to load the DiT, 0.61 s for DiT inference, and 1.01–1.06 s for VAE decode. With text caching, subsequent iterations skip the text-encoder load; condition-encoder and DiT loads remain. This is consistent with the measured ~0.41 s paired end-to-end benefit, not a change to model output.

The next memory/latency candidate is retaining the condition encoder (about 1.16 GB measured weights; about 0.44 s per observed reload). It is **not implemented or enabled**. Any trial must compare a same-binary strict/cache pair, enforce the active store policy in the runner, check device-memory headroom and failure recovery, and require byte-identical WAVs before considering a default. The LM load is another ~0.53 s warm-stage cost, but its KV-cache and mutable request state make it a higher-risk follow-up than a stateless encoder. These stage readings come from one process per policy with three generations and should guide experiments rather than be treated as a general performance guarantee. Raw logs are in the strict and cached portable run directories linked above.

## Matched 1.7B BF16 SinfonAI text-encoder-cache comparison (2026-12-10)

Three paired process comparisons used the same 1.7B BF16 LM, Turbo BF16 DiT, BF16 text encoder and BF16 VAE model set; CUDA0, four CPU threads, 30-second vocal fixture, eight Euler steps, guidance 1.0, and seed 123456. The two process orders were counterbalanced across pairs (no-cache/cache; cache/no-cache; no-cache/cache). Each process generated three takes; warm timing averages iterations 2 and 3, while the first iteration is retained separately as a cold-load observation. The cache policy changed from `VAE_DECODER_CACHE` to `TEXT_ENCODER_VAE_DECODER_CACHE`.

| Pair | No text cache warm mean | Text cache warm mean | Paired change |
|---:|---:|---:|---:|
| 1 | 7.957 s | 7.472 s | −485 ms (−6.09%) |
| 2 | 7.869 s | 7.417 s | −451 ms (−5.73%) |
| 3 | 7.858 s | 7.519 s | −339 ms (−4.32%) |
| Mean | 7.894 s | 7.469 s | **−425 ms (−5.38%)** |

The paired t 95% interval is approximately −614 to −236 ms (three process pairs; use as a small-sample estimate, not a population-wide guarantee). All 18 WAVs were byte-identical across both policies (SHA-256 `88FE9DCEB8360F38AB90AE33F17CA674D90A58689538E4F4B68E862CF2863FA6`). Thus the measured cache gain has exact output parity for this fixture and build.

One-second system-wide `nvidia-smi` sampling showed peaks of 8,784–9,250 MiB without text caching and 9,928–10,379 MiB with it (mean increase about 1,188 MiB). Peak process working sets were 3.87–3.93 GB and 3.71–4.23 GB respectively; the small sample does not show a reliable RAM difference. The RTX 3060 has 12 GiB. Desktop GPU activity was present during these runs, and the maximum cache sample left less VRAM headroom; these results support the existing guarded/opt-in policy, not unconditional caching under arbitrary concurrent GPU load.

Raw artifacts are in [`the first pair`](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_12-46-33Z_sinfonai-bf16-1p7-cuda-no-text-cache-30s-repeat3-run-01) / [`cache`](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_12-47-20Z_sinfonai-bf16-1p7-cuda-text-cache-30s-repeat3-run-01), [`the counterbalanced second pair`](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_12-51-19Z_sinfonai-bf16-1p7-cuda-text-cache-pair02-30s-run-01) / [`no-cache`](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_12-51-44Z_sinfonai-bf16-1p7-cuda-no-text-cache-pair02-30s-run-01), and [`the third pair`](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_12-52-10Z_sinfonai-bf16-1p7-cuda-no-text-cache-pair03-30s-run-01) / [`cache`](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_12-52-37Z_sinfonai-bf16-1p7-cuda-text-cache-pair03-30s-run-01). All runs used the final portable runtime-dispatch build; no source changes were made for this experiment.

## Matched CUDA server comparison: SinfonAI vs acestep.cpp (2026-12-10)

The upstream C++ server was measured on the same host, CUDA0, four CPU threads, 30-second vocal fixture, 1.7B BF16 LM, Turbo BF16 DiT, eight Euler steps, guidance 1.0, shift 3.0, cover strength 0.8, DCW low/scaler 0.05, and seed 123456. All three C++ outputs decoded to 29.6 s and had identical SHA-256 `9175A5D45DC3F3F4D15864285D9C4C2823D506D58C6542738C28C8E8124DB493`. The server process persisted across three requests, but its model store logged `STRICT` and unloaded modules between stages; `--keep-loaded` was deliberately not used because all-model residency is too close to the 12 GiB card's practical headroom.

| Engine/policy | Timed warm generations | Mean | Range | Boundary |
|---|---:|---:|---:|---|
| SinfonAI, no text cache | 6 samples over 3 paired processes | 7.894 s | 7.850–7.983 s | engine generation/export wall |
| SinfonAI, text + VAE weight cache | 6 samples over 3 paired processes | 7.469 s | 7.410–7.558 s | engine generation/export wall |
| `acestep.cpp` server, strict store | 2 warm samples in 1 server process | 8.107 s | 8.032–8.182 s | HTTP `/lm` + `/synth`, job polling and result transfer included |

On this fixed case, the SinfonAI no-text-cache mean was 213 ms below the server's measured API wall; the text-cache mean was 638 ms below. These are directional observations, not a confirmed general ranking: the C++ sample has only one process, includes API and 250 ms polling overhead, and ran under desktop GPU activity. SinfonAI's samples exclude UI/API overhead. The C++ LM/DiT/VAE and text encoder tensor payloads match the SinfonAI files byte-for-byte; the text-encoder GGUF headers differ (file size and data offset differ by 32 bytes), but their 1,191,553,024-byte tensor payload SHA-256 matches `8288C12EBFBD6D00471051F68196841271DEF4B8A8873187131CE28B8B19F7F5`.

The C++ server repeatedly took about 2.00 s for the LM, 0.45 s to load the text encoder, 0.43 s to load the condition encoder, 1.13 s to load the DiT, 0.59 s for DiT inference, 0.65–0.67 s to load the VAE decoder, and 0.71 s to decode the VAE. Its one-second sampled system GPU peak was 6,703 MiB; this was not captured with a process-local VRAM API and should not be compared as a precise memory advantage. The engine WAV hashes differ between C++ and SinfonAI, even though each engine is internally deterministic here. Exact cache parity is established only within SinfonAI; no cross-engine perceptual-quality conclusion follows from hashes.

The controlled C++ artifacts are [`the matched server run`](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_13-06-03Z_reference-cpp-server-bf16-1p7-cuda-matched-30s-repeat3-run-01), including `run.json`, WAVs, `server-props.json`, and server logs. The earlier [`server smoke`](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_12-59-11Z_reference-cpp-server-bf16-1p7-cuda-smoke-3s-run-01) and [`initial 30 s run`](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_13-00-24Z_reference-cpp-server-bf16-1p7-cuda-30s-repeat3-run-01) are preserved but excluded from this comparison because the first used a short request that the planner expanded to 23.2 s, and the latter omitted SinfonAI's cover/DCW values. The repeatable runner is [`run_acestep_cpp_reference.py`](../.tools-py/benchmark-dev/run_acestep_cpp_reference.py); its `--keep-loaded` option is present but untested on this 12 GiB card.

## CPU conditional-encoder residency A/B (2026-12-10)

Three same-binary CPU process pairs compared strict conditional-encoder eviction (`VAE_DECODER_CACHE`) with the opt-in condition-cache policy (`VAE_DECODER_CONDITION_ENCODER_CACHE`). All used SinfonAI's model-backed smoke runner linked to the local ACE-Step checkout, the same flat 1.7B BF16 model set, Ryzen 7 9800X3D, CPU backend, eight threads, 10 s requested duration (10.4 s decoded), eight Euler steps, and the same fixed vocal fixture/seed. Each process generated three takes; warm means use iterations 2 and 3. Pair order was strict/cache, cache/strict, strict/cache.

| Pair | Strict warm mean | Condition-cache warm mean | Paired change | Strict/cache peak private bytes |
|---:|---:|---:|---:|---:|
| 1 | 21.854 s | 21.393 s | −461 ms (−2.11%) | 5.40 / 6.73 GiB |
| 2 | 21.659 s | 21.313 s | −346 ms (−1.60%) | 5.40 / 6.73 GiB |
| 3 | 21.753 s | 21.257 s | −496 ms (−2.28%) | 5.40 / 6.73 GiB |
| Mean | 21.755 s | 21.321 s | **−435 ms (−2.00%)** | ~+1.33 GiB committed |

Across three process pairs, the mean paired warm reduction was 434.6 ms (2.00%); approximate paired t 95% interval −630 to −239 ms (n=3). Treat this as a small same-machine estimate, not a population-wide promise. Strict eviction loaded CondEnc every generation (454–461 ms); the cache loaded once per process (~460 ms) and omitted reloads for generations 2 and 3. All 18 WAVs matched byte-for-byte, SHA-256 `955B340CC8938662E3AAD7743DA3C362DBF8C09C43938987B1CE8BBAF1ED7893`.

Process peak private bytes were stable at about 5.40 GiB strict vs 6.73 GiB cached, roughly +1.33 GiB committed. One-second working-set peak samples varied from 5.53–7.06 GiB strict and 6.24–6.91 GiB cached, so those overlapping working-set peaks are not a clean memory delta. This trial was CPU-only; the runner's `nvidia-smi` field is system GPU telemetry and is not interpreted as process GPU use. Keep the condition cache opt-in until available-memory behavior and failure recovery under RAM pressure are reviewed; no GPU cache is enabled on the RTX 3060.


Run fingerprints: ACE-Step source HEAD `8732a578c71a70adb1265d8c21699236d84dcbd2` and SinfonAI source HEAD `aac691af8c1801fa3978ed8eced9573516856b1e`; both trees had local uncommitted changes included in the tested build. SHA-256 of the flat model set:

| Model file | Bytes | SHA-256 |
|---|---:|---|
| `acestep-5Hz-lm-1.7B-BF16.gguf` | 3,713,827,104 | `6E1B625CA8DC0BFE912FA7E16A563EC6E8C44E4199B612E3157E1E320A7D3077` |
| `acestep-v15-turbo-BF16.gguf` | 4,791,642,080 | `C7B463B728CDCE2F3D4E5205FC5747D0344EBFEA37F19542F5236CD8A76CF462` |
| `Qwen3-Embedding-0.6B-BF16.gguf` | 1,196,890,624 | `2AF6F897688A97DB78171CF6DBFF2F892864978CD4641731A4421342FB3D5668` |
| `vae-BF16.gguf` | 337,420,928 | `0599862AC5D15CD308E1D2E368373AEA6C02E25EBD1737AD4A4562A0901B0EF8` |
Raw logs, WAVs, `samples.json`, and `wall.txt` are preserved in [`pair 1 strict`](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_13-19-56Z_sinfonai-condition-encoder-cpu-no-cache-pair01-run-01) / [`cache`](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_13-21-11Z_sinfonai-condition-encoder-cpu-cache-pair01-run-01), [`pair 2 cache`](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_13-24-10Z_sinfonai-condition-encoder-cpu-cache-pair02-run-01) / [`strict`](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_13-25-22Z_sinfonai-condition-encoder-cpu-no-cache-pair02-run-01), and [`pair 3 strict`](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_13-26-54Z_sinfonai-condition-encoder-cpu-no-cache-pair03-run-01) / [`cache`](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_13-28-08Z_sinfonai-condition-encoder-cpu-cache-pair03-run-01). The runner is [`run_sinfonai_smoke.ps1`](../.tests/benchmark-dev/run_sinfonai_smoke.ps1). The test build linked the local ACE-Step checkout via `ACESTEP_LOCAL_DIR` and passed all six CTest targets (`the external SinfonAI build log`).
## CPU thread-count A/B: 8 vs 16 (2026-12-10)

Three same-binary, counterbalanced process pairs tested 8 and 16 CPU threads on the Ryzen 7 9800X3D. Each process used the strict model-store policy (no experimental encoder caches), the flat 1.7B BF16 model set, the same fixed vocal fixture and seed, 10 s requested duration (10.4 s decoded), eight Euler steps, and three generations. Pair order was 8/16, 16/8, 8/16. Warm means use generations 2 and 3.

| Pair | 8-thread warm mean | 16-thread warm mean | Paired change (16 vs 8) | VAE warm mean (8 / 16) |
|---:|---:|---:|---:|---:|
| 1 | 22.074 s | 22.755 s | +682 ms (+3.09%) | 3.722 / 4.190 s |
| 2 | 22.028 s | 22.709 s | +681 ms (+3.09%) | 3.647 / 3.923 s |
| 3 | 21.949 s | 22.490 s | +541 ms (+2.46%) | 3.647 / 4.014 s |
| Mean | 22.017 s | 22.651 s | **+635 ms (+2.88%)** | 3.672 / 4.042 s |

Across the three paired warm means, 16 threads were 634.6 ms slower on average (sample SD 81 ms; approximate paired t 95% interval +433 to +836 ms, n=3). The 16-thread VAE decode was about 370 ms slower on average (+10.1%). All 18 generated WAVs were byte-identical across settings, SHA-256 `955B340CC8938662E3AAD7743DA3C362DBF8C09C43938987B1CE8BBAF1ED7893`. Peak private-memory samples varied and overlapped, so no stable memory difference is claimed.

Windows reports 8 available processors to .NET/WMI while WMI's hardware `ThreadCount` is 16. The run log confirms GGML loaded `ggml-cpu-icelake.dll`; the SinfonAI build cache has `GGML_CPU_ALL_VARIANTS=ON`. The current automatic 8-thread setting is therefore retained on this host; this result does not generalize to other CPUs. Raw stdout/stderr, one-second RAM/GPU samples, wall files, and WAVs are preserved in [pair 1 8 threads](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_13-50-04Z_sinfonai-cpu-threads-20261210-pair01-8), [pair 1 16 threads](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_13-51-12Z_sinfonai-cpu-threads-20261210-pair01-16), [pair 2 16 threads](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_13-52-50Z_sinfonai-cpu-threads-20261210-pair02-16), [pair 2 8 threads](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_13-54-00Z_sinfonai-cpu-threads-20261210-pair02-8), [pair 3 8 threads](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_13-55-08Z_sinfonai-cpu-threads-20261210-pair03-8), and [pair 3 16 threads](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_13-56-16Z_sinfonai-cpu-threads-20261210-pair03-16).

The earlier cache-safety review found no available-memory/budget query. This is superseded by the runtime guard below: GGML's backend-device memory API now drives a fail-closed check before the optional GPU encoder cache is retained. The guard does not change SinfonAI's DXGI hardware probe, which still reports total dedicated VRAM only, and the live free-memory result remains a snapshot rather than an OOM guarantee.

## CUDA memory-guard and cache smoke (2026-12-10)

The local ACE model store now calls GGML `ggml_backend_dev_memory` for optional GPU text/condition encoder retention. It requires `max(8 GiB, half of reported device memory)` free after releasing the candidate encoder, rejects zero/invalid readings, and rejects `free == total` (GGML Vulkan returns the whole heap as free when the driver does not expose memory-budget support). The current CPU cache path is unchanged. The pure budget boundary test built standalone in Release and passed CTest 1/1.

SinfonAI was rebuilt against the local ACE checkout using `build.bat`; all six CTest groups passed and the runtime DLL/Qt deployment completed. Build log: `2026-12-10 15:29 build` (external SinfonAI build log).

The cache smoke used CUDA0 / RTX 3060 12 GB, 8 CPU threads, the same flat 1.7B BF16 model set, the same 10 s vocal fixture/seed, eight Euler steps, and three takes. The cache policy was `TEXT_ENCODER_VAE_DECODER_CACHE`. At the first text-encoder release the live device reading was 9.83/12.00 GiB free; on the two warm releases it was 9.39/12.00 GiB. Each exceeded the 8.00 GiB floor and the cache was retained. No skip/unload warning appeared. All three cached WAVs matched the three earlier cache-free CUDA-baseline WAVs byte-for-byte, SHA-256 `F934F0A7D0BDBA0BCBE84094588398AE9809100D77D91EB610DB6497D94B3E49`.

| Policy/process | Warm mean (2 samples) | Process wall | Peak sampled GPU use | Peak process RSS |
|---|---:|---:|---:|---:|
| No text cache, one process | 5.190 s | 17.859 s | 8,055 MiB | 3.48 GiB |
| Text cache, one process | 4.743 s | 16.738 s | 9,199 MiB | 3.79 GiB |

The apparent warm reduction is 447 ms (8.61%), while sampled system GPU use rose 1,144 MiB. This is one process per policy, not counterbalanced; it is a functional check and descriptive observation only. Do not treat it as a causal performance estimate. The earlier three-pair 30 s A/B remains the valid same-host cache-performance estimate. Cache stays opt-in, especially on 12 GB GPUs.

The clean cache-free CUDA baseline measured cold generation at 6.371 s, warm generations at 5.195 and 5.185 s, warm DiT around 274 ms, and VAE decode around 321 ms. Files are in [`baseline`](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_14-06-30Z_sinfonai-vae-cuda-baseline-20261210-run01), [`guard run`](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_14-30-26Z_sinfonai-vram-guard-cache-cuda-logged-20261210-run01), and [earlier guard smoke](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-10_14-26-34Z_sinfonai-vram-guard-cache-cuda-20261210-run01).

The earlier official Python CUDA profile on the same 30 s golden fixture recorded a 9.547 s median across three warm samples (official revision `ca1e85fe9430179831e6bc6be790c332190a3866`, PyTorch 2.7.1+cu128, 1.7B BF16 LM and Turbo BF16 DiT, peak sampled GPU use 10,856 MiB). For context, the newer SinfonAI 30 s BF16 comparison measured 7.894 s without text cache and 7.469 s with it. These are historical/directional comparisons from separate sessions and different software stacks; the 30 s SinfonAI paired samples are more recent, but are not temporally paired with Python. The apparent gap is 17.3% and 21.8% respectively. Refresh with counterbalanced process order before making a comparative claim. The generated PCM is not cross-engine identical, and no cross-engine listening/perceptual quality evaluation has cleared the difference.

Nsight Compute 2026.2.1 was attempted on a bounded CUDA VAE kernel selection. The generation completed, but profiling returned `ERR_NVGPUCTRPERM` because the Windows user cannot access NVIDIA performance counters; no permissions or machine-wide settings were changed. No kernel-level profile was collected. Preserve the raw [`Nsight attempt`](../.archive/2026-12-17_01-19-43_benchmarks/runs/sinfonai-vae-ncu-im2col-20261210-run01) and either obtain authorized counter access later or use an alternative profiler.

## Current project vs official Python BF16 baseline (2026-12-16)

This earlier section compares the pinned official Python checkout with this
project's CUDA Release build, using the same fixed text-to-music request and
BF16 model components. It does not compare against `acestep.cpp`; the
three-engine comparison is recorded in the final section.

| Backend | Fresh-process wall times | Median | Output duration |
|---|---|---:|---:|
| Official Python | 69.213, 59.331, 60.662, 63.466, 63.544 s | 63.466 s | 30.0 s |
| This project | 33.048, 32.055, 31.907, 32.279, 32.379 s | 32.279 s | 29.6 s |

The Python/C++ median ratio is 1.966×; C++ wall time is 49.1% lower for this
specific invocation. Each run starts a new process and includes model
initialization, inference, and output writing. There is no explicit warm-up;
the model assets were local and the Python process was run offline. Python
writes FLAC; the C++ test writes PCM16 WAV. Python produces 30.0 seconds while
the C++ model emits 29.6 seconds for this seed, so this is not a
duration-normalized kernel comparison.

**Request:** SHA-256
`e1c417583477b5ae9d351b0285c2956d5ba98fe91a861263bc33fd50446f37e0`;
30-second vocal generation, seed 123456, 8 Euler steps, guidance 1.0,
effective shift 1.0, 120 BPM, C major, 4/4, English, no reference audio.
The fixture contains another shift value, but the upstream profiling loader
does not pass it into `GenerationParams`; Python therefore uses the default
1.0, which was also set for C++.

**Host:** Windows 11 Pro build 26200; Ryzen 7 9800X3D, 8 physical/logical
processors; 31.1 GiB RAM; RTX 3060 12 GiB; driver 591.86. Python 3.12.10,
PyTorch 2.7.1+cu128 (CUDA 12.8); C++ CUDA Toolkit 13.3. Both use 8 CPU
threads. Python reference revision:
`ca1e85fe9430179831e6bc6be790c332190a3866`. Project base revision:
`f9d5f9429a6c33dcbe1070220d2755b8b67f8825`, with local modifications at test
time. Tested executable SHA-256:
`560D2E62339E066036D88C3EEFBCB614A9FACBA611AFEE20FA997C25858785BE`.

| Sampled metric | Official Python | This project |
|---|---:|---:|
| Process working set, median (range) | 13.26 GiB (12.89–13.61) | 3.65 GiB (3.46–3.66) |
| Python private process memory, median (range) | 21.14 GiB (20.87–21.89) | Not captured |
| System-wide GPU memory peak (range) | 10,088–10,221 MiB | 6,457–7,927 MiB |
| System-wide CPU peak (range) | 86–94% | 39–76% |

System GPU and CPU readings include background processes and are not
process-attributed. The CPU peaks were high and varied; these measurements are
not evidence of an unloaded host or per-process CPU use. The Python process
working-set measurement includes its process tree; the C++ report measures its
single process.

The first Python attempt at 16:14:51 UTC auto-downloaded the main model into
the local checkpoint set because that set lacked its expected entry. That
730.725-second run is excluded. Its downloaded DiT weights matched the
pre-existing local weights by SHA-256
`3F6E0797FAD420A39BD33979EB6E840E30989E34A3794E843D23B60EC6E422D7`.
The five measured Python trials were run offline after the local model
preflight was added. Their output hashes matched their run manifests; all
were 48 kHz stereo, 30.0 seconds, non-silent, and unclipped. Repeated Python
generations with the same seed did not produce identical PCM.

### Randomized A/B audio pilot and initial feedback

Three paired BF16 outputs were produced for seeds 123456, 123457, and 123458.
Each pair was trimmed to its common duration (29.6, 29.2, and 30.0 seconds)
and scalar-RMS matched without EQ, denoising, or time stretching. All six
review files are PCM16 stereo at 48 kHz with no clipped samples. This is a
small listening pilot, not a statistically meaningful quality evaluation.
The A/B assignment was randomized, but the mapping was disclosed before the
listener gave feedback; the feedback is therefore unblinded. The listener
preferred Python in all three pairs: Pair01-A, Pair02-B, and Pair03-B. They
described the C++ ending in Pair01 and Pair03 as having several empty/cut
seconds; the Python ending in Pair03 also sounded unusual.

An objective tail check on the original files counted consecutive 100 ms
windows with RMS below -50 dBFS. Python/C++ trailing low-energy durations were
1.7/3.8 seconds for seed 123456, 1.2/0.4 seconds for seed 123457, and 1.0/4.2
seconds for seed 123458. This supports a per-seed tail-length difference, not
a general quality conclusion; the threshold is not a perceptual metric. The
mapping key is stored separately from the review archive. No validated
CLAP/FAD score, documented reference-corpus evaluation, or multi-listener
panel has been completed.

## Three-engine BF16 CPU/CUDA comparison and code replay (2026-12-16)

This follow-up compares the pinned official Python implementation, this
project's native engine, and `acestep.cpp` using the same 30-second vocal
request on CPU and CUDA. Each full-pipeline run used seed 123456, eight Euler
steps, batch size one, guidance 1.0, shift 1.0, and eight CPU threads. The
request fixture SHA-256 is
`e1c417583477b5ae9d351b0285c2956d5ba98fe91a861263bc33fd50446f37e0`.
Backend logs confirm CPU for CPU trials and CUDA0 for GPU trials.

All three used the 1.7B LM, Turbo DiT, Qwen3-Embedding 0.6B, and VAE at BF16
precision. Python loaded its original Safetensors; both native engines loaded
the same BF16 GGUF files. This controls the nominal model precision and
request, but not framework, backend kernels, tensor layout, or file format.
This is not a bit-identical model execution or a quality-equivalence test.

### Fresh-process wall time

| Engine | CPU runs (s) | CPU median | CUDA runs (s) | CUDA median |
|---|---:|---:|---:|---:|
| Official Python | 129.411, 124.885, 128.963 | 128.963 | 62.060, 55.523, 63.462 | 62.060 |
| This project | 70.950, 69.679, 51.543 | 69.679 | 10.923, 31.186, 10.555 | 10.923 |
| `acestep.cpp` | 53.394, 51.857, 51.077 | 51.857 | 9.058, 9.425, 9.106 | 9.106 |

These are complete fresh-process wall times, including model initialization,
inference, and output writing. The `acestep.cpp` figures also include its
server startup. The wrappers and timer boundaries are not perfectly identical,
so interpret these as end-to-end observations, not isolated kernel timings.
Local Windows file-cache state was not flushed or controlled; the large
between-run spread, particularly on CUDA, makes cold-load effects visible.

For this request, the project's median wall time was about 46% lower than
Python on CPU and 82% lower on CUDA. These are single-host, single-request
results, not general performance guarantees. On CPU, the native-engine medians
are not a reliable ranking: one additional pre-warmed pair measured 55.907 s
for this project and 57.637 s for the `acestep.cpp` request, plus 0.541 s
server startup. Together with the other warm pair (51.543 s versus 51.077 s
total wall time), the two C++ engines are in the same range. On CUDA,
this project's median was about 20% higher than `acestep.cpp`'s, but the
project's 31.186-second outlier had unusually long model-loading stages; the
other two project runs were 10.555-10.923 seconds. Do not infer that either
native engine is universally faster from these short runs.

The generated outputs were not the same length or token sequence in every
engine, despite the identical request and seed:

| Engine | CPU output | CUDA output |
|---|---:|---:|
| Official Python | 30.0 s / 150 audio codes | 30.0 s / 150 audio codes |
| This project | 29.6 s / 148 audio codes | 29.6 s / 148 audio codes |
| `acestep.cpp` | about 29.8 s / 149 audio codes | 29.6 s / 148 audio codes |

Repeated Python generations with the same seed produced different code
sequences. Therefore, full-pipeline audio differences conflate language-model
sampling with synthesis differences and cannot establish a decoder-quality
ranking.

### Same-code synthesis replay

To isolate synthesis from language-model sampling, the Python-generated CPU
and CUDA code vectors were replayed through both native synthesizers without
calling their language models. Each vector contained 150 codes. The CPU
vector's SHA-256 is
`6fa42337bcfd01a78a7af9451a0641c16c5e8f8de09845a7d05d50564c945cae`;
the CUDA vector's SHA-256 is
`f1b75d1668caec8afcc39086087d41d48e8eb1b1242d92078daeefb5fd197e89`.
All replay files were 48 kHz, stereo, PCM16, and 30.0 seconds. The WAV hashes
differ between engines, proving the outputs are not bit-identical; that fact
alone is not a quality measurement.

As a narrow tail diagnostic, consecutive 100 ms windows below -60 dBFS at
the end of the CPU replay measured approximately 4.4 s for Python, 4.3 s for
this project, and 4.2 s for `acestep.cpp`. For the CUDA replay, the respective
durations were 0.0 s, 0.9 s, and 0.0 s. These values depend on the chosen
threshold and are not a perceptual metric. For the CPU code vector, the
similar low-energy tails across all three renderers indicate that its quiet
ending is largely present in the shared code sequence, rather than being
caused solely by one renderer truncating the audio. The CUDA result shows that
renderer-specific differences can still occur.

An anonymized A/B/C listening set was prepared for each backend. The six files
are [CPU and CUDA replay samples](../.archive/2026-12-17_01-19-43_benchmarks/blind-listening/2026-12-16_18-46-30_code-replay-listen/);
they are 48 kHz stereo PCM16, normalized to -20 dBFS RMS without clipping.
The identity key is stored separately from this listening set. Do not treat
these normalized files as evidence of equal loudness in a production mix.
After the A/B/C mapping was disclosed, the listener reported hearing abrupt
endings or trailing quiet sections across all three engines. This is an
unblinded, non-per-sample impression; it does not establish that the behavior
occurs in every output or that the engines share the same cause. No blinded
listener results have been collected for this set.

### Reproducibility and model provenance

| Component | Revision or model file | SHA-256 |
|---|---|---|
| Official Python implementation | `ca1e85fe9430179831e6bc6be790c332190a3866` | — |
| This project source | `f9d5f9429a6c33dcbe1070220d2755b8b67f8825` (local modifications present) | — |
| `acestep.cpp` source | `973517be024ff8b6bbd50e0adc9e308ab2ed71b3` (reference binary not rebuilt for this comparison) | — |
| Python 1.7B LM Safetensors | `acestep-5Hz-lm-1.7B/model.safetensors` | `F161689DA73E5ECEFA28FF780D51C2D92A00F056D021D7933C779ED5C6CD7DB8` |
| Python Turbo DiT Safetensors | `acestep-v15-turbo/model.safetensors` | `3F6E0797FAD420A39BD33979EB6E840E30989E34A3794E843D23B60EC6E422D7` |
| Python Qwen3-Embedding Safetensors | `Qwen3-Embedding-0.6B/model.safetensors` | `0437E45C94563B09E13CB7A64478FC406947A93CB34A7E05870FC8DCD48E23FD` |
| Python VAE Safetensors | `vae/diffusion_pytorch_model.safetensors` | `DA17EDB604C40DEAF09E9B24974E590D1CA83A374070E5D0884CFA4BED9A99B0` |
| Shared BF16 GGUF LM | `acestep-5Hz-lm-1.7B-BF16.gguf` | `6e1b625ca8dc0bfe912fa7e16a563ec6e8c44e4199b612e3157e1e320a7d3077` |
| Shared BF16 GGUF Turbo DiT | `acestep-v15-turbo-BF16.gguf` | `c7b463b728cdce2f3d4e5205fc5747d0344ebfea37f19542f5236cd8a76cf462` |
| Shared BF16 GGUF Qwen3-Embedding | `Qwen3-Embedding-0.6B-BF16.gguf` | `6f57900773fbd447b2943bc8126e2dc68ed009151ba89a47c14d1be05d4c73df` |
| Shared BF16 GGUF VAE | `vae-BF16.gguf` | `0599862ac5d15cd308e1d2e368373aea6c02e25ebd1737ad4a4562a0901b0ef8` |

Host and runtime were Windows 11 Pro build 26200, Ryzen 7 9800X3D (8
physical/logical processors), 32 GB RAM, RTX 3060 12 GB with driver 591.86.
The official Python inference process was Python 3.12.10 with PyTorch
2.7.1+cu128 / CUDA runtime 12.8; the native reference-runner used Python
3.13.14. Native builds used CUDA Toolkit 13.3. Per-run output hashes, backend
logs, resource samples, and full request metadata are retained in timestamped
folders: [Python CPU](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-16_18-16-26_python_comparison-cpu-30s-seed123456/),
[project CPU](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-16_18-19-16_project-cpu-30s-seed123456/),
[`acestep.cpp` CPU](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-16_18-20-44_UTC_cpp-reference-cpu/),
[Python CUDA](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-16_18-37-09_python_comparison-cuda-30s-seed123456/),
[project CUDA](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-16_18-36-04_project-cuda-30s-seed123456/),
and [`acestep.cpp` CUDA](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-16_18-36-22_UTC_cpp-reference-cuda/).
Each folder contains the corresponding trial's detailed metadata; the sibling
timestamped folders contain the repeat trials.

The first CPU reference replay folder,
`2026-12-16_18-33-39_UTC_cpp-reference-cpu`, is retained as a failed
validator attempt: audio generation completed, but a too-narrow backend-log
check rejected the result. The validator was corrected and the replay passed
in `2026-12-16_18-34-38_UTC_cpp-reference-cpu`; the failed attempt is not
counted as a benchmark result.

**Conclusion and limits:** This comparison establishes a clear end-to-end
speed advantage over Python for this one fixed BF16 request, especially on
CUDA. It does not establish that the project's audio is perceptually better
than Python or `acestep.cpp`, nor does it demonstrate a CUDA speed advantage
over `acestep.cpp`. The same-code replays isolate synthesis but still need
blinded listening. A full quantization matrix, a broader multilingual and
lyrics test corpus, more hosts, and a multi-listener quality evaluation
remain open. These internal measurements have not been added to the public
README as release-performance claims.

## Project-generated code capture and replay (2026-12-16)

To check whether the quiet tail also occurs in this project's own full
generation, the golden 30-second request was run once on CPU and once on CUDA
(8 Euler steps, seed 123456). Both captured 148 generated audio-code IDs and
produced 29.6-second WAVs. The capture used the available 1.7B Q8_0 LM,
Turbo Q8_0 DiT, Q8_0 text encoder, and BF16 VAE; it is therefore not a
same-precision comparison with the earlier Python BF16 runs.

| Backend | Full generation folder | Elapsed | Persistent tail below -50 dBFS | Code CSV SHA-256 |
|---|---|---:|---:|---|
| CPU | `2026-12-16_20-30-07_project-generated-codes-cpu-30s-seed123456` | 57.585 s | 4.0 s (from 25.6 s) | `A7FD6F055E2C5E98E93753B10CF55CBA4B9D738DBC9E1A2EA11F9841C648E3C7` |
| CUDA | `2026-12-16_20-31-22_project-generated-codes-cuda-30s-seed123456` | 8.239 s | 5.6 s (from 24.0 s) | `33D2B5E19597E941C72B30F89D9EF924B317C260896829254B5B4380A6670DF5` |

Both generated sequences contain a long repeated run of code ID `35847`
(18 consecutive IDs on CPU; 25 on CUDA). The CPU and CUDA sequences share
only 17 of 148 positions despite the same prompt, model files, and seed, so
their tail durations should not be treated as a backend-controlled A/B of an
identical code sequence.

Each captured code CSV was then replayed through the same backend with LM
generation disabled. Both replay E2E checks passed, and each replay WAV was
bit-identical to its corresponding full-generation WAV (CPU SHA-256
`7809EA01BCEEA138E4AEDC9CAC12D9229D3076F4A85D4A330BCF35FC19CE881D`;
CUDA SHA-256
`45ED860E7C18F1CE0567C82205338558A5828CD80DE016CABE5F6ECC7BA9D7DE`).
For this request, the quiet endings are therefore already present in the
generated code sequence; the project's synthesis replay does not add or
remove them. The 148 IDs also represent 29.6 seconds at 5 codes per second,
0.4 seconds short of the requested 30 seconds, consistent with the separate
early-EOS duration-control behavior noted above.

This is one prompt and seed, not a musical-quality evaluation or a
cross-engine precision-matched result. The observations are retained here
only as internal diagnostics and are not public README performance claims.

## Archived historical record: HOT-Step-CPP (2026-12-16; inactive)

This section is retained solely as an audit trail. The owner has removed this
project from active research and benchmarking; do not use these results in
current comparisons or public claims.

HOT-Step-CPP was measured against the already-recorded three-engine BF16
baseline using the same golden prompt/lyrics, 1.7B LM, Turbo DiT, Qwen3
text encoder, BF16 VAE, seed 123456, 30-second request, eight Euler steps,
guidance 1.0, shift 1.0, batch size one, and eight CPU threads. The four GGUF
files have the same SHA-256 values listed in the earlier reproducibility
table. Backend logs confirm CPU for CPU runs and CUDA0 for GPU runs.

| Backend | HOT-Step fresh-process wall runs | Median (range) | DiT median | VAE median | Output |
|---|---:|---:|---:|---:|---|
| CPU | 74.209 / 72.072 / 72.107 s | **72.107 s** (72.072–74.209) | 21.839 s | 18.046 s | 149 codes; 29.84 s |
| CUDA0 | 13.129 / 13.124 / 13.131 s | **13.129 s** (13.124–13.131) | 697 ms | 1.002 s | 148 codes; 29.60 s |

Within each backend, all three HOT-Step runs produced byte-identical WAVs:
CPU SHA-256
`F86FFE09BC9E74449D7D888BF62F8D1E76ADEF734E53FB6F51D71FAFA7808A32`;
CUDA SHA-256
`493111C8A35D279D3B42E3D904761204ACA1C87A2C6FC4DA58ABA48B0309FF99`.
This verifies repeatability for this fixed request, not audio quality.

| Engine | CPU median from three runs | CUDA median from three runs |
|---|---:|---:|
| HOT-Step-CPP, this run | 72.107 s | 13.129 s |
| `acestep.cpp`, earlier BF16 comparison | 51.857 s | 9.106 s |
| This project, earlier BF16 comparison | 69.679 s | 10.923 s |

Against the previously measured `acestep.cpp` baseline, HOT-Step's observed
fresh-process wall time is 1.39x on CPU and 1.44x on CUDA. It is also about
3.5% slower than this project's CPU median and 20.2% slower on CUDA. These are
observations, not a controlled claim that one implementation is universally
faster: the prior binaries and run wrappers differ, HOT-Step launches separate
fresh LM and synthesis processes, and its GGML submodule is
`v0.17.0-7-gc044c6f0` rather than the other C++ reference's recorded
`ef4555b7aede4467a5de803b103615e0a5f30dd8`. The two native outputs also use
different code counts on CPU vs CUDA; no listening evaluation was performed.

### Compatibility and measurement caveats

- The first HOT preflight using the current project Q8 text encoder failed
  because the model registry skipped it as an unknown architecture. A BF16
  text encoder from the current model directory was also skipped. The older
  BF16 GGUF set whose hashes are recorded above was recognized and is the only
  model set used for the successful runs. No Q8 HOT-Step comparison is
  available.
- The unmodified standalone runner also exited with access violation
  `0xC0000005`: its plugin scan did not load the shipped default `euler` and
  `apg` plugins; the sampler dereferenced the missing solver lookup. The
  default APG guidance was absent from the same scan, so both plugins were
  required. For this isolated benchmark only, the exact `euler.lua` and
  `apg.lua` shipped with the build were copied into the plugin directory
  resolved by the runner. No HOT source or executable was modified. Logs
  confirm the Euler ODE solver and native APG guidance were selected. The
  results include this plugin dispatch and do not demonstrate that the
  unmodified CLI works out of the box.
- The HOT binary reports commit `cde340d` (2026-09-03); its source revision
  is `cde340d6755152c9029496456523c86f2d31e237`. It was built as CUDA Release
  with MSVC 19.44, CUDA Toolkit 13.3, and CUDA architecture 86.
- This is one Windows 11 Pro build 26200 host: Ryzen 7 9800X3D, 8 physical /
  8 benchmark-selected CPU threads, 32 GB RAM, and GeForce RTX 3060 12 GB
  (driver 591.86). Do not generalize to other CPU/GPU families.
- Raw per-run LM and synthesis logs, WAVs, generated audio-code sequences,
  normalized request, model hard links, and the machine-readable manifest
  are retained in
  [`the timestamped HOT-Step run folder`](../.archive/2026-12-17_01-19-43_benchmarks/runs/2026-12-16_23-50-33_cpp-engines-hot-step-bf16-comparison/).
  The manifest is `hot-step-run-summary.json`. The separate failed Q8 and
  plugin preflights are retained as diagnostics, not included in the timing
  table above.

**Conclusion:** with BF16 weights and the shipped Euler/APG plugins staged,
HOT-Step-CPP completed repeatable CPU and CUDA generations, but this sample
does not show a speed advantage over the existing `acestep.cpp` baseline.
The plugin discovery failure and current text-encoder format rejection are
compatibility findings that need resolution before treating HOT-Step as a
drop-in benchmark candidate. These internal results remain outside the
public README.
