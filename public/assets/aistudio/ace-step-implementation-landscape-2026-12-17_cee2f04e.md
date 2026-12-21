# ACE-Step 1.5: current native-engine and GGML baseline

**Checked:** 2026-12-17
**Scope:** this ACE-Step C++ library versus current upstream `acestep.cpp`.
The official Python implementation is a behavior/feature reference, not an
active performance competitor. No other engines are in the active comparison.

## Verified dependency and reference revisions

- The project fetches official GGML through CMake FetchContent; it is not a
  submodule. The prior pin was `v1.2.0`
  (`4b326040f9303c302abf1ab9703261be2286b167`), and the root CMake source has
  now been updated to `v1.3.0`. CPU/CUDA builds and test validation for that
  change are still pending. The MSVC CPU-variant feature-scoring workaround
  remains conditional and requires validation against the new source.
- The latest official GGML release checked for this work is `v1.3.0`,
  published 2026-12-16 at `1b7fc2e968acd728a254926a97e673ce375e0942`.
  This is a material release, not just a version-number update.
- The refreshed `acestep.cpp` checkout is `dea01b490beb0a58dfd6d4b8d37bfb8392236176`;
  it uses its own GGML submodule revision
  `9b044a1dabb929ba14444fab3fdff5ddebe067ee`. Do not conflate that fork with
  this project's official-GGML dependency.

## GGML 1.3.0 features to audit against this workload

The official release notes identify several directly testable areas:

- CUDA/BF16 kernel fusions and mat-vec/mat-mul changes: test on the existing
  BF16 model path before attributing any speed or memory difference.
- Per-context compute type and BF16 matmul results: potentially relevant to
  intermediate memory/bandwidth, but changes numerics and requires explicit
  quality and parity gates before enabling.
- Child graph allocators/schedulers and in-place scheduler growth: inspect the
  current model/scheduler lifetimes and graph shapes; adopt only if they can
  safely reuse buffers and measurably improve real generation.
- CPU kernels and dispatch changes: validate the project's MSVC release build
  and actual Ryzen 7 9800X3D runtime dispatch, including the existing
  `AVX512VBMI` feature-score workaround.
- Correctness changes to GGUF dimensions, circular padding, argmax, and
  backend scheduling: run conversion/load, model, component, and E2E tests.
- PTQ1_0 is a new ternary weight format; it is not currently part of this
  project's converter or model-quantization contract. Do not claim support
  without converter, model-load, and quality validation.

The release also adds features for other models, devices, and backends. Their
presence in GGML is not evidence that this ACE-Step implementation uses them
or should expose them. Keep the audit tied to operations and hardware used by
this project.

## What the current engine actually exercises

- The model graphs use GGML backend schedulers and `ggml_flash_attn_ext`;
  CUDA FlashAttention is enabled in the existing CUDA build.
- DiT builds a stable graph and calls `ggml_backend_sched_graph_compute`
  repeatedly for inference steps. The existing CUDA build has
  `GGML_CUDA_GRAPHS=OFF`, making graph capture an appropriate isolated A/B
  candidate.
- Existing Release CMake caches use native CPU compilation and CPU repacking,
  but do not build all CPU backend variants. CPU runtime-dispatch packaging is
  a separate portability choice, not a feature gained merely by upgrading
  GGML.
- The new per-context BF16 matmul-result API is opt-in and changes numerical
  behavior; do not enable it without model-backed quality testing.
- The new PTQ1_0 quantization is not part of the current converter's output
  contract and the release notes do not establish an accelerated CUDA path
  for it. Treat it as unsupported for this component until the complete
  converter/load/backend/quality path is proven.
- Child scheduler/allocator instances could matter if model compute buffers
  persist concurrently and dominate VRAM. First profile actual lifetime and
  peak memory; the current graphs and schedulers are per model, so replacing
  them without evidence risks regressions.

## Comparison status

The refreshed `acestep.cpp` CUDA build and matched benchmark are being
completed against the existing project binaries first. Keep that result
separate from the subsequent GGML 1.3.0 upgrade and its before/after
measurements. The prior 2026-12-16 timing table is historical and applies
only to the old reference revision; it is not evidence about the refreshed
upstream.

## Release gate for the GGML update

Pin a tested immutable official release/tag; preserve the current user
worktree; resolve and document compatibility workarounds; build CPU and CUDA
Release; run unit/CTest, package-consumer, model/converter, and E2E checks;
then compare multiple repeated, identical requests with recorded model and
binary hashes, backend configuration, resource use, and output validation.
Report performance and audio-quality evidence separately. Do not change
numerically different compute modes or quantization defaults without the
quality gate.

For future status updates, re-check the official latest stable release and
state its tag/commit and check date. Distinguish "pinned and validated" from
"latest upstream" and list only GGML features that this engine actually
enables or has measured; do not make an unqualified claim that every GGML
feature is in use.

## Sources

- Official GGML v1.3.0 release:
  <https://github.com/ggml-org/ggml/releases/tag/v1.3.0>
- Official GGML v1.2.0 release:
  <https://github.com/ggml-org/ggml/releases/tag/v1.2.0>
- `acestep.cpp` upstream:
  <https://github.com/ServeurpersoCom/acestep.cpp>
- Official ACE-Step 1.5 behavior reference:
  <https://github.com/ACE-Music/ACE-Step-1.5>
