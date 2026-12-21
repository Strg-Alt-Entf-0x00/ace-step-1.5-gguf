# ACE-Step GGUF: Engineering and Research Handoff

**Prepared:** 2026-12-16; updated 2026-12-17  
**Audience:** the next coding/research AI taking ownership of this project  
**Purpose:** independently audit, research, correct, optimize and validate the
standalone ACE-Step C++ library. This is a private working document; do not
copy its internal paths, run names, model hashes or reference-checkout details
to the public README.

## Mission

Make this the strongest practical, maintainable C++/GGUF implementation of
ACE-Step 1.5 that can be demonstrated by reproducible evidence. The active
performance comparison is this library against current upstream
`acestep.cpp`; retain the official Python implementation only as a behavior
and feature reference where useful. Focus research on the exact `acestep.cpp`
source and GGML, not unrelated engines or application forks. Cherry-pick
ideas, not code: every candidate must fit the library boundary, have verified
provenance/licensing, preserve fallbacks, and pass functional, performance
and quality gates.

The aspiration is to outperform current upstream `acestep.cpp` on
**specified, measured workloads**, while preserving behavior supported by the
official Python implementation. Do not promise universal superiority,
“state of the art,” or zero bugs. Such claims require defined workloads,
independently repeatable measurements, multiple hosts and a quality
evaluation. Report where the project wins, ties, loses, or remains unmeasured.

## Product boundary and non-negotiable constraints

- The deliverable is a reusable, headless C++23 inference/conversion library
  with CPU and optional accelerated backends, model loading, generation,
  understanding and a stable CMake package.
- Keep HTTP servers, GUI/WebUI, application job orchestration, training
  studios, audio-device APIs and codecs out of the core unless the owner
  explicitly changes scope. A downstream application may provide them.
- Public model paths and reference checkouts are private research material.
  Never publish internal hidden-directory names, file names, paths, local run
  identifiers, private notes or reference-checkout details. Publish only
  factual aggregate results and the public test conditions needed to interpret
  them.
- Preserve the current worktree. Inspect `git status` and relevant diffs first.
  Do not reset, clean ignored data, delete/recreate builds or overwrite a run.
  Every experiment uses a new timestamped output directory. Do not commit
  unless requested.
- Do not copy upstream source wholesale. Review the exact revision, license,
  patch history, API implications, tensor/model assumptions and upstream
  divergence first. Record accepted/rejected ideas and reasons in a private
  parity ledger.
- Faster output is not proof of equal or better music. A valid WAV, non-silent
  audio, deterministic hashes, spectral distances and model-load success do
  not establish perceived quality. Never change release defaults to a
  numerically different path or quantization without the quality gate below.
- Surface failures explicitly. Never hide unsupported model/tensor cases,
  replace failed runs with success-shaped defaults or silently fall back to a
  different sampler/quantization.

## Current project baseline (verify before relying on it)

At the start of this refresh the checkout pinned GGML `v1.2.0` (release commit
`4b326040f9303c302abf1ab9703261be2286b167`) and yyjson `0.13.0`. The project
now pins official GGML `v1.3.0`
(`1b7fc2e968acd728a254926a97e673ce375e0942`); CPU and CUDA Release builds
passed 9/9 CTest tests, installed-package consumers, and consumers built from
the generated ZIP archives. Three BF16 E2E runs per backend and three matching
`acestep.cpp` runs per backend are recorded in the active benchmark report.
The timing boundaries differ; consult the report caveats and do not claim a
general performance ranking. The CMake project is version 1.0.0.

Release validation limits and pending work:

- The current GGML v1.3.0 evidence covers this Windows 11 / Ryzen 7 9800X3D /
  RTX 3060 host, CPU/CUDA Release builds, package consumers, and the recorded
  BF16 request. It is not a full model/quantization/hardware support matrix or
  a perceptual audio-quality study.
- Final CPU and CUDA ZIPs were regenerated after the public README edit; each
  extracted ZIP consumer passed, README bytes matched, and SHA-256 sidecars
  were verified. The exact package paths and hashes are in
  `benchmark-history.md`.
- The CUDA multilingual/duration matrix (22/22 cases), Portuguese UTF-8
  regression, and component K-quant compatibility smokes (18/18) were
  completed on the earlier release baseline. They have not yet been rerun
  against the current GGML v1.3.0 build; do not present them as v1.3.0
  validation.
- The CUDA graphs A/B is complete; keep graphs OFF for now. No release-default
  change resulted from the experiment.
- Historical benchmark groups are preserved in timestamped archives. Local
  links in the public README and active benchmark report were checked; the
  retained profile/probe links now resolve to the correct archive, and
  original legacy build logs that are no longer present are identified as
  unavailable. Avoid further archive moves without verifying their targets.
- The worktree has substantial local modifications and deletions. Review
  them as user-owned changes; do not “clean them up” as part of this mission.

The private benchmark history records that a component-level K-quant run
converts tensors eligible for each format while retaining others (including
small/rank-ineligible tensors) in their original formats. Never describe such
files as uniformly Q4_K/Q5_K/Q6_K without inspecting tensor types.

## Historical baseline: previous three-engine comparison (superseded)

This is retained only as historical context in the benchmark history, section
“Three-engine BF16 CPU/CUDA comparison and code replay (2026-12-16)”. It compares fresh-process
30-second vocal generation on one Windows 11 / Ryzen 7 9800X3D / RTX 3060
12-GB host, with an identical fixed request and nominal BF16 model precision.
Python loads Safetensors; both native engines load the corresponding BF16
GGUF. Frameworks, kernels, tensor layouts, wrappers and some timer boundaries
are not identical. The reference `acestep.cpp` binary was not rebuilt for this
comparison; its recorded source revision is evidence of source provenance,
not the exact binary build recipe.

| Engine | CPU trials, seconds | CPU median | CUDA trials, seconds | CUDA median |
|---|---:|---:|---:|---:|
| Official Python | 129.411, 124.885, 128.963 | 128.963 | 62.060, 55.523, 63.462 | 62.060 |
| This project | 70.950, 69.679, 51.543 | 69.679 | 10.923, 31.186, 10.555 | 10.923 |
| `acestep.cpp` | 53.394, 51.857, 51.077 | 51.857 | 9.058, 9.425, 9.106 | 9.106 |

Interpretation, not a marketing claim:

- On this one run set, our CPU median was slower than `acestep.cpp`, but
  warmed comparisons (55.907 s vs 57.637 s including 0.541 s reference-server
  startup, and another pair around 51.5 s) place both C++ engines in the same
  observed range. The CPU sample does not support a reliable winner.
- On CUDA, the observed medians put this project about 20% slower than
  `acestep.cpp`; one project trial was a 31.186-second loading outlier, while
  its other two were 10.555–10.923 seconds. Treat the median and spread as
  preliminary, not a stable ranking.
- Versus Python on these observations, this project was about 46% lower in CPU
  median wall time and 82% lower in CUDA median wall time. These are
  single-host end-to-end comparisons with model loading and serialization,
  not kernel-only results or portable guarantees.
- Output code counts/durations differed (Python 150 codes/30.0 s; project
  148/29.6 s; `acestep.cpp` about 149/29.8 s CPU and 148/29.6 s CUDA).
  Full-pipeline audio therefore mixes LM sampling and synthesis differences.
- Same-code replay was performed to isolate synthesis; WAV hashes differed,
  which proves only non-bit-identity. Tail-level quiet duration varied by
  request/backend; it is not a perceptual metric. The available listening was
  not a controlled, blinded multi-listener study.
- Existing earlier benchmark tables include other model sizes, residency
  policies, precision and timing methods. Do not combine them into one ranking.

**Historical conclusion only:** on this older binary set, Python was slower
on the measured workload and the then-tested `acestep.cpp` build was slightly
faster on CUDA. These results do not describe the refreshed upstream build.
Use the new, revision-pinned comparison below once it is complete.

## Research sources and how to use them

Local snapshots are evidence, not automatically current upstream:

- Official Python ACE-Step 1.5:
  <https://github.com/ACE-Music/ACE-Step-1.5>
- `acestep.cpp`:
  <https://github.com/ServeurpersoCom/acestep.cpp>
- GGML:
  <https://github.com/ggml-org/ggml>
  and <https://github.com/ggml-org/ggml/releases/tag/v1.3.0>

Use the current `REFERENCE_SOURCES.md`, `ace-step-implementation-landscape`,
and `benchmark-history.md` as the active source and measurement records.
Older audits are historical context only; do not reactivate retired engine
comparisons, feature claims or candidate lists. Verify any code-level finding
against the current source and build.

### GGML v1.3.0 upgrade and CUDA graphs A/B (completed)

The official v1.3.0 release adds BF16 matmul result controls, BF16 support and
fusions, allocator/scheduler child instances and in-place growth, CPU/CUDA
kernel optimizations, new quantization, and correctness fixes. The pin and
baseline CPU/CUDA builds are updated and tested. A separate CUDA graphs ON
build passed 9/9 CTest tests and three BF16 E2E runs. All six graphs-ON/OFF
outputs were byte-identical; graphs ON had a 10.717 s median versus 10.031 s
OFF, with a large 32.922 s first-run result. Keep the existing OFF default;
this sample showed no performance benefit. The full method and caveats are in
`benchmark-history.md`. The current CMake CPU-variant workaround is
version-specific and still requires a source-level review against v1.3.0
before removal or retention. The broader GGML feature/API audit remains open;
the release upgrade does not by itself prove every v1.3.0 feature has been
evaluated for ACE-Step.

For each newer GGML tag/commit:

1. Compare release notes and source/API diffs with the pinned commit.
2. Locate ACE-Step graphs and tensor types that could exercise the change.
3. Check backend `supports_op`, dispatch/fallback behavior, CUDA architecture,
   Vulkan-driver, ABI and packaging constraints.
4. Build and run the same graph/model/request on CPU and each supported backend.
5. Benchmark with repetitions and resource telemetry; measure output numerics
   and quality impact. Upgrade only when the net project-level result is
   positive and maintainable.
6. Preserve a clear revert path and fallback. Never upgrade GGML simply
   because its version number is higher.

## Required work programme

Proceed independently through the following gates. Keep a concise progress
ledger in this handoff or a dated sibling document. Do not stop after making a
roadmap; execute bounded audits and tests wherever safe.

### Gate 0 — Establish the real baseline

- Record current commit/status/diff and generated package timestamps. Preserve
  all user changes.
- Confirm actual GGML/yyjson versions from CMake cache/build and source.
- Re-run CPU/CUDA CTest and package consumer before changing code.
- Recheck benchmark report schema, model hashes and that named run directories
  exist. Distinguish stale evidence from current evidence.
- Refresh a parity ledger for official Python behavior, current `acestep.cpp`
  and GGML: source URL, exact commit/date/license, feature or behavior, local
  counterpart, evidence, applicability, risk, decision and test.

### Gate 1 — Correctness and defect audit

Audit public API contracts, request validation, input bounds, Unicode, random
seeds, batching/CFG, natural EOS/duration policy, resampling, model metadata,
GGUF tensor loading/types, adapters, cache/residency/eviction, cancellation,
error propagation, thread safety/lifetimes, CPU/CUDA/Vulkan dispatch, package
exports and Python conversion. Search for unchecked arithmetic, invalid
shapes, resource leaks, silent fallback and undefined behavior. Use focused
regressions for each confirmed defect. Test with sanitizers/static analysis
where compatible; document tool/platform limitations rather than claiming
coverage not run.

Compare behavior, not code structure, with the exact official Python commit
and C++ reference revisions. Explain every intentional divergence. Reproduce
any suspected bug against both sides before changing the contract.

### Gate 2 — Full feature and model support ledger

For every upstream advertised feature/model/config, classify:
`supported + tested`, `implemented but untested`, `partial`, `unsupported`,
or `out-of-scope`. Cover at least:

- text-to-music, vocal/instrumental, languages, lyrics/section tags/vocables;
- reference audio/cover, repaint/extend, extract/lego/complete, duration and
  natural stopping;
- LM/DiT families and compatible component combinations;
- all supported model tensor types and quantization profiles, including
  which tensors remain BF16/F16/F32;
- supported schedulers/solvers/guidance, batching, adapters, understanding,
  metadata and cancellation;
- CPU, CUDA, Vulkan and any other officially claimed backend, constrained to
  actual hardware and supported GGML operations.

Do not require product-shell features that are absent from the library's
stated contract. Put uncovered models/quantization cross-products in an
explicit test plan; never mark an entire family covered by a file parse or
single generation.

### Gate 3 — Modern optimization research and controlled implementation

Profile representative end-to-end requests before selecting a bottleneck.
Separate model load, LM prefill/decode, conditioning, DiT, VAE and output
serialization; quantify CPU/GPU idle time, allocations, copies, graph build,
kernel launch, synchronization and peak memory. Kernel profilers may require
permissions; do not change host security policy to obtain counters.

Research candidate mechanisms from current GGML, `acestep.cpp` and relevant
technical sources. Prioritize likely
project-specific wins, including LM graph reuse/static shapes, graph arenas,
KV-window/cache behavior, backend-supported graph allocation, CUDA launch
overhead, VAE/DiT layout/fusion, memory transfer/residency, CPU kernels and
quantization. Each proposal must include a hypothesis, relevant code path,
expected measurable effect, failure modes, quality risk and a minimal
experiment.

Implement one separable candidate at a time behind an internal opt-in until
validated. Do not port a second project's custom GGML fork or architecture
assumptions wholesale. Keep release default unchanged if output quality is
unknown or evidence is inconclusive.

### Gate 4 — Trustworthy performance benchmark

- Same request fixture, prompt/lyrics hash, seed, model weights and nominal
  precision where possible; record any unavoidable mismatch.
- Pin exact commits, compiler, flags, backend, CUDA/GGML versions and model
  file SHA-256. Build the reference binary from recorded source whenever
  feasible; otherwise explicitly label it unverified.
- Use fresh timestamped runs, counterbalanced engine order, warm-up policy,
  separately reported cold-start and warm generation, and at least 5–10
  paired samples for important claims. Report all samples, median, spread and
  uncertainty; investigate outliers, do not selectively remove them.
- Include CPU and CUDA. Add Vulkan/other backends only on real supported
  hardware. Repeat on at least one additional CPU and GPU class before making
  generality claims.
- Record full-process and stage times, RTF, generated duration/code count,
  peak process RAM, system RAM, VRAM and host utilization. Clarify whether
  memory/CPU/GPU telemetry is process-attributed or system-wide.
- Compare apples-to-apples separately from end-to-end user experience:
  same-code synthesis replay isolates decoder; full generation includes LM.
  WAV hashes across engines are not a quality metric.
- Update public README only with stable, relevant aggregate results and
  explicit conditions. Keep local paths, private reference data and internal
  run IDs private.

**Performance acceptance:** a candidate must produce a repeatable improvement
whose paired confidence interval excludes zero (or a predeclared practically
meaningful threshold), without regression in correctness, stability, memory
safety or accepted quality. If it only wins one host/backend, scope the claim
accordingly. A CUDA result that loses to `acestep.cpp` must be shown as such.

### Gate 5 — Quality evaluation

Establish a blinded, randomized, counterbalanced listening protocol before
claiming parity or superiority. Use multiple listeners, adequate sample size,
fixed loudness handling, hidden identities, repeatable prompts and prompts
covering vocals/lyrics, instrumental, languages, durations and ending
behavior. Define evaluation questions (preference, artifacts, lyrics,
arrangement, ending) before collecting judgments. Preserve anonymization keys
separately from listener files.

Use objective measures only as diagnostics: audio duration/tail envelope,
clipping/non-finite/silence checks, loudness, spectral comparisons, model
similarity or music metrics with known scope. Validate metric relevance and
do not equate any one score with listener preference. If no proper panel is
available, explicitly leave quality parity open and keep numerically
different candidates opt-in.

### Gate 6 — Release hardening and handoff

- CPU/CUDA clean-ish build, all CTests, installed package consumer, archive
  content/runtime dependency checks and SHA-256 verification.
- Focused model-backed E2E and required regression matrices on the final
  binaries. Record exact package README and build-log timestamp.
- Inspect public Markdown for hidden/internal path leaks and unsupported
  claims. Keep research/private docs out of root/public docs.
- Summarize fixed issues, unresolved risks, measured wins/losses, commands,
  timestamps, hashes, host limits and the next required external quality
  action. “No known bugs” is not an acceptable substitute for describing
  coverage.

## Required deliverables from the next AI

1. A refreshed, evidence-backed architecture/parity audit and prioritized
   defect list.
2. A feature/model/quantization/backend coverage ledger with tested vs
   untested status.
3. An up-to-date GGML upgrade/optimization candidate ledger (including
   rejected candidates and why).
4. Narrow, tested correctness fixes and performance experiments; no
   speculative broad rewrite.
5. Reproducible CPU/CUDA comparison report against refreshed `acestep.cpp`,
   with full trial data and honest caveats.
6. A controlled quality-study protocol/results, or a clear statement that
   quality remains unverified.
7. Release-ready package validation and an updated, public-safe README.

## Source links to re-pin at task start

- Official Python: <https://github.com/ACE-Music/ACE-Step-1.5>
- `acestep.cpp`: <https://github.com/ServeurpersoCom/acestep.cpp>
- GGML releases: <https://github.com/ggml-org/ggml/releases>
- GGML v1.3.0 notes: <https://github.com/ggml-org/ggml/releases/tag/v1.3.0>

Check official docs/papers and relevant public implementations for each
specific candidate. Cite the exact paper, commit or release and record the
date accessed. A Google/GitHub search result or repository README is a lead,
not proof that an algorithm is correct, compatible or beneficial here.
