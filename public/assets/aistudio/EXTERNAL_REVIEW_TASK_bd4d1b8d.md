# External Review Task

## Goal

Perform a second, independent engineering review of the ACE-Step 1.5 GGUF C++ implementation after the 2026-12-21 validation pass. The review is to identify concrete bugs, correctness hazards, performance bottlenecks, unsupported claims, build/package defects, and high-value optimization opportunities.

## Input

Review the source tree and test/build code, but exclude generated/private directories:

- `.models/`
- `.archive/`
- `.builds/`
- `.dist/`
- `.logs/`
- `.data/`
- `.docs/`

Use the handoff documents in `.docs/` and the final JSON reports in `.archive/2026-12-21-final-validation/`.

Do not repeat unverified claims as facts. Distinguish source-evidence findings from hypotheses.

## Priority areas

### 1. Graph and replay correctness

Review:

- `src/acestep/static-graph.h`
- `src/acestep/graph-arena.h`
- LM decode/prefill graph caches
- batched LM graph cache keys
- DiT graph cache
- VAE static graph
- `ggml_set_rows`
- padded KV masks
- graph arena rewinding
- resident tensor handling
- fallback schedulers

Specifically verify:

- That graph address stability is real and intentional.
- That resident inputs/outputs are not overwritten.
- That cache key dimensions cover all dynamic data-dependent shapes.
- That KV positions and masks remain correct across replay.
- That graph fallback allocations reset correctly.
- That CUDA graph capture/replay is compatible with dynamic tensor writes.
- That static graph allocations do not introduce stale buffer ownership.

### 2. CUDA graph and scheduler optimization

Review:

- whether CUDA graph capture is actually on and effective;
- graph capture frequency and node stability;
- host/device synchronization barriers;
- scheduler split/copy overhead;
- direct gallocr versus scheduler fallback;
- graph key granularity;
- multithreaded backend state;
- async execution and explicit synchronization points;
- 12 GiB VRAM residency.

Do not assume the benchmark improvement is solely from CUDA graphs.

### 3. LM path

Review:

- prefill/decode graph construction;
- 256-padded KV spans;
- F16/F32 KV numerical behavior;
- batched sets and CFG sets;
- flash-attention fallback;
- partial LM-head handling;
- natural EOS and constrained decoding;
- model cache budget/release behavior;
- 0.6B/1.7B/4B performance scaling.

### 4. DiT path

Review:

- static graph/build reuse;
- attention masks;
- RoPE position and batch layouts;
- mask elision;
- CFG batching;
- solver integration;
- repaint and crossfade paths;
- quantized weight/matmul layouts;
- XL text/CLS handling.

### 5. VAE path

Review:

- conv transpose layout;
- weight norm fusion;
- Snake parameter loading;
- BF16/F32/Q8_0 type decisions;
- tiled/streamed decode graph reuse;
- experimental implicit GEMM option;
- whether a legitimate K-quant path can exist.

The current release position is that VAE K4/K5/K6 are not applicable, not merely unmeasured.

### 6. Converter and quantizer

Review:

- Safetensors parsing;
- sharded checkpoint handling;
- tensor dtype and shape handling;
- F32/F16/BF16/Q8_0/Q4_K/Q5_K/Q6_K correctness;
- block divisibility;
- small/vector tensor retention;
- `silence_latent.pt` Zlib handling;
- existing GGUF reuse validation;
- temporary-file and atomic-output behavior;
- native and package export behavior;
- Windows path and UTF-8 handling.

### 7. Benchmarks

Verify that:

- reported times represent the intended phase;
- warmup and measurement phases are separated;
- repeated runs are comparable;
- host telemetry is not misattributed;
- generated output metrics are interpreted correctly;
- 10-second and 30-second benchmark differences are not conflated;
- matrix stack definitions match the actual model files;
- historical claims are labeled by method and GGML version.

## Explicitly requested output format

Return:

1. `BLOCKING`: correctness or safety bugs that must be fixed first.
2. `HIGH`: likely performance or stability defects.
3. `MEDIUM`: maintainability or test gaps.
4. `DOCUMENTATION`: unsupported or misleading claims.
5. `NOT FOUND`: reviewed areas with no concrete defect.

For every finding include:

- file path and line/function;
- why it is a defect;
- reproduction or evidence;
- severity;
- proposed fix;
- whether a benchmark or test should be added.

Do not propose speculative fixes without identifying an observable failure or a clear code invariant violation.
