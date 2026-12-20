# Inference benchmark

`run_inference.ps1` runs a fixed request in fresh processes, validates each
PCM16 WAV result, and records the per-run reports plus a summary containing the
median and range. It measures end-to-end generation, including model loading
and output writing; it is not a kernel-only measurement or an audio-quality
test.

Build the example first, then provide its path and the local model directory:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\benchmarks\run_inference.ps1 `
  -Example "path\to\acestep_generate_example.exe" `
  -ModelDirectory "path\to\models" `
  -Backend CUDA `
  -Repeats 5 `
  -DurationSeconds 30 `
  -Seed 123456
```

By default, the runner uses no reference audio and creates a uniquely named
local output directory. Set `-ReferenceAudio` explicitly to include a
reference WAV. Model filenames, request parameters, and backend label can also
be supplied as arguments. The runner does not download models, benchmark data,
or comparison projects.

For comparisons with the official Python implementation or `acestep.cpp`,
prepare each reference independently at a fixed upstream commit. Record its
commit, dependency versions, model hashes, request, hardware, and measurement
method; a result from one implementation or host must not be presented as a
general performance or audio-quality claim.
