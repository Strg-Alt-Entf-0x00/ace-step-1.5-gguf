# Benchmark and Validation Reference

## Host

- Windows 11 Pro
- AMD Ryzen 7 9800X3D
- 31.1 GiB RAM
- NVIDIA GeForce RTX 3060 12 GiB
- NVIDIA driver 591.86
- CUDA Toolkit 13.3
- GGML 1.3.0
- MSVC 19.50.35722.0
- CUDA graphs enabled
- Flash attention enabled

## Stack matrix

| Preset | LM | Text encoder | DiT | VAE |
|---|---|---|---|---|
| lite | 0.6B Q8_0 | 0.6B Q8_0 | Turbo Q4_K | BF16 |
| recommended | 1.7B Q8_0 | 0.6B Q8_0 | Turbo Q8_0 | BF16 |
| studio | 4B Q8_0 | 0.6B Q8_0 | Base Q8_0 | BF16 |
| xl-studio | 4B Q8_0 | 0.6B BF16 | XL-Base Q8_0 | BF16 |

## 10-second Turbo benchmark

Case: `benchmarks/cases/text2music-turbo.json`

| Preset | CPU median | CPU range | CUDA median | CUDA range |
|---|---:|---:|---:|---:|
| lite | 8.150 s | 8.107–8.403 s | 0.532 s | 0.531–0.543 s |
| recommended | 10.304 s | 10.296–10.364 s | 0.525 s | 0.524–0.535 s |
| studio | 15.985 s | 15.923–16.053 s | 0.671 s | 0.659–0.671 s |
| xl-studio | 32.246 s | 32.230–32.619 s | 1.063 s | 1.062–1.064 s |

## 30-second Thinking benchmark

Case: `benchmarks/cases/text2music-turbo-thinking-30s.json`

| Preset | CPU median | CPU range | CUDA median | CUDA range |
|---|---:|---:|---:|---:|
| lite | 37.426 s | 35.727–37.562 s | 5.567 s | 5.538–5.622 s |
| recommended | 52.955 s | 52.151–53.801 s | 7.558 s | 7.552–7.604 s |
| studio | 65.295 s | 62.848–67.407 s | 10.957 s | 10.932–11.036 s |
| xl-studio | 95.341 s | 94.607–97.627 s | 15.532 s | 15.330–15.581 s |

## Native report files

The report files retain build revision, backend, model SHA-256 hashes, request
configuration, warmup runs, measured runs, audio metrics, profile events, and
machine metadata.

| Stack/duration | Report |
|---|---|
| lite CPU 10 s | `20261221T174616000Z.json` |
| lite CPU 30 s | `20261221T174700543Z.json` |
| recommended CPU 10 s | `20261221T174932319Z.json` |
| recommended CPU 30 s | `20261221T175029143Z.json` |
| studio CPU 10 s | `20261221T175406256Z.json` |
| studio CPU 30 s | `20261221T175530852Z.json` |
| xl-studio CPU 10 s | `20261221T180001977Z.json` |
| xl-studio CPU 30 s | `20261221T180236911Z.json` |
| lite CUDA 10 s | `20261221T180910764Z.json` |
| lite CUDA 30 s | `20261221T180924062Z.json` |
| recommended CUDA 10 s | `20261221T180951529Z.json` |
| recommended CUDA 30 s | `20261221T181009160Z.json` |
| studio CUDA 10 s | `20261221T181046022Z.json` |
| studio CUDA 30 s | `20261221T181105354Z.json` |
| xl-studio CUDA 10 s | `20261221T181201377Z.json` |
| xl-studio CUDA 30 s | `20261221T181231577Z.json` |

## Conversion validation

- 67 passed artifact/profile combinations.
- 14 runtime components × BF16/Q8_0/Q4_K/Q5_K/Q6_K were attempted where applicable.
- 3 VAE K-quant combinations marked not applicable.
- The report contains component, quantization, size, status, SHA-256, and details:
  `.archive/2026-12-21-final-validation/model-matrix.json`.

The VAE is excluded from K-quant release profiles because the native quantizer
cannot find eligible BF16 matrix tensors for Q4_K, Q5_K, or Q6_K. BF16 remains
the VAE default and Q8_0 remains the validated mixed-format compatibility path.

## Output validity

For the final 16 benchmark reports and 48 measured run entries:

- 48/48 measured runs had zero clipped samples.
- 48/48 measured runs had zero non-finite samples.
- All requests completed with finite PCM output.
- Audio quality was not assessed in the benchmark matrix.

## Interpretation limits

- These are host-specific values.
- No direct comparison to another GPU architecture is made.
- Different requests, quantizations, residency modes, and warmup methods invalidate direct cross-run comparisons.
- The historical Python comparison is separate and not a current native-Q8_0 baseline.
