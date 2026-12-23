# Changelog

Notable user-facing changes are recorded here. Entries before this file was
introduced are reconstructed from the available Git history.

## [Unreleased]

### Added

- Added GitHub Actions validation for the Windows CPU release build.
- Organized C++ unit, model-backed E2E, conversion, and benchmark validation.
- Added an opt-in repeated inference benchmark that records per-run reports
  and summarizes median and range without downloading reference projects.
- Added profile-based PowerShell builds and tests for CPU, CUDA, E2E, and
  DEBUG configurations, with timestamped build logs.
- Added SHA-256 sidecars for release archives and timestamped output
  directories for model-backed E2E reports.
- Corrected native converter and quantizer discovery in Visual Studio
  multi-configuration build directories.
- Documented model conversion and inference benchmark methods, test conditions,
  and measured results.
- Routed CMake install staging and ZIP packages to their dedicated output
  locations; added timestamped defaults and system-load samples to benchmark
  runs.

### Changed

- Removed the legacy Python model converter and its CI/tests after native
  C++ conversion, quantization, model, and stack matrix validation.
- Added a staged native 14-component/5-profile conversion matrix and a
  lite/recommended/studio/xl-studio CPU/CUDA benchmark matrix.
- Added Zlib-backed native `silence_latent.pt` conversion support.
- Added the native benchmark target to the CPU and CUDA build profiles and
  documented a fresh 2026-12-21 clean-build benchmark verification.
- Exposed CUDA graph capture as a first-class CMake option and enabled it by
  default for CUDA builds.
- Updated the GGML dependency pin from v1.2.0 to the official v1.3.0 release.
- Separated generated build output and local model assets from the source tree.
- Recorded checksums and structural validation for Q8_0 conversions of all
  14 supported runtime components.
- Cast the quantized XL timbre CLS token to F32 before concatenation, enabling
  Q8_0 text-encoder inference with XL DiT variants.
- Decode VAE parameters according to their GGUF tensor type instead of assuming
  BF16 storage.
- Licensed original project code under the PolyForm Noncommercial License
  1.0.0. Third-party components and assets retain their own terms.

### Fixed

- Aligned `MetadataFSM` constrained YAML decoding with upstream ACE-Step 1.5
  formatting (space after field colons, merged `.\n` newline handling in
  caption and value trees, blank-line/`genres:` recovery, and double-space
  prevention) and stopped multi-line `caption:` parsing at all YAML metadata
  field boundaries.
- Skipped the LM planning stage for direct-conditioning tasks (`cover`,
  `cover-nofsq`, `repaint`, `extract`, `complete`, `lego`) when
  `thinking=true`, matching upstream `DIRECT_CONDITIONING_TASKS`.
- Propagated `use_flash_attn` to the FSQ tokenizer during `understand`, logged
  recalculated cover steps when `cover_noise_strength > 0` truncates the
  schedule, defaulted E2E harness `keyscale`/`timesignature` to empty (`N/A`),
  aligned Base DiT matrix cases to `shift=1`, and added MetadataFSM regression
  unit tests.

