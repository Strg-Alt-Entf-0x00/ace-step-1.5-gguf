# Changelog

Notable user-facing changes are recorded here. Entries before this file was
introduced are reconstructed from the available Git history.

## [Unreleased]

### Added

- Added profile-based PowerShell builds and tests for CPU, CUDA, E2E, and
  DEBUG configurations, with timestamped build logs.
- Documented model conversion and inference benchmark methods, test conditions,
  and measured results.
- Routed CMake install staging and ZIP packages to their dedicated output
  locations; added timestamped defaults and system-load samples to benchmark
  runs.

### Changed

- Separated generated build output and local model assets from the source tree.
- Corrected the private Python converter test location and its converter path.
- Licensed original project code under the PolyForm Noncommercial License
  1.0.0. Third-party components and assets retain their own terms.

