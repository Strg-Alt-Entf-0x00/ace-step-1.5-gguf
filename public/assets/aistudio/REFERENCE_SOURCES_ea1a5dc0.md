# Active ACE-Step reference sources

The active native performance comparison is this library against upstream
`acestep.cpp`. The official Python project is retained only as a model
behavior and feature reference. No other engines or forks are active
comparison targets.

## Current upstream `acestep.cpp`

- Repository: <https://github.com/ServeurpersoCom/acestep.cpp>
- Revision: `dea01b490beb0a58dfd6d4b8d37bfb8392236176`
- GGML submodule: `9b044a1dabb929ba14444fab3fdff5ddebe067ee`
- Checkout status: clean at the recorded revision
- Role: primary native C++ comparison and implementation-parity reference

Record this exact revision, GGML submodule, build options, binary hash, model
hashes, host, backend and request for every comparison. Do not copy upstream
implementation files wholesale; evaluate each behavior or optimization
against the library's API, supported models and reproducible tests.

## Official Python behavior reference

- Repository: <https://github.com/ace-step/ACE-Step-1.5>
- Previously pinned benchmark revision:
  `ca1e85fe9430179831e6bc6be790c332190a3866`
- Role: clarify model/task semantics and feature support when needed; not an
  active performance benchmark target.

Re-pin the official source before making new behavior-parity claims. A matching
seed or request does not imply identical tensors or audio output.

## Project GGML dependency

- Repository: <https://github.com/ggml-org/ggml>
- Project pin under validation: `v1.3.0`
  (`1b7fc2e968acd728a254926a97e673ce375e0942`)
- Role: official GGML dependency fetched by the project's CMake build.

This official dependency is separate from the `acestep.cpp` GGML fork revision
above. Benchmark and release records must identify both independently.
