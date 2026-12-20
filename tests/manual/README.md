# Manual validation

The default C++ test suite is offline and deterministic. Manual validation
covers hardware and operating-system behavior that CTest cannot assess.

## CPU smoke test

Prerequisites:

- A converted ACE-Step GGUF model set.
- Reference audio or prompts for a short text-to-music run.
- Enough local memory and disk space for the selected model components.

Steps:

1. Build and install the CPU package.
2. Run the package consumer.
3. Generate a short clip with an explicit local LM, text encoder, DiT, and VAE
   model path.
4. Decode or inspect the generated output with a host audio application.

Observe for load failures, crashes, out-of-memory conditions, abnormal latency,
unreadable output, and unstable repeated runs.

## CUDA smoke test

Prerequisites:

- A compatible CUDA Toolkit and NVIDIA driver.
- A CUDA package built for the target GPU architecture.
- A converted model set.

Steps:

1. Build and install with the CUDA profile.
2. Run a short text-to-music or reference-conditioned generation.
3. Repeat the same prompt and seed if deterministic output is available.

Observe for backend initialization failures, CUDA device fallback, driver or
runtime errors, memory exhaustion, and output stability across repeated runs.

## Vulkan smoke test

Prerequisites:

- A Vulkan-capable GPU, matching driver, and Vulkan loader.
- A Vulkan package built on the target platform.
- A converted model set.

Steps:

1. Configure an explicit Vulkan build.
2. Run the package consumer and a short generation.
3. Repeat on the intended GPU and driver.

Observe for adapter enumeration failures, shader or backend initialization
errors, memory exhaustion, and output stability. CPU and GPU quality should
be compared only with the same workload, model, seed, and configuration.
