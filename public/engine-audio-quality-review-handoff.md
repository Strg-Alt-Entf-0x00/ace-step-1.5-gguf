# ACE-Step Engine Audio-Quality Review — External AI Handoff

**Date:** 2026-12-22  
**Scope:** `ace-step-1.5-gguf` component repository only. Do not inspect or
modify the SinfonAI host application.

## Executive summary

An opt-in CUDA integration matrix completed all 11 cases without runtime or
basic signal-integrity failures. That result is **not an audio-quality pass**.
The harness only checks output existence, duration tolerance, non-zero RMS,
finite samples, and clipping. Noise or musically incoherent output can pass.

The user listened to all generated samples and reported severe quality problems
in several core tasks: `extract`, `complete`, Base text-to-music, and both
cover variants were not musically satisfactory. Turbo text-to-music was the
most recognizable, but did not resemble the source. Repaint and outpaint
preserved the source around their edited regions as expected, but the new
material was only partly coherent or musically mismatched.

There is a particularly strong semantic concern: three `understand` runs on
the same 30-second German folk-song fixture returned different, orchestral
captions, inaccurate durations/metadata, and instrumental/no-lyrics outputs.
The model's full returned caption and lyrics are now captured in the focused
rerun report.

**Do not describe the engine or these tasks as quality-validated.** The
external review should distinguish confirmed technical behavior, user
listening observations, and hypotheses requiring code/model investigation.

## Test provenance

- Repository revision recorded in the suite report: `8bc8cd5`.
- The test harness, matrix, runner, and integration CMake registration were
  uncommitted working-tree files when the suite ran; the revision alone does
  not reproduce the exact test setup.
- Host: Windows 11 build 26200; CUDA on an NVIDIA GeForce RTX 3060, 12 GiB.
- Backend: CUDA. This is not a CPU/CUDA comparison.
- Input: user-provided recording of **“Die Gedanken sind frei”**, prepared as
  a 30-second, 48 kHz, stereo, PCM16 WAV. SHA-256:
  `54C49646B5DAB5C855441BC1E14CB676A20AEEC198E2BD1D149AEFE6587F11AC`.
- Model stack: LM `acestep-5Hz-lm-1.7B-Q8_0.gguf`,
  text encoder `Qwen3-Embedding-0.6B-Q8_0.gguf`, VAE `vae-BF16.gguf`,
  and task-specific Turbo/Base/SFT Q8_0 DiT.
- The suite report records hashes for each exact model and output. Do not
  distribute model weights or the source recording as part of this document;
  obtain any required sharing permission separately.

## Machine-checked suite results

Original run: `20261222T150449730Z`; suite status `passed`, 11/11 cases.
“Passed” below means only that the harness's technical assertions passed.

| Case | DiT / main settings | Audio output | Runtime | User listening assessment |
|---|---|---:|---:|---|
| Understand | Turbo Q8_0 | Analysis only | 8.001 s | Returned content appears unrelated; see semantic findings below |
| Text-to-music | Turbo Q8_0, 8 steps | 9.84 s | 9.546 s | Somewhat recognizable as a short music fragment; not the source melody |
| Text-to-music + reference | Turbo Q8_0, 8 steps | 9.20 s | 6.438 s | Similar to Turbo text-to-music, perhaps a little clearer; not the source |
| Text-to-music | Base Q8_0, 50 steps | 9.20 s | 53.743 s | User hears disorganized/noisy sounds |
| Cover | Turbo Q8_0, 8 steps | 30 s | 11.678 s | Guitar-like plucking; source melody not recognizable |
| Cover-no-fsq | Turbo Q8_0, 8 steps | 30 s | 21.418 s | Similar to cover, perhaps slightly clearer; source not recognizable |
| Repaint inpaint | Turbo Q8_0, 8 steps; 8–18 s region | 30 s | 15.110 s | Original to about 7 s; replacement section sounds somewhat coherent/rhythmic; original resumes after about 18 s |
| Repaint outpaint | Turbo Q8_0, 8 steps; append 10 s | 40 s | 11.261 s | Original through about 30 s; generated ending sounds musically mismatched |
| Extract vocals | SFT Q8_0, 50 steps | 30 s | 13.745 s | User hears disorganized sounds, not a usable vocal stem |
| Lego drums | Base Q8_0, 50 steps; 10–20 s region | 30 s | 22.409 s | Original before/after region; user hears chaotic content in the edited section |
| Complete vocals | SFT Q8_0, 50 steps; input is extract output | 30 s | 22.168 s | User hears disorganized sounds |

These assessments are the user's subjective listening notes, not an
independent or blinded evaluation. No objective musical similarity, stem
isolation, intelligibility, or quality metric was run.

All 10 generated files had finite samples and zero clipped samples according
to the harness. Their RMS values were non-zero, and duration was within the
per-case tolerance. The generated float peak was normalized to approximately
`0.891251`; that is not evidence of musical fidelity. In
`engine_task_test.cpp`, `audio_ok` only rejects invalid duration, non-finite
samples, clipping, or near-silence. This explains how the user can hear
unusable audio while the automated case says `passed`.

## Understand semantic results

The original suite report contains only character counts for the generated
caption and lyrics. Its stderr log nevertheless records:

- Input is 30 seconds; returned duration was 31 s.
- BPM 125, E minor, time signature `3`, language `unknown`.
- Caption begins: “A grand, cinematic orchestral piece driven by soaring
  string melodies…”
- Lyrics length 14 characters (the subsequent captured runs show outputs such
  as `[Instrumental]`).

The integration harness was then updated to include the full caption and
lyrics in the `understand` result JSON. A focused rerun on the same input,
captured at
[`understand__source-audio__semantic-rerun.json`](../.data/engine-validation/runs/20261222T150449730Z/understand__source-audio__semantic-rerun.json),
returned:

- Seed `23372897`; duration 39 s for a 30-second input; BPM 115, E minor,
  time signature `4`, language `unknown`.
- Lyrics: `[Music starts]` followed by `[Instrumental]`.
- Caption describes “a dramatic and sweeping orchestral piece driven by a
  full string section,” building to a cinematic climax.

A separate console-only rerun (seed `1112574140`) reported 34 s, BPM 120,
A major, time signature `4`, language `zxx`, lyrics `[Instrumental]`, and a
different “whimsical… orchestral… glockenspiel” caption. That individual
console result was not written to a separate file. Together, these are
concerning mismatches and run-to-run variation, not a statistically sufficient
quality study.

The original suite's compact result is in
[`suite-report.json`](../.data/engine-validation/runs/20261222T150449730Z/suite-report.json);
per-case stderr logs are alongside it. The source fixture itself is local and
not included here.

## What the code and reports establish

- `extract` is implemented as stem isolation from a full mix; it is not a
  conventional deterministic source-separation utility.
- `complete` is implemented as extending an isolated stem.
- The runner's `input_case_id` chaining worked: the `complete` case's input
  SHA-256 exactly matches the `extract` case's output SHA-256. The poor
  `complete` sound is not explained by accidentally feeding the original mix.
- `lego` logged a generated latent region `[250, 500)` of 750 frames, which
  corresponds to 10–20 seconds at 25 frames/second. The source is intentionally
  kept outside that interval; this matches the user's boundary observation.
- Repaint likewise retains the source outside its edited region; outpaint
  appends generated audio after the source.
- The cover cases used the same fixture as both source audio and reference
  audio. `cover` used `audio_cover_strength=0.7` and
  `cover_noise_strength=0.1`; `cover-nofsq` used strength `1.0`.
- Cover requests had `instrumental=false`, but no explicit lyric text. The
  test did not first run `understand` and feed an edited transcript into cover.
  Whether explicit lyrics would improve fidelity is untested.

## Configuration and interpretation questions (not established root causes)

The task matrix set `shift=3` for all cases, including Base and SFT DiTs, and
used `guidance_scale=7` for Base/SFT cases. The source's parameter-resolution
comments describe automatic defaults of 8 steps / guidance 1 / shift 3 for
Turbo and 50 steps / guidance 1 / shift 1 for Base/SFT. However, the repository
also has Base-CFG benchmark cases using guidance 7 and shift 3. Therefore these
values must be checked against the exact model/task reference settings; do not
silently assume either that the matrix is wrong or that it is optimal.

Other test limitations:

- Text-to-music cases were short (about 9–10 seconds) and used `[Instrumental]`;
  this does not establish vocal generation quality.
- The source and reference conditioning test used one short fixture and one
  seed per case.
- Only Q8_0 DiTs were used here; this does not isolate quantization as a cause.
- The matrix assesses execution and waveform sanity, not semantic correctness,
  source similarity, stem isolation quality, or musical coherence.

## Requested external review

Please inspect the supplied component source and this evidence, then provide
an evidence-based review. Prioritize:

1. Trace the public `Engine` request fields through task dispatch, conditioning,
   DiT instruction construction, model selection, sampling, VAE decode, and
   normalization. Identify concrete mismatches or likely implementation bugs.
2. Verify intended semantics and reference settings for `understand`,
   `cover`, `cover-nofsq`, `repaint`, `lego`, `extract`, and `complete`.
   In particular, determine whether the SFT/Base stem requests and cover
   requests are formed correctly.
3. Check recommended `guidance_scale`, `shift`, step count, lyrics/instrumental
   settings, and any task-specific model requirements against the exact ACE
   Step model family and available local docs/source. Clearly distinguish
   verified recommendations from hypotheses.
4. Investigate why `understand` repeatedly describes orchestral music,
   outputs `[Instrumental]`, and returns inconsistent duration/tempo/key
   metadata for the same fixture.
5. Explain what this engine can reasonably promise: source-conditioned remake
   versus near-copy, voice/timbre reference versus identity cloning, and
   extract versus high-quality stem separation. Do not make quality claims
   from runtime success.
6. Recommend the smallest diagnostic reruns that can discriminate among
   request/configuration errors, model/quantization issues, and core engine
   defects. Avoid proposing a broad rewrite before identifying evidence.
7. Review whether test reports should explicitly say `technical_pass` and
   `quality_not_assessed` (or equivalent), so a valid but unusable waveform
   cannot be mistaken for successful audio quality.

For each finding, cite exact files/functions and classify it as a reproduced
bug, a verified configuration issue, a plausible hypothesis, or a model/task
limitation. Do not change the host application or make undocumented quality
claims.

## Suggested files to include with the external review

Provide the component source snapshot plus these relevant files:

- `tests/integration/engine_task_test.cpp`
- `tests/e2e/engine-task-matrix.json`
- `tests/e2e/run_engine_task_matrix.ps1`
- `tests/e2e/README.md`
- `include/acestep/engine.hpp`
- `src/acestep/engine.cpp`
- `src/acestep/request.h`
- `src/acestep/task-types.h`
- `src/acestep/pipeline-synth.cpp`
- `src/acestep/pipeline-synth-ops.cpp`
- `src/acestep/pipeline-understand.h`
- Relevant benchmark case JSON files for Base-CFG and Turbo settings.

The `.docs` directory is ignored by Git in this repository. This handoff is a
local review document, not a committed/public document. The test WAVs, model
weights, original recording, and `.data` reports/logs are also local; share
audio or model assets only if their licensing and the review workflow permit.

## Reproduction command

After building the opt-in CUDA integration target and supplying the local
fixture and GGUF models:

```powershell
.\tests\e2e\run_engine_task_matrix.ps1 `
  -Harness .\.builds\CUDA\Release\tests\integration\Release\acestep_engine_task_test.exe `
  -ModelDirectory .\.models\gguf `
  -SourceAudio .\.data\engine-validation\input\die-gedanken-sind-frei__source-30s__48k-stereo-pcm16.wav `
  -OutputDirectory .\.data\engine-validation\runs `
  -CasesFile .\tests\e2e\engine-task-matrix.json
```
