# Engine task integration matrix

This opt-in model-backed suite exercises the public `Engine` API rather than
measuring only text-to-music generation. It covers `understand`,
`text2music`, reference-audio conditioning, `cover`, `cover-nofsq`, repaint
inpainting and outpainting, stem `extract`, regional `lego`, and `complete`.
It uses a short Turbo request for Turbo DiT models and 50-step Base/SFT
requests for stem tasks.

## Fixture

Supply a 30-second, 48 kHz, stereo, PCM16 WAV. The suite does not download
audio. For the local folk-song fixture used during Windows validation, a
normalized WAV was created from the user-provided M4A. The original source
recording and normalized fixture stay local under `.data/`.

The generated files are named from the task, DiT profile, duration or region,
step count, and seed, for example:

`die-gedanken-sind-frei__repaint-inpaint__turbo-q8_0__region-08-18s__auto-mask__seed-20261227.wav`

Each WAV has a JSON report with model hashes, request values, runtime, duration,
peak, RMS, non-finite/clipped sample counts, and output SHA-256. Logs and audio
are written only to the selected local output directory. Reports assess
technical execution, not musical or separation quality; listen to the outputs
before drawing quality conclusions. The `understand` case records the full
generated caption and lyrics in its JSON report so its semantic output can be
reviewed as well.

## Build and run

Configure an E2E build with the test fixture:

```powershell
.\build.ps1 -Profile E2E -ReferenceAudio .\.data\engine-validation\input\die-gedanken-sind-frei__source-30s__48k-stereo-pcm16.wav
```

The E2E profile builds the task host and registers
`acestep_engine_task_matrix_e2e` with CTest. To run only this suite against an
existing build:

```powershell
ctest --test-dir .\.builds\E2E\Release -C Release -R '^acestep_engine_task_matrix_e2e$' --output-on-failure
```

The runner requires the matching GGUF files below `.models\gguf\`. It keeps
each run in a new timestamped directory and does not overwrite previous audio
or reports.
