# Übergabe an die lokale Windows/MSVC/CUDA-Entwicklungsumgebung (`ace-step-1.5-gguf`)

**Datum:** 2026-12-23  
**Von:** Projektleitung / C++-Architektur-Review (Cloud-Workspace)  
**An:** Lokaler VS-Code-Coding-Assistent (Windows / MSVC / CUDA / lokale GGUF-Modelle)

---

## 1. Arbeitsmodus & Verifikationsstatus (wichtig)

- **Alle 9 unten gelisteten C++- und Testdateien sind in diesem Branch bereits direkt geändert** – nach `git pull` bitte mit `git diff --stat` prüfen; manuelles Nachpflegen von Diffs ist nur nötig, falls nicht über Git synchronisiert wird.
- **Unbestätigt für Windows/MSVC/CUDA:** Die Änderungen wurden im Linux-Container (`g++ 12.2`, `CMake 3.30.5`, CPU-only, ohne echte GGUF-Modelle) kompiliert und dort gegen die 11 Unit-Tests geprüft. **Das gilt ausdrücklich NICHT als lokale Windows/MSVC-, CUDA- oder E2E-Verifikation.** Erst dein lokaler Lauf auf Windows mit MSVC, CUDA und den echten Modellen zählt als Abnahme.
- **Repo-Hygiene:** Die temporär aus `data.zip` entpackten `.data`-Ordner und Audiodateien (`e2e-runs/`, `engine-validation/`, `extract-control/`, `benchmarks/native/`, `release-batch-validation/`, `audio-check/`, `model-validation/`, `*.wav`, `*.m4a`, `*.mp3`, `text.txt`) wurden vor dem Sync aus dem Repo-Root entfernt, damit keine Binär-/Log-Artefakte ins Git gelangen.
- **Public ABI unverändert:** `include/acestep/engine.hpp` wurde nicht verändert.

---

## 2. Verifizierte Befunde vs. Architektur-Grenzen

### A. Forensisch aus den `.data`-Logs & Upstream (`ACE-Step-1.5`) bewiesen

1. **`MetadataFSM` YAML-Spacing- & Merged-Newline-Bug (`src/acestep/metadata-fsm.h`)**
   - **Beleg aus lokalen Logs:**
     - `text2music__base-q8_0__10s__steps-50__seed-20261224.stderr.log` erzeugte:
       `bpm:111`, `duration: 18` (trotz `duration_seconds=10`), `keyscale:C major`, `language:id`, `timesignature:4/4`.
     - `understand__source-audio` (`2026-12-23_14-13-50`) erzeugte `vocal_language: "zxx"`, obwohl `fsm=yes` aktiv war und `"zxx"` nicht in `VALID_LANGUAGES` steht.
   - **Ursache 1 (Spacing):** `build_value_tree()` und die erzwungene Feld-Injektion in `apply_mask()` bauten `"bpm:" + val + "\n"` **ohne Leerzeichen** nach `:`. Upstream `acestep/constrained_logits_processor.py` (Zeilen 219–235, 801–902, 1904) erzeugt `"bpm:"` im `*_NAME`-State, tokenisiert Werte aber explizit mit `"bpm: "` (mit YAML-Leerzeichen) und strippt `"bpm:"`. Ohne Leerzeichen lagen alle FSM-Felder außerhalb der Trainingsverteilung des 5Hz-Qwen3-LM.
   - **Ursache 2 (Merged `".\n"`):** In `CAPTION_VALUE` prüfte die FSM nur `token == newline_tok`. Qwen3-BPE verschmilzt Satzende + Zeilenumbruch zu einem Token (`".\n"`). Dadurch blieb die FSM nach der Caption im freien `CAPTION_VALUE`-Modus hängen, ignorierte `forced_duration=10` und ließ `language: zxx` passieren.
   - **Ursache 3 (`genres:` / Leerzeilen):** Emittierte das LM `genres:`, blieb `caption_ending = true` dauerhaft hängen (`field_name_to_value_state("genres") == DISABLED`). Eine Leerzeile `\n\n` setzte ebenfalls fälschlich `caption_ending = true`.

2. **Multi-Line-Caption-Parser (`src/acestep/prompt.h`)**
   - `parse_cot_and_lyrics()` suchte nach `caption:` nur nach `\nduration:` oder `\nkeyscale:`. Folgt `\ngenres:`, `\nlanguage:` oder `\ntimesignature:`, wurden diese Felder in `caption` verschluckt.

3. **Fehlender `DIRECT_CONDITIONING_TASKS`-LM-Skip (`src/acestep/task-types.h`, `src/acestep/engine.cpp`)**
   - Upstream `acestep/inference.py` (Zeilen 36–38, 623–660) überspringt die LM-Phase konsequent für `{"cover", "cover-nofsq", "repaint", "extract", "complete", "lego"}`, damit LM-generierte Audio-Codes oder Captions niemals `source_audio` verdrängen oder mit `extract`-Instruktionen kollidieren. `Engine::generate` führte bei `request.thinking = true` bislang trotzdem das LM aus.

4. **Fehlendes `fsq->use_flash_attn` in `understand` (`src/acestep/pipeline-understand.cpp`)**
   - Im Gegensatz zu `pipeline-synth-ops.cpp:198` wurde `fsq->use_flash_attn` vor `tok_ggml_encode()` nicht gesetzt.

5. **`cover-nofsq` Schritt-Quantisierung (`src/acestep/pipeline-synth-ops.cpp`)**
   - **Beleg per SHA-256 aus `anke-prehandoff-repro-2026-12-23` & `anke-diagnosis-2026-12-23`:**
     - `0.95` == `0.90` bit-identisch (`e6d72481...` / `cb17c5b7...`, beide wechseln bei `5/6`).
     - `0.75` == `0.70` bit-identisch (`1a044f35...`, beide wechseln bei `4/6`).
     - Kipppunkt bei `0.65` (`f6db3b55...`, Wechsel bei `3/6`).
   - **Ursache:** `steps=8, shift=3, cover_noise_strength=0.1` verkürzt korrekt (identisch zu Upstream `modeling_acestep_v15_turbo.py:2059-2091`) auf `remaining_steps=6` und berechnet `cover_steps = int(6 * audio_cover_strength)` neu. Der Lyric-Encoder ist auch bei `1.0` aktiv (`final-ab-cover-nofsq` vs. `unicode-nofsq`: `7.6 %` RMS-Diff).
   - **Änderung:** Kein Mathe-Eingriff (Upstream-Parität bleibt erhalten); lediglich `[Init-Noise]` loggt jetzt explizit `recalculated_cover_steps=X/Y`.

6. **E2E-Harness-Defaults & Base-`shift` (`tests/integration/engine_task_test.cpp`, `tests/e2e/engine-task-matrix.json`)**
   - `engine_task_test.cpp` injizierte standardmäßig `keyscale = "C major"` und `timesignature = "4/4"` (für *Sweet Dreams* in C-Moll falsch; bei `extract` sollte `N/A` stehen).
   - Base-Model-Cases (`text2music__base`, `extract`, `lego`, `complete`) nutzten `shift = 3` (Turbo-Default) statt `shift = 1` (Base-Default).

### B. Bewusste Architektur-Grenze (kein Engine-Bug)

- ACE-Step `extract` ist ein **generatives** Diffusionsmodell, kein diskriminativer Masken-Separator. Im Kontrolllauf auf *Sweet Dreams* lag der Intro-RMS (0–15 s, rein instrumental) bei `~0.12`. Auch nach dem Fix (`N/A`-Metadaten + `shift=1`) bleibt für blutungsarme Stem-Trennung ein externer diskriminativer Separator (BS-RoFormer / Mel-Band-RoFormer / HTDemucs) auf Host-Seite die sauberere Lösung — **nicht** als Bloat in `ace-step-1.5-gguf`.

---

## 3. Geänderte Dateien, Wirkung, Risiken & Rollback

| Datei | Änderung & erwartete Wirkung | Risiko / Hinweis |
|---|---|---|
| `src/acestep/metadata-fsm.h` | YAML-Leerzeichen in `build_value_tree()` und `apply_mask()`, `".\n"`-Erkennung in `CAPTION_VALUE` und Value-Trees, Leerzeilen- & `genres:`-Recovery, `": "`-Schutz gegen Doppel-Leerzeichen. | Niedrig. Prüfen unter MSVC (`char`/signedness/C++23) und an echten LM-Logs (`<think>`-Format). |
| `src/acestep/prompt.h` | Multi-Line-`caption:` stoppt am frühesten Feldmarker (`\nduration:`, `\ngenres:`, `\nkeyscale:`, `\nlanguage:`, `\ntimesignature:`). | Sehr niedrig. |
| `src/acestep/task-types.h` | Neue Helper-Funktion `is_direct_conditioning_task()`. | Sehr niedrig (header-only inline). |
| `src/acestep/engine.cpp` | Überspringt LM bei `request.thinking && is_direct_conditioning_task(...)` mit stderr-Hinweis. | Niedrig. Falls ein externer Aufrufer bisher bewusst `cover` mit `thinking=true` ohne `source_audio` nutzte, wird LM jetzt übersprungen (exakte Upstream-Parität). |
| `src/acestep/pipeline-understand.cpp` | Setzt `fsq->use_flash_attn = ctx->params.use_fa && (fsq->backend != fsq->cpu_backend);`. | Sehr niedrig; auf CUDA verifizieren. |
| `src/acestep/pipeline-synth-ops.cpp` | Loggt `recalculated_cover_steps=%d/%d` in `[Init-Noise]`. | Kein funktionales Risiko (reine Log-Erweiterung). |
| `tests/integration/engine_task_test.cpp` | Standard-Defaults für `keyscale` und `timesignature` von `"C major"`/`"4/4"` auf `""` geändert (`N/A`). | Niedrig; Cases mit explizitem `keyscale`/`timesignature` im JSON sind unverändert. |
| `tests/e2e/engine-task-matrix.json` | Base-Cases (`text2music__base`, `extract`, `lego`, `complete`) auf `"shift": 1` gestellt. | Niedrig; reine Testmatrix-Parameter. |
| `tests/unit/test_audio_quality_regressions.cpp` | Neuer Regressionstest `test_metadata_fsm_yaml_spacing_and_merged_newline_regressions()` (YAML-Spacing, `".\n"`, Leerzeile, `genres:`, `"zxx"`-Block, `": "`-Injektion, `is_direct_conditioning_task`). | Kein Produktionsrisiko (reiner Unit-Test). |

**Rollback (falls ein einzelner Punkt unter MSVC/CUDA unerwartet regrediert):**
```powershell
git checkout -- <dateipfad>
```
Oder kompletter Revert des Commits über `git revert <commit-sha>`.

---

## 4. Exakte lokale Windows/MSVC/CUDA-Prüfbefehle

Bitte in der echten Windows-Worktree nach `git pull` ausführen:

### Schritt 1: Worktree & Diff prüfen
```powershell
git status
git diff --stat HEAD~1..HEAD
```

### Schritt 2: Windows/MSVC CPU-Build, CTest, Install, Package-Consumer & CPack
```powershell
.\build.ps1 -Profile CPU
```
*(Erwartung: exit 0, alle Unit-Tests grün inkl. `acestep_audio_quality_regressions_test`, Package-Consumer grün.)*

### Schritt 3: Windows/MSVC CUDA-Build & CTest (falls CUDA-Toolkit vorhanden)
```powershell
.\build.ps1 -Profile CUDA
```
*(Erwartung: exit 0, keine MSVC/NVCC-Warnungen oder Fehler in den geänderten Dateien.)*

### Schritt 4: Gezielter E2E-Aufbau & Matrix-Lauf mit **frischem, leerem** Output-Verzeichnis
> **Hinweis zum bisherigen E2E-Fehler („nicht-leeres Outputverzeichnis“):** Ein bloßes `ctest` auf einem bestehenden `.builds\E2E\Release` nutzt den gecachten `ACESTEP_E2E_OUTPUT_DIRECTORY` erneut. Immer entweder `build.ps1 -Profile E2E` (erzeugt frischen Zeitstempel-Ordner) oder `run_engine_task_matrix.ps1` mit neuem `-OutputDirectory` verwenden.

Beispiel für vollständigen E2E-Profil-Build (erzeugt frisches `.data\e2e-runs\<timestamp>`):
```powershell
.\build.ps1 -Profile E2E -ReferenceAudio "<pfad-zu-30s-48k-stereo-pcm16.wav>"
```

Oder gezielter Matrix-Lauf nach dem Build des Harness `acestep_engine_task_test.exe`:
```powershell
$stamp = Get-Date -Format 'yyyy-MM-dd_HH-mm-ss'
$outDir = ".data\e2e-runs\post-fsm-fix-$stamp"
powershell -NoProfile -ExecutionPolicy Bypass -File tests\e2e\run_engine_task_matrix.ps1 `
  -Harness ".builds\E2E\Release\tests\integration\Release\acestep_engine_task_test.exe" `
  -ModelDirectory ".models\gguf" `
  -SourceAudio "<pfad-zu-die-gedanken-sind-frei-30s-48k-stereo-pcm16.wav>" `
  -OutputDirectory $outDir
```

Zusätzlicher `understand`- & `extract`-Kontrolllauf auf *Sweet Dreams* (mit frischem Output-Ordner):
- Gleicher Aufruf gegen `sweet-dreams__30s__48k-stereo-pcm16.wav` mit gezielter Mini-Cases-JSON (`understand` + `extract` vocals mit `shift: 1` und ohne `keyscale`/`timesignature`).

---

## 5. Abnahme- & Hörtest-Checkliste (was ins Rückmelde-Protokoll gehört)

Bitte technische Verifikation und menschlichen Hörtest strikt trennen:

- [x] **MSVC CPU (`build.ps1 -Profile CPU`)**: Lokal ausgeführt; Exit 0, 11/11 CTests und Package-Consumer 1/1 bestanden.
- [x] **MSVC CUDA (`build.ps1 -Profile CUDA`)**: Lokal ausgeführt; Exit 0, 11/11 CTests und Package-Consumer 1/1 bestanden.
- [x] **`text2music` (`thinking=true`) Log-Check**: Saubere YAML-Leerzeichen und `duration: 10` wurden im Post-FSM-Lauf erzeugt.
- [x] **`understand` Log-Check** (*Die Gedanken sind frei* & *Sweet Dreams*): Neue RESULT-Zeilen enthalten kein `zxx`; das Sweet-Dreams-Ergebnis ist semantisch zur Fixture abzugleichen.
- [ ] **`extract` Check** (*Die Gedanken sind frei* & *Sweet Dreams* mit `N/A` + `shift=1`): Technisches Ergebnis (Dauer, Peak, RMS, Intro-RMS 0–15 s) + separates **menschliches Hörurteil** durch den Nutzer.
- [ ] **`cover-nofsq` Log-Check**: Bei `cover_noise_strength > 0` erscheint `recalculated_cover_steps=X/Y` klar im `[Init-Noise]`-Log.

### 5.1 Technische Auszüge des Post-FSM-Laufs

**CUDA-Status**

```text
nvcc: CUDA 13.3.73
.\build.ps1 -Profile CUDA: exit=0
CTest: 100% tests passed, 0 tests failed out of 11
Package-Consumer: 100% tests passed, 0 tests failed out of 1
Build finished [exit=0]
```

**Text2Music `[fill Batch0]`**

```text
[LM-Phase1 Batch0] seed=20261222, 109 tokens
[fill Batch0] seed=20261222:
<think>
bpm: 81
...
duration: 10
keyscale: D major
language: unknown
timesignature: 2
</think>
```

**Understand RESULT-Zeilen**

Die Gedanken sind frei:

```text
RESULT {"status":"passed","technical_status":"passed","quality_status":"not_assessed","case_id":"understand__source-audio","operation":"understand","duration_seconds":30.000,"bpm":115,"keyscale":"D minor","timesignature":"3","vocal_language":"unknown","lyrics":"[Instrumental]",...,"audio_codes_count":150,...}
```

Sweet Dreams-Fixture:

```text
RESULT {"status":"passed","technical_status":"passed","quality_status":"not_assessed","case_id":"understand__source-audio","operation":"understand","duration_seconds":30.000,"bpm":125,"keyscale":"D major","timesignature":"4","vocal_language":"en",...,"audio_codes_count":150,...}
```

Die beiden Zeilen enthalten kein `zxx`. Das Sweet-Dreams-RESULT muss wegen
der möglicherweise nicht belastbaren Fixture-/Ausschnittszuordnung getrennt
von einer bestätigten Sweet-Dreams-Erkennung bewertet werden.

### Noch offene Abnahmesicht

- [ ] **`extract` Check** (*Die Gedanken sind frei* & *Sweet Dreams* mit `N/A` + `shift=1`): Technisches Ergebnis (Dauer, Peak, RMS, Intro-RMS 0–15 s) + separates **menschliches Hörurteil** durch den Nutzer.
- [ ] **`cover-nofsq` Log-Check**: Bei `cover_noise_strength > 0` erscheint `recalculated_cover_steps=X/Y` klar im `[Init-Noise]`-Log.

## 6. Menschliche Hörbefunde des lokalen Post-FSM-Laufs

Diese Punkte sind Nutzerhörbefunde und keine technische Messung oder
Qualitätsfreigabe.

- **Extract Die Gedanken sind frei:** Laut bekanntem Quellintro passt die
  Ruhe bis ungefähr 5 s zur instrumentalfreien/ruhigen Anfangsphase; daraus
  wird kein automatischer Filtererfolg abgeleitet. Bei den Stimmen sind
  weiterhin leichte Artefakte und Musikanteile hörbar.
- **Extract Sweet Dreams-Fixture:** Die Stimme wird als soweit gut erkannt
  wahrgenommen, aber weiterhin hörbare Begleitmusik oder andere Musikanteile
  bleiben um die Stimme. Die Fixture ist zudem semantisch zu prüfen; das
  Understand-Ergebnis war nicht ausreichend belastbar als Sweet-Dreams-Abgleich.
- **Cover-NFSQ Die Gedanken sind frei:** Klingt dem Source-Output vergleichbar,
  einschließlich Melodie und Lyrics, ungefähr so, wie ein menschlicher
  Vergleich beurteilen kann.
- **Text2Music 10 s:** Als Instrumental gehört; 9 s waren wahrnehmbar, keine
  offensichtliche Beziehung zum Source-Dateivergleich wurde gehört. Im Rahmen
  eines kurzen Instrumentaltests wurde die Qualität nicht als auffällig
  unbrauchbar wahrgenommen.

Für externe KI: Diese Befunde sind als Hinweise auf
Quell-/Begleitmusik-Leak, Extract-Artefakte und Cover-Quellähnlichkeit zu
verwenden. Keine Aussage „behoben“ oder „qualifiziert“ ableiten, bevor mehrere
Quellen, Seeds und objektive sowie subjektive Vergleiche vorliegen.

### Offene Punkte nach erfolgreicher lokaler Verifikation
1. Falls alles grün ist und der menschliche Hörtest passt: temporäre Übergabedateien unter `public/` vor dem finalen Release-Tag bereinigen (nicht als Code-Release-Artefakt ausliefern).
2. Falls ein MSVC-Fehler, CUDA-Problem oder unerwarteter `understand`/`text2music`-Output auftritt: exaktes Build-/Case-Log + `*.stdout.log` + `*.stderr.log` zurückgeben.
