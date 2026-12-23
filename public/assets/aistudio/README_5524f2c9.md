# ACE-Step 1.5: Projekt- und Validierungsnotizen

## Zweck

Dieser Ordner dokumentiert den aktuellen Validierungsstand und die Übergabe an
eine externe KI. Er ersetzt keine Hörprüfung: technische Reports prüfen
PCM-Ausgabe und Laufzeit, nicht musikalische Qualität.

## Aktueller Verifikationsstand

- `build.ps1 -Profile CPU` wurde erfolgreich ausgeführt.
- Projekt-CTests: **11/11 bestanden**.
- Installierter-Paket-Consumer-Test: **1/1 bestanden**.
- E2E-Profil wurde erfolgreich konfiguriert und gebaut.
- E2E-Cases wurden mit der vorhandenen lokalen 30-s-PCM16-Fixture gestartet.
- Bis zum aktuellen Zwischenstand liefen:
  - `understand__source-audio`: technisch bestanden
  - `text2music__base-q8_0__10s__steps-50__seed-20261224`: technisch bestanden
  - `cover__turbo-q8_0__source-30s__steps-8__seed-20261225`: technisch bestanden
  - `cover-nofsq__turbo-q8_0__source-30s__steps-8__seed-20261226`: technisch bestanden
- Alle vier priorisierten Cases melden `quality_status=not_assessed`.
- Im lokalen Understand-Report wurde `vocal_language=unknown` und
  `[Instrumental]` ausgegeben; dies ist ein Befund für gezielte Nachprüfung,
  kein abschließendes Urteil über die vorherige Understand-Fix-Analyse.
- Die musikalische Qualität ist noch **nicht bewertet**.

Der vollständige gezielte Suite-Report liegt unter
`.data/e2e-runs/targeted-2026-12-23/20261223T131709649Z/suite-report.json`.

## Hörbefunde zum Cover-Stärke-Sweep

Für die No-FSQ-Anke-Diagnose wurde dieselbe 30-s-Fixture, dasselbe Modell,
derselbe Seed und derselbe neue Lyrictext verwendet. Die menschliche Hörprobe
ergab folgendes qualitatives Muster:

- `audio_cover_strength=1.0`: neuer Lyric wird nicht realisiert; Originallyric
  dominiert.
- `0.95`: Der Originaltext ist fast vollständig enthalten; einzelne Wörter
  werden etwas anders ausgesprochen. Die Musik verändert sich minimal.
- `0.90`: Der Effekt ist stärker, der Output bleibt aber noch Original-nah.
- `0.75` und `0.70`: hörbarer Mix aus alt und neu; die Verständlichkeit ist
  deutlich schlecht.
- `0.65`: neuer Lyric-Anke-Text dominiert, aber wirkt instabil bzw. „eiert“.

Dies ist eine menschliche Hörklassifikation, keine technische/automatische
Messung. Die Cases sind technisch erfolgreich und müssen nicht als identische
Laut-/Vokalqualitätspunkte interpretiert werden.

### Zwei-Seeds-Reproduktionsbefund

Für die Anke-Sweep-Cases wurden zwei Seeds (`20261230`, `20261232`) gehört:

- Stärke `0.95`: Source-nah; Lyrics wirken source-nah, aber stellenweise
  etwas anders, Musik minimal verändert. Beide Seeds wurden als ähnlich,
  aber nicht identisch wahrgenommen.
- Stärke `0.90`: ungefähr wie zuvor, weiterhin Source-nah; Unterschiede
  zwischen den Seeds waren hörbar, aber schwer eindeutig einzuordnen.
- Stärke `0.75`: erneut durcheinander/mixed Gesang; beide Seeds werden als
  wechselnd bzw. schwer verständlich beschrieben.
- Stärke `0.65`: Ergebnis wird lyrisch zu Anke; beide Seeds unterscheiden sich,
  der neue Text ist aber dominant.

Für natürliche Lyrics:

- Stärke `0.90`: minimal Source-ähnlich bzw. vom Originallied beeinflusst;
  Unterschiede zwischen den Seeds waren vorhanden.
- Stärke `0.65`: neuer Text („Sonne geht auf“, etc.) ist hörbar; zwischen den
  Seeds gab es Unterschiede.

Seedabweichungen sind erwartbar und werden als solcher Befund dokumentiert,
nicht als Fehler. Für eine endgültige Stabilitätsbewertung sind mehrere
Wiederholungen und eine separate Klassifikation von Lyric-Verständlichkeit,
Melodieähnlichkeit und Stimmenqualität erforderlich.

## Hörbefund Vocal-Extraction

Die gezielte Base-Q8_0-Vocal-Extraction lief technisch erfolgreich. Die
Hörprobe wurde als „halbwegs gut funktioniert“ klassifiziert. Die Quelle soll
retro/kratzig wirken und eventuell aus einem historischen/Retro-Kontext
stammen; deshalb können Artefakte teilweise auch von der Quellaufnahme stammen.
Eine detaillierte Artefakt-/Leak-Prüfung bleibt nötig.

Die relevante technische Einstellung ist Base statt Turbo. Turbo-Stem-Ausgaben
werden im Code ausdrücklich als riskant bzw. inkohärent gewarnt.

## Ergänzende Vorab- und Kontrollläufe

- Sweet-Dreams-Extract-Kontrolle: technische 30-s-Vocal-Extraction mit
  `acestep-v15-base-Q8_0.gguf`, 50 Steps; Report und WAV unter
  `.data/e2e-runs/extract-control-sweet-dreams-2026-12-23/`.
- Menschlicher Befund zur Sweet-Dreams-Extraction: Die Vocals sind hörbar,
  aber noch deutlich Hintergrundmusik/Geräusche bzw. Begleitanteile enthalten.
  Die Extraktion ist daher noch nicht sauber genug für das Projektziel
  „maximal präzise, sauber und perfekt“. Dieses Urteil ist keine Behauptung
  über technische Separationsmetriken.
- Reproduktions-Sweep: 12 technische Cover-NFSQ-Fälle, jeweils zwei Seeds für
  die Anke-Kritikstärken 0.95/0.90/0.75/0.65 sowie natürliche Lyrictests bei
  0.90/0.65. Report und WAVs unter
  `.data/e2e-runs/anke-prehandoff-repro-2026-12-23/`.
- Alle Fälle melden technisch `passed`; `quality_status=not_assessed`.
- Kein CUDA-Build ist in `.builds/CUDA/Release` vorhanden. CUDA-, FlashAttention-
  und Batched-CFG-Hörprüfungen sind daher noch nicht lokal ausführbar.

## Wichtigste Regeln für weitere Arbeit

1. Keine Behauptung über Audioästhetik aus technischen Metrics ableiten.
2. Jede Änderung mit dem kleinsten passenden Testziel verifizieren.
3. Unit-/Regressionstests und reale Hörproben getrennt behandeln.
4. CUDA-/FlashAttention-/Batched-CFG-Fragen nur mit dokumentierten A/B-Läufen
   und gleicher Fixture, Seed, Dauer und Schrittzahl prüfen.
5. Vor Änderungen bestehende lokale Änderungen prüfen; der Arbeitsbaum war bei
   der Verifikation sauber.

## Übergabedokument

Siehe [Übergabe an externe KI](./external-ai-handoff.md).
