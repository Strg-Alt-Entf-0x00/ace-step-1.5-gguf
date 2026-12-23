# Übergabe an externe KI — Projektleitung ACE-Step 1.5

## Rolle

Du arbeitest als technische Assistentin bzw. als technischer Assistent unter
meiner Projektleitung. Liefere keine ungeprüften Qualitätsurteile und behandle
„Test bestanden“ nicht als „Musikqualität gut“.

## Was aktuell lokal verifiziert wurde

Am 2026-12-23 wurde in diesem Repository geprüft:

- Der CPU-Profil-Build war erfolgreich.
- Die Projekt-CTests meldeten 11/11 bestanden.
- Der Consumer-Test des installierten Pakets meldete 1/1 bestanden.
- Das E2E-Profil wurde erfolgreich gebaut.
- Die gestarteten priorisierten Modell-Cases lieferten technisch gültige
  Ausgaben:
  - understand
  - Base Text2Music, 50 Steps
  - Turbo Cover
  - Turbo Cover ohne FSQ
- Diese Reports dürfen als technische Smoke-/Integrationsprüfung gelesen
  werden, nicht als Hörqualitätsbewertung.
- Der gezielte Understand-Report enthält `vocal_language=unknown` und
  `[Instrumental]`. Das ist mit dem vorliegenden Fixture-/Case-Befund
  abzugleichen und weder als Beweis noch als Widerlegung der Understand-Fix
  Analyse zu verwenden.

Die genaue Build-/Testausgabe liegt in `.logs/`; E2E-Ausgaben liegen unter
`.data/e2e-runs/`.

## UTF-8-/Runner-Befund

Der Matrix-Runner hat echte Umlaute beim Lesen von UTF-8-JSON auf Windows
teilweise falsch dekodiert. Der aktuelle Runner liest die Case-Dateien nun
explizit als UTF-8. Dieser Fix ist für deutschen Lyric-/Unicode-Content
relevant und muss für andere Encodings nicht als universelle Sprachunterstützung
interpretiert werden.

## Menschliche Hörbefunde (nicht aus Reports ableiten)

### Neue Lyrics bei Cover-No-FSQ

In einem kontrollierten 30-s-Anke-Diagnostiklauf wurden derselbe Lyrictext,
dasselbe Modell, dieselbe Quelle, derselbe Seed und dieselbe Caption verwendet;
nur `audio_cover_strength` wurde variiert.

- Stärke `1.0`: Originallyric dominiert; neuer Lyric wird nicht realisiert.
- Stärke `0.95`: Originaltext nahezu vollständig vorhanden; einzelne Wörter
  werden anders ausgesprochen. Musik minimal verändert.
- Stärke `0.90`: Effekt stärker als bei 0.95, Ergebnis aber weiterhin
  Original-nah.
- Stärke `0.75` und `0.70`: Mix aus altem und neuem Text; Verständlichkeit
  wird als schlecht beschrieben.
- Stärke `0.65`: neuer Anke-Text dominiert, Sing-/Phrasierung wirkt aber
  instabil bzw. „eiert“.

Noch nicht als gelöstes Ergebnis behandeln: Der Übergangsbereich kann
seed-, quellen-, lyrics- und timingabhängig sein. Eine bessere Balance könnte
mit weiteren Seeds und kürzeren, natürlichen Lyric-Phrasen gesucht werden.

### Zwei-Seeds-Hörbefund

Die Reproduktionsfälle mit den Seeds `20261230` und `20261232` wurden
menschlich eingeordnet:

- Anke `0.95`: Source-nah, Lyrics source-nah aber stellenweise anders,
  Musik minimal anders; beide Seeds ähnlich, aber unterschiedlich.
- Anke `0.90`: ähnlich Source-nah wie zuvor, schwer eindeutig beschreibbar,
  aber hörbare Seedunterschiede.
- Anke `0.75`: durcheinander/mixed Gesang in beiden Seeds.
- Anke `0.65`: Lyric wird zu Anke/dominanter neuer Text; Seedunterschiede
  vorhanden.
- natürliche Lyrics `0.90`: minimal Source-/Original-nah; hörbare
  Seedunterschiede.
- natürliche Lyrics `0.65`: neuer Text ist hörbar (z. B. „Sonne geht auf“);
  hörbare Seedunterschiede.

Diese Unterschiede sind als erwartbare generative Variation zu behandeln.
Für robuste Schlussfolgerungen sind Lyric-Verständlichkeit, Melodieähnlichkeit
und Stimmen-/Phrasierungsqualität getrennt über weitere Seeds zu bewerten.

### Vocal Extraction

Der gezielte `extract`-Lauf mit `acestep-v15-base-Q8_0.gguf`, Vocals und 50
Steps wurde technisch erfolgreich ausgeführt:

`.data/e2e-runs/extract-vocals-target-2026-12-23/`
`20261223T144421945Z/extract__base-q8_0__vocals__source-30s__steps-50__seed-20261229.wav`

Die menschliche Bewertung lautet „halbwegs gut funktioniert“. Die Quellaufnahme
wird als retro/kratzig wahrgenommen und wird möglicherweise als alter
Soldatenchor/Retro-/Historienkontext interpretiert. Artefakte können daher nicht
ohne Vergleich mit einer sauberen modernen Aufnahme sicher der Extraction
zugerechnet werden.

Das Projekt warnte für Turbo-Stem-Ausgaben, dass sie inkohärent sein können;
für diesen Lauf wurde Base verwendet.

### Vor Übergabe ausgeführte Ergänzungen

- Sweet-Dreams wurde in eine 30-s, 48-kHz, Stereo-PCM16-Kontrollfixture
  konvertiert und für Vocal-Extraction mit Base-50-Step getestet.
- Ein 12-Fall-Reproduktions-Sweep für Cover-NFSQ wurde ausgeführt: zwei Seeds
  für Anke-Stärken 0.95/0.90/0.75/0.65 und natürliche Lyrictests bei
  0.90/0.65.
- Alle Ergänzungsläufe waren technisch erfolgreich und haben
  `quality_status=not_assessed`.
- Die Dateien liegen unter `.data/e2e-runs/extract-control-sweet-dreams-2026-12-23/`
  und `.data/e2e-runs/anke-prehandoff-repro-2026-12-23/`.
- Menschlicher Befund zur Sweet-Dreams-Control-Extraction:
  `.data/e2e-runs/extract-control-sweet-dreams-2026-12-23/`
  `20261223T152003996Z/extract-control-sweet-dreams-vocals.wav`
  enthält hörbar noch relativ viel Hintergrundmusik, Geräuschanteile und/oder
  Begleitanteile. Die aktuelle Separation erfüllt das Projektziel
  „maximal präzise, sauber und perfekt“ noch nicht. Keine perfekte oder
  state-of-the-art-Qualität zusagen oder behaupten, bevor sie durch Vergleich,
  objektive Messung und menschliche Prüfung belegt ist.
- Es ist kein lokaler CUDA-Build vorhanden. CUDA-/FlashAttention-/Batched-CFG-
  Aussagen bleiben deshalb offen bzw. müssen in einer CUDA-konfigurierten
  Umgebung geprüft werden.

## Spezifische Optimierungsanforderung an externe KI

Für Vocal/Stem-Separation wird das Ziel ausdrücklich „maximal präzise, sauber
und perfekt“ formuliert. Das ist ein Zielbild, keine Behauptung über aktuelle
Fähigkeiten oder garantierte Erreichbarkeit.

- Analysiere zuerst die bestehende `extract`-Implementierung, Modellgrenzen und
  bekannte Qualitätseinschränkungen (insbesondere Turbo-Stem-Warnungen).
- Prüfe mögliche technische Verbesserungswege, z. B.:
  - stärkere oder robustere Source-Separation,
  - post-processing/Denoising/De-bleed,
  - alternative Base-/SFT-Stem-Workflows,
  - Vergleich mit etablierten Separation-Modellen/-Pipelines, falls technisch
    und lizenz-/ressourcenseitig sinnvoll,
  - bessere Track-Auswahl und Parametermatrix,
  - reine Instrumental-/Vocal-Pfade statt generativer Rekonstruktion.
- Keine Lösung nur aus der Behauptung „state of the art“ ableiten. Liefere
  Lizenzen, Laufzeit-, VRAM-/CPU-Anforderungen, Modellverfügbarkeit und
  Integrationsaufwand.
- Für jede vorgeschlagene Optimierung: minimalen Test, Kontrollaufnahme,
  Referenzvergleich, technische Messwerte und menschliche Hörkriterien nennen.
- Mindestens kontrollieren: Vocal-Übertragungsfehler, Begleitmusik-Leak,
  Geräusche/Artefakte, Vocal-Phasing, Dauer, Sample-Rate und Kanalintegrität.
- Die Sweet-Dreams-Control-Datei und die bestehende Retro-Fixture müssen gegen
  mehrere Quellen verglichen werden, bevor eine Änderung als verbessert gilt.

## Noch offene/zu prüfende Punkte

1. Den Cover-Strength-Übergang mit mehreren Seeds, kürzeren natürlichen Lyrics
   und 0.95/0.90/0.75/0.70/0.65 reproduzieren.
2. Prüfen, ob der Lyric-Encoder bei Stärke 1.0 überhaupt einen sinnvollen neuen
   Text-Pfad erhält oder ob Audio-/Source-Context ihn überlagert.
3. Melodieerhalt, Lyric-Verständlichkeit und Stimmenstabilität separat bewerten;
   nicht mit einer einzigen Gesamtnote vermischen.
4. Vocal-Extraction auf mehrere Quelltypen vergleichen, insbesondere moderne
   clean Vocals, Retroaufnahme und Instrumental/Leak. Base statt Turbo beibehalten.
5. Understand-Ausgabe auf deutsche Sprache, BPM, Caption und Lyrics prüfen.
6. Base 50-Step Text2Music auf Rauschen, Brummen und Artefakte prüfen.
7. Erst nach nachvollziehbarem Befund CUDA-, FlashAttention-,
   Batched-CFG- und Quantisierungs-A/Bs planen.

## Erwartete Arbeitsweise

- Suche zuerst die relevante bestehende Implementierung, Tests und Reports.
- Schreibe keine Änderungen ohne klaren Befund und begründetes Ziel.
- Nutze vorhandene Runner statt eigene, wenn sie denselben Pfad abdecken.
- Änderungen sollen klein, testbar und rückverfolgbar sein.
- Nenne Unsicherheiten explizit; erfinde keine fehlenden Messwerte.
- Für Audioqualität: beschreibe erwartete Probe, Kriterien und Resultat; höre
  ohne menschliche Hörprobe nicht vorgeben, dass etwas „gut klingt“.

## Hinweise zu der bisherigen externen Analyse

Die vorherige externe Analyse nennt u. a. DCW auf Non-Turbo-Modellen,
ResidualFSQ-Soft-Clamp, MetadataFSM/Promptformat, CFG-Intervalle,
Q8_0-Konverterverhalten und Matrix-Konfigurationen. Diese Punkte sind keine
automatische Freigabe für Änderungen:

- prüfe zunächst den aktuellen Quellstand und vorhandene Tests,
- bestätige Behauptungen gegen Code und Referenzdaten,
- unterscheide bewiesene Unit-Eigenschaften von unbewiesener Hörqualität,
- prüfe CUDA-spezifische Aussagen nur mit einem kontrollierten Lauf.

## Konkrete nächste technische Aufgabe

1. Prüfen, ob alle priorisierten E2E-Cases abgeschlossen und Reports vorhanden
   sind.
2. Case-Reports auf technische Statuswerte, Fehler, Modell-Pfade, Dauer und
   Output-Metriken auswerten.
3. Cover-Strength-Übergang und Lyric-Dominanz als Ursache analysieren; keine
   „1.0 fix“- oder „Lyric-Encoder kaputt“-Behauptung ohne isolierten Test.
4. Extract-Artefakte und Source-Artefakte mit einer zusätzlichen
   Kontrollaufnahme trennen.
5. Eine kurze Ergebnisliste erstellen: bestätigt, offen, blockiert.
6. Keine „Qualität“-Statuswerte aus technischen WAV-Metriken ableiten.
7. Wenn die nächste Änderung vorgeschlagen wird, dafür betroffene Dateien,
   Risikobewertung, minimalen Test und Rollback/Reviewpunkt nennen.

## Abgrenzung

ACE-Step 1.5 ist als generatives Diffusionsmodell zu behandeln, nicht als
verlustfreier 1:1-Audio-/Voice-Cloner. Lyrics und Referenzaudio können
Ergebnisse steuern, garantieren aber keine identische Stimme oder keinen
identischen Mix.
