# Personenerkennung aus Bewegungsdaten

**PF 1.5 Digital Health: Data Science & AI Project · Hochschule Düsseldorf**
Team: _Name A_, _Name B_ (siehe [`CONTRIBUTIONS.md`](CONTRIBUTIONS.md))

**Forschungsfrage.** Lässt sich aus einem Gehen-Clip (vier MetaMotionS-Sensoren: beide Handgelenke,
Torso, rechter Oberschenkel) erkennen, welche der bekannten Personen des Kurs-Datensatzes geht? Und wie
viel davon ist wirklich die Person, wie viel nur die Wiedererkennung derselben Session oder desselben
Sensorsitzes?

Das ist die explorative Personenerkennung aus Abschnitt 7 der Projektpipeline des Kurses: eine
Machbarkeitsstudie mit pseudonymisierten IDs, kein Identitäts- oder Sicherheitssystem.

## Vorgehen

Der Code folgt Schritt für Schritt der Projektpipeline des Kurses.

| Schritt | Pipeline-Abschnitt | Datei |
|---|---|---|
| Session-Ordner finden, Labels lesen, Qualitätsbericht | 3 | `laden.py` |
| Aktivitäts-Segmente ausschneiden, alle Sensoren auf 50 Hz, Lücken bleiben Lücken | 4 | `laden.py` |
| Segment in 3 Clips, Clips in Fenster (3 s, 50 % Überlappung) | 8 | `fenster.py` |
| Segment-Split (Gehstrecken), Block-Split, Cross-Activity, Messtage, Gap 3 s, Leakage-Prüfung | 7, 8 | `fenster.py` |
| Merkmale: mean, std, min, max, rms, energie pro Achse und Betrag | 5 | `merkmale.py` |
| Modelle, Clip-Entscheidung, Macro-F1 (Mittelwert ± SD über Folds) | 5, 7 | `modelle.py` |
| Experimente E1 bis E6, Tabellen und Grafiken | 9 | `experimente.py` |
| UMAP-Karte der Fenster (Aktivitäten, Personen, Größe, aktive Tage) | – | `umap_karte.py` |

Alle Einstellungen (Positionen, Fensterlänge, Gap, Rand, Anzahl Clips …) stehen in [`config.py`](config.py).

## Schnellstart

```bash
git clone https://github.com/Tymauricee/personenerkennung-ax6
cd personenerkennung-ax6
pip install -r requirements.txt

python beispieldaten.py          # künstliche Sessions im Format des Kurs-Datensatzes
python experimente.py --demo     # alle Experimente auf den Testdaten, etwa 2 Minuten
python umap_karte.py --demo      # UMAP-Karten der Testdaten
pytest                           # automatische Prüfungen, u. a. kein Data Leakage
jupyter lab lernen.ipynb         # der ganze Weg Schritt für Schritt, mit Kontrollfragen
```

**Echte Daten:** den Ordner `raw_data` aus dem Kursordner nach `data/raw_data/` kopieren (ein Unterordner
pro Session, z. B. `20261117_P03_S03_SC01/`; `data/` wird nie committet) und `python experimente.py`
starten. Ergebnisse landen in `ergebnisse/echt/` und bleiben lokal. Erst `qualitaet.csv` und
`protokoll.txt` ansehen, dann die Ergebnisse. Für die UMAP-Karten nach Größe und aktiven Tagen liest
`umap_karte.py` zusätzlich `data/probanden.csv` (Spalten `person`, `groesse_cm`, `aktive_tage`; nur lokal).

## Daten

Beta-Datensatz des Kurses, Stand 11.12.2026: 26 Sessions von 23 Personen; drei Personen wurden an zwei
Tagen gemessen. Je etwa 10 bis 17 Minuten, MbientLab MetaMotionS
mit 50 Hz an linkem und rechtem Handgelenk, Torso und rechtem Oberschenkel. Jede Session folgt einem von
zwei Abläufen (SC01, SC02) mit 13 Aktivitäten; Gehen kommt mindestens dreimal vor. Jede dieser Gehstrecken
ist ein **Segment**; die Segmente sind die Grundlage unseres Splits.

## Experimente

| | Frage | Ergebnis |
|---|---|---|
| E1 | Welches Modell erkennt Personen beim Gehen am besten? Mehrheits-Baseline, Entscheidungsbaum, KNN, SVM, Random Forest | `e1_modelle.png`, `e1_confusion_rf.png`, `e1_pro_person_rf.csv` |
| E2 | Wie stark hängt das Ergebnis vom Split ab? Zufällige Fenster (falsch), Block ohne und mit Gap, Segment-Split, andere Aktivitäten → Gehen | `e2_splits.png` |
| E3 | Person oder Sensorsitz? Alle Merkmale, nur Achsen-Mittelwerte, nur Beträge | `e3_merkmale.png` |
| E4 | Welche Sensorposition verrät die Person am besten? | `e4_sensoren.png` |
| E5 | Erkennt das Modell eine Person an einem anderen Tag wieder? Wer zwei Sessions hat, wird mit der einen trainiert und mit der anderen getestet | `e5_neuer_messtag.csv`, `e5_pro_person.csv`, `e5_zurueckgedreht.csv` |
| E6 | Dreh-Test: Gleicher Gang, aber die Sensoren sitzen im Test anders. Was bleibt übrig? | `e6_dreh_test.png` |

Ein Beispiellauf auf den künstlichen Daten liegt in [`ergebnisse/demo/`](ergebnisse/demo/).
**Diese Zahlen sagen nichts über echte Personenerkennung**, sie zeigen nur, dass der Code läuft.

## Erste Ergebnisse (Beta-Datensatz, Stand 11.12.2026, 22 Personen)

- Innerhalb einer Session werden Personen beim Gehen sehr gut erkannt: Macro-F1 pro Clip 0,94 mit dem
  Random Forest und dem Segment-Split (E1).
- Fast so gut geht es nur mit den Achsen-Mittelwerten (0,89), also mit Sensorsitz und Haltung; mit den
  drehungsunabhängigen Beträgen sind es 0,65 (E3).
- Trainiert man auf anderen Aktivitäten, wird die Person beim Gehen kaum wiedererkannt (0,20, E2).
- **Dreh-Test (E6):** Verdreht man die Sensoren im Test am Computer um 20°, fällt das Ergebnis von 0,94 auf
  0,37, obwohl der Gang exakt derselbe ist. Mit den Beträgen bleibt es bei 0,65. Das Modell achtet also
  stark auf den Sensorsitz.
- An einem anderen Tag (E5, zwei Personen, 39 Clips, alle vier Sensoren) erkennt das Modell 79 % der Clips,
  am selben Tag 94 %. Eine Person wird in beide Richtungen erkannt, die andere nur in eine: Ihr
  Oberschenkelsensor saß an den beiden Tagen rund 75° verschieden. Mit zwei Personen ist das nur ein erster
  Hinweis.
- **UMAP-Karte:** Aktivitäten bilden klare Gruppen; von den 15 ähnlichsten Fenstern anderer Personen zeigen
  97 % dieselbe Aktivität. Beim Gehen bildet fast jede Person eine eigene Insel. Ein Verlauf nach Größe ist
  nicht gesichert (19 Personen, p = 0,16), nach aktiven Tagen pro Woche gibt es keinen (17 Personen).

## Wichtigste Einschränkung: das Session-Risiko

Fast jede Person wurde nur in einer Session gemessen, die Sensoren also nur einmal angelegt. Training und Test
stammen aus verschiedenen Gehstrecken derselben Session. Ein Modell kann Personen dann auch am Sensorsitz
unterscheiden statt am Gang (Pipeline, Abschnitt 7). Drei Kontrollen machen das sichtbar:

- **Cross-Activity (E2, E3):** Training auf anderen Aktivitäten, Test auf Gehen. Andere Bewegung, aber
  derselbe Tag und derselbe Sensorsitz.
- **Lage-Test (E3):** Die Mittelwerte der Achsen hängen vor allem davon ab, wie der Sensor gedreht sitzt.
  Erkennt ein Modell die Personen schon damit, ist der Sensorsitz eine Abkürzung. Die Beträge
  (|a| = Wurzel aus x² + y² + z²) hängen dagegen nicht von der Drehung ab.
- **Dreh-Test (E6):** Im Test wird jeder Sensor am Computer um einen festen Winkel in eine zufällige Richtung
  gedreht, so als hätte man ihn neu angelegt. Es ändert sich nur der Sitz, nicht der Gang.

Echte Personenerkennung über Tage hinweg lässt sich nur mit einer zweiten Session derselben Personen an
einem anderen Tag prüfen. Das macht E5; mit zwei bis drei Personen reicht es aber noch nicht für eine
belastbare Aussage.

## Datenschutz

> **Dieses Repository ist öffentlich.** Niemals Messdaten, Label-Dateien, das Messprotokoll, Ergebnisse
> pro Person oder trainierte Modelle committen. `data/`, `ergebnisse/echt/` und Modelldateien stehen
> deshalb in der `.gitignore`. Das Notebook nach einem Lauf mit echten Daten nur ohne Ausgaben committen.

Gangdaten können biometrische Daten sein (DSGVO Art. 4 Nr. 14, bei Verarbeitung zur eindeutigen
Identifizierung Art. 9). Deshalb: nur pseudonymisierte IDs, Personenerkennung nur im Rahmen von
Projektfreigabe und Einwilligung (Pipeline, Abschnitt 10).

## Projektstruktur

```
config.py            alle Einstellungen
laden.py             Sessions finden, Labels und Sensoren lesen, Segmente ausschneiden, Qualitätsbericht
fenster.py           Clips, Fenster, Segment-Split, Block-Split, Cross-Activity, Messtage, Leakage-Prüfung
merkmale.py          Merkmale pro Fenster
modelle.py           Modelle, Clip-Entscheidung, Bewertung
experimente.py       E1 bis E6
umap_karte.py        UMAP-Karten der Fenster
beispieldaten.py     künstliche Sessions im Format des Kurs-Datensatzes
lernen.ipynb         Lernpfad mit Kontrollfragen
tests/               automatische Prüfungen (laufen bei jedem Push auf GitHub)
docs/FACHGESPRAECH.md   typische Fragen im Fachgespräch mit Kernpunkten und Code-Stellen
ergebnisse/demo/     Beispiellauf auf künstlichen Daten
```

## Entstehung und KI-Nutzung

Der Code wurde mit Unterstützung des KI-Assistenten Claude (Anthropic) erstellt. Commits mit
KI-Beteiligung sind in der Git-Historie mit „Co-Authored-By: Claude“ gekennzeichnet. Eine erste,
deutlich umfangreichere Fassung liegt im Branch `archiv/framework-v1`. Die aktuelle Fassung ist auf
die Methoden der Projektpipeline reduziert und liest das Format des Beta-Datensatzes.

_TODO Team: nach Rücksprache mit der Prüferin bzw. dem Prüfer ergänzen, in der dort gewünschten Form:
wofür ihr KI genutzt habt und was ihr selbst gemacht, geprüft und entschieden habt._
