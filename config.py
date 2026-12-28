"""Alle Einstellungen an einer Stelle.

Wer einen Wert ändern will, ändert ihn nur hier. Die Werte passen zum Beta-Datensatz des Kurses
(Stand 11.12.2026: 26 Sessions, MetaMotionS, 50 Hz) und zur Projektpipeline (Abschnitte 4, 7 und 8).
"""

# --- Daten ----------------------------------------------------------------------------
DATEN_ORDNER = "data/raw_data"    # Ordner raw_data aus dem Kursordner hierher kopieren (wird nie committet)
DEMO_ORDNER = "data_demo"         # hierhin schreibt beispieldaten.py künstliche Daten
POSITIONEN = ["left_wrist", "right_wrist", "torso", "right_thigh"]   # welche Sensoren benutzt werden

# Zeiträume, in denen ein Sensor laut Messprotokoll unbrauchbar ist (Sekunden auf der Zeitachse
# der Label-Datei, Spalte start_s). Diese Stellen werden zu NaN, Fenster dort fallen weg.
UNGUELTIG = [
    ("20261117_P06_S06_SC01", "right_thigh", 650, 1000),  # abgefallen, danach verdreht wieder angelegt:
                                                          # ab 650 s bis zum Ende unbrauchbar (Messgruppe)
]

# --- Vorverarbeitung (Pipeline Abschnitt 4) -------------------------------------------
FS = 50              # gemeinsame Abtastrate in Hz
MAX_LUECKE_S = 0.1   # größere Lücken im Zeitstempel werden nicht überbrückt (werden NaN)
RAND_S = 2.0         # so viele Sekunden am Anfang und Ende jedes Segments abschneiden:
                     # Label-Grenzen und Sensor-Uhr weichen um bis zu 1-3 s voneinander ab

# --- Clips, Fenster, Split (Pipeline Abschnitte 7 und 8) ------------------------------
N_CLIPS = 3          # jedes Segment wird in 3 gleich lange Clips geteilt
FENSTER_S = 3.0      # Fensterlänge in Sekunden
SCHRITT_S = 1.5      # Schrittweite -> 50 % Überlappung
GAP_S = 3.0          # Mindestabstand Training/Test, mindestens eine Fensterlänge

# --- Experimente ----------------------------------------------------------------------
HAUPT_AKTIVITAET = "walking"
N_SEGMENT_FOLDS = 3  # jede Person hat mindestens 3 Gehstrecken -> 3 Folds
MODELLE = ["Mehrheit", "Entscheidungsbaum", "KNN", "SVM", "Random Forest"]
DREHWINKEL = range(0, 50, 5)   # E6: so weit werden die Sensoren im Test verdreht (0 bis 45 Grad)
N_DREHUNGEN = 10     # E6: so viele zufällige Richtungen pro Winkel
SEED = 42            # fester Zufallswert, damit jeder Lauf dieselben Zahlen liefert
ERGEBNIS_ORDNER = "ergebnisse"
