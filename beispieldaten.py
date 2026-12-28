"""Erzeugt künstliche Sessions im Format des Kurs-Datensatzes (ein Ordner pro Session).

Damit läuft der Code ohne echte Daten (die dürfen nicht ins öffentliche Repo), und die Tests
haben etwas zum Prüfen. Die Ergebnisse auf diesen Daten sagen NICHTS darüber, wie gut
Personenerkennung wirklich klappt.

    python beispieldaten.py                 15 Personen nach config.DEMO_ORDNER
    python beispieldaten.py --personen 25

Jede künstliche Person hat ein eigenes Schritttempo, eine eigene Bewegungsform und in ihrer
Session eine eigene Lage jedes Sensors (wie er am Körper sitzt). Eingebaut sind zwei typische
Datenprobleme aus den echten Daten: eine Datenlücke (P02, left_wrist) und ein Sensor, dessen
Akku nach 60 s leer ist (P03, right_wrist).
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

import config

ABLAUF = [  # Szenario SC01: (Aktivität, Dauer in s); SC02 läuft in umgekehrter Reihenfolge
    ("walking", 40), ("sitting", 15), ("walking", 30), ("stairs_up", 8), ("stairs_down", 8),
    ("walking", 30), ("jumping_jacks", 25), ("squats", 25), ("running", 25), ("walking", 25),
]
BEWEGUNG = {  # Tempo relativ zum Gehen, Stärke der Bewegung
    "walking": (1.0, 1.0), "stairs_up": (0.85, 1.2), "stairs_down": (0.9, 1.1),
    "running": (1.5, 2.2), "jumping_jacks": (0.75, 1.8), "squats": (0.3, 0.8),
    "sitting": (0.0, 0.0), "uebergang": (0.7, 0.4),
}
SENSOR_IDS = {"left_wrist": "SENSOR02", "right_wrist": "SENSOR03", "torso": "SENSOR12",
              "right_thigh": "SENSOR06"}
FS_FEIN = 100             # Signale werden fein berechnet und dann von jedem Sensor abgetastet
START = 1794915000        # 17.11.2026, 13:30 Uhr (Unix-Sekunden)
UEBERGANG_S = 5           # ungelabelte Pause zwischen zwei Aktivitäten
LIEGEN_S = 10             # vor und nach dem Sync-Flip liegen die Sensoren still auf dem Tisch


def ortszeit(unix):
    """Unix-Sekunden -> deutsche Ortszeit als Text, wie in den echten Label-Dateien."""
    zeit = pd.Timestamp(unix, unit="s", tz="UTC").tz_convert("Europe/Berlin")
    return zeit.strftime("%Y-%m-%dT%H:%M:%S.%f")


def ablauf_der_session(szenario):
    """Liste von Abschnitten (art, dauer_s, label): Sync-Flip, Aktivitäten, Sync-Flip."""
    flip = [("oben", LIEGEN_S, None), ("flip", 1, "sync_flip"), ("unten", LIEGEN_S, None),
            ("zurueck", 1, "sync_flip_back"), ("uebergang", 15, None)]   # danach Sensoren anlegen
    aktivitaeten = ABLAUF if szenario == "SC01" else ABLAUF[::-1]
    mitte = []
    for name, dauer in aktivitaeten:
        mitte += [(name, dauer, name), ("uebergang", UEBERGANG_S, None)]
    return flip + mitte + [("uebergang", 10, None)] + flip[:4]


def liegend(n, winkel_beginn, winkel_ende, rng):
    """Sensor liegt auf dem Tisch und wird um die x-Achse gedreht (0 = oben, pi = unten)."""
    winkel = np.linspace(winkel_beginn, winkel_ende, n)
    acc = np.column_stack([np.zeros(n), np.sin(winkel), np.cos(winkel)]) + rng.normal(0, 0.003, (n, 3))
    drehrate = np.gradient(winkel) * FS_FEIN * 180 / np.pi
    gyr = np.column_stack([drehrate, np.zeros(n), np.zeros(n)]) + rng.normal(0, 0.3, (n, 3))
    return acc, gyr


def erzeuge_session(ordner, nr, szenario, rng, haltung):
    person, session = f"P{nr:02d}", f"S{nr:02d}"
    trial_id = f"20261117_{person}_{session}_{szenario}"
    ziel = Path(ordner) / trial_id
    ziel.mkdir(parents=True)
    beginn = START + nr * 1800

    # Eigenschaften der Person und der Sensorlage in dieser Session
    tempo = rng.uniform(1.75, 1.95)                    # Schritte pro Sekunde
    form = rng.uniform(0.4, 1.0, size=3)               # Anteil der 1., 2. und 3. Oberwelle
    kraft = rng.uniform(0.85, 1.15)                    # wie kräftig sich die Person bewegt
    lage = {p: Rotation.from_rotvec(rng.normal(0, 0.1, 3)) for p in config.POSITIONEN}

    abschnitte = ablauf_der_session(szenario)
    n = sum(dauer for _, dauer, _ in abschnitte) * FS_FEIN
    t = np.arange(n) / FS_FEIN
    # Rhythmus und Kraft schwanken langsam (alle Sensoren gemeinsam): benachbarte Fenster ähneln sich
    tempo_t, staerke_t = np.zeros(n), np.zeros(n)
    i = 0
    for art, dauer, _ in abschnitte:
        faktor, staerke = BEWEGUNG.get(art, (0.0, 0.0))
        tempo_t[i:i + dauer * FS_FEIN], staerke_t[i:i + dauer * FS_FEIN] = tempo * faktor, staerke
        i += dauer * FS_FEIN
    schwankung = 1 + 0.04 * np.sin(2 * np.pi * t / rng.uniform(20, 40))
    phase = 2 * np.pi * np.cumsum(tempo_t * schwankung) / FS_FEIN + np.cumsum(rng.normal(0, 0.03, n))
    intensitaet = kraft * staerke_t * (1 + 0.15 * np.sin(2 * np.pi * t / rng.uniform(20, 40)))

    labels, zeile = [], 0
    label_versatz = rng.uniform(-0.8, 0.8)             # Uhr der Label-App geht etwas anders
    referenz = beginn + 1.0                            # Start der Label-App
    for art, dauer, label in abschnitte:
        if label in ("sync_flip", "sync_flip_back"):
            labels.append((label, "event", zeile / FS_FEIN, None))
        elif label is not None:
            labels.append((label, "activity", zeile / FS_FEIN, zeile / FS_FEIN + dauer))
            if label == "sitting":
                labels += [("sit_down", "event", zeile / FS_FEIN, None),
                           ("stand_up", "event", zeile / FS_FEIN + dauer, None)]
        zeile += dauer * FS_FEIN

    stop = {"trial_id": trial_id, "participant": person, "sensor_ids": SENSOR_IDS,
            "start_time_pc_unix_s": {}, "stop_time_pc_unix_s": {}}
    for k, pos in enumerate(config.POSITIONEN):
        bewegung = sum(form[h] * np.sin((h + 1) * phase + k) for h in range(3))
        acc = np.column_stack([0.35 * bewegung, 0.25 * np.cos(phase + k), 0.6 * bewegung]) * intensitaet[:, None]
        gyr = np.column_stack([60 * np.cos(phase + k), 40 * np.sin(2 * phase + k), 25 * bewegung]) * intensitaet[:, None]
        acc[:, 2] += 1.0                               # Schwerkraft: 1 g nach oben
        i = 0
        for art, dauer, _ in abschnitte:
            block = slice(i, i + dauer * FS_FEIN)
            if art in ("oben", "unten", "flip", "zurueck"):            # Sensoren liegen auf dem Tisch
                winkel = {"oben": (0, 0), "unten": (np.pi, np.pi), "flip": (0, np.pi), "zurueck": (np.pi, 0)}[art]
                acc[block], gyr[block] = liegend(dauer * FS_FEIN, *winkel, rng)
            else:                                                       # Sensoren sitzen am Körper
                drehung = lage[pos] * haltung[(art, pos)]
                acc[block] = drehung.apply(acc[block]) + rng.normal(0, 0.08, (dauer * FS_FEIN, 3))
                gyr[block] = drehung.apply(gyr[block]) + rng.normal(0, 5, (dauer * FS_FEIN, 3))
            i += dauer * FS_FEIN

        # Jeder Sensor tastet mit leicht anderer Rate ab (wie bei den echten Geräten)
        fs = rng.uniform(49.6, 50.4)
        start = rng.uniform(0.05, 0.45)
        zeit = np.arange(start, t[-1], 1 / fs)
        if (person, pos) == ("P03", "right_wrist"):
            zeit = zeit[zeit < 60]                                       # Akku leer nach 60 s
        stop["start_time_pc_unix_s"][pos] = beginn
        stop["stop_time_pc_unix_s"][pos] = beginn + t[-1]
        for art, werte, spalten in [("acc", acc, ["acc_x_g", "acc_y_g", "acc_z_g"]),
                                    ("gyro", gyr, ["gyro_x_dps", "gyro_y_dps", "gyro_z_dps"])]:
            tabelle = pd.DataFrame({"epoch_ms": np.round((beginn + zeit) * 1000).astype(np.int64)})
            for j, spalte in enumerate(spalten):
                tabelle[spalte] = np.round(np.interp(zeit, t, werte[:, j]), 6)
            if (person, pos) == ("P02", "left_wrist"):                  # 1,5 s Datenlücke
                tabelle = tabelle[(zeit < 120) | (zeit > 121.5)]
            tabelle.to_csv(ziel / f"{trial_id}_{pos}_{art}.csv", index=False)

    zeilen = []
    for label, typ, von, bis in labels:
        uhr_von = beginn + von + label_versatz
        uhr_bis = None if bis is None else beginn + bis + label_versatz
        zeilen.append({"trial_id": trial_id, "subject": person, "label": label, "type": typ,
                       "start_s": round(uhr_von - referenz, 3),
                       "end_s": None if bis is None else round(uhr_bis - referenz, 3),
                       "duration_s": None if bis is None else round(bis - von, 3),
                       "start_time": ortszeit(uhr_von),
                       "end_time": None if bis is None else ortszeit(uhr_bis)})
    pd.DataFrame(zeilen).to_csv(ziel / f"{trial_id}_labels.csv", index=False)
    (ziel / f"{trial_id}_stop_times.json").write_text(json.dumps(stop, indent=2))


def erzeuge(ordner, n_personen=15, seed=config.SEED):
    ordner = Path(ordner)
    if ordner.exists():
        shutil.rmtree(ordner)                          # alte Beispieldaten löschen
    rng = np.random.default_rng(seed)
    # Körperhaltung je Aktivität und Sensor: für alle Personen gleich
    arten = list(BEWEGUNG)
    haltung = {(a, p): Rotation.from_rotvec(np.random.default_rng([i, j]).normal(0, 0.4, 3))
               for i, a in enumerate(arten) for j, p in enumerate(config.POSITIONEN)}
    for nr in range(1, n_personen + 1):
        erzeuge_session(ordner, nr, "SC01" if nr % 2 else "SC02", rng, haltung)
    print(f"{n_personen} künstliche Sessions -> {ordner}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--personen", type=int, default=15)
    parser.add_argument("--ordner", default=config.DEMO_ORDNER)
    args = parser.parse_args()
    erzeuge(args.ordner, args.personen)
