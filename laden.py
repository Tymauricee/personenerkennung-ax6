"""Pipeline-Schritte 1 und 2: Sessions finden, Sensordaten lesen, Aktivitäten ausschneiden.

Aufbau des Kurs-Datensatzes (ein Ordner pro Session):

    20261117_P03_S03_SC01/                        Datum, Person, Session, Szenario
        20261117_P03_S03_SC01_labels.csv          wann welche Aktivität war
        20261117_P03_S03_SC01_left_wrist_acc.csv  epoch_ms, acc_x_g, acc_y_g, acc_z_g
        20261117_P03_S03_SC01_left_wrist_gyro.csv epoch_ms, gyro_x_dps, gyro_y_dps, gyro_z_dps
        ... dasselbe für right_wrist, torso, right_thigh
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

import config

SESSION = re.compile(r"(?P<datum>\d{8})_(?P<person>P\d{2})_(?P<session>S\d{2})_(?P<szenario>SC\d{2})")
SPALTEN = {"acc": ["acc_x_g", "acc_y_g", "acc_z_g"],            # Beschleunigung in g
           "gyro": ["gyro_x_dps", "gyro_y_dps", "gyro_z_dps"]}  # Drehrate in Grad pro Sekunde
ZEITZONE = "Europe/Berlin"   # die Uhrzeiten in den Label-Dateien sind deutsche Ortszeit


def finde_sessions(ordner):
    """Sucht alle Session-Ordner. Rückgabe: Tabelle mit einer Zeile pro Session."""
    zeilen = []
    for pfad in sorted(Path(ordner).iterdir()):
        treffer = SESSION.fullmatch(pfad.name)
        if pfad.is_dir() and treffer:                 # andere Ordner und Dateien ignorieren
            zeilen.append({"id": pfad.name, **treffer.groupdict(), "pfad": pfad})
    if not zeilen:
        raise FileNotFoundError(f"Keine Session-Ordner wie 20261117_P03_S03_SC01 in '{ordner}' gefunden.")
    return pd.DataFrame(zeilen)


def lies_sensor(session_ordner, position, art):
    """Liest eine Sensordatei, z. B. position="left_wrist", art="acc".

    Rückgabe: Tabelle mit der Spalte zeit (Unix-Sekunden) und drei Messwert-Spalten,
    die nach dem Sensor benannt sind, z. B. left_wrist_acc_x, left_wrist_acc_y, left_wrist_acc_z.
    """
    roh = pd.read_csv(Path(session_ordner) / f"{Path(session_ordner).name}_{position}_{art}.csv")
    werte = pd.DataFrame({"zeit": roh.epoch_ms / 1000})          # Millisekunden -> Sekunden
    for spalte, achse in zip(SPALTEN[art], "xyz"):
        werte[f"{position}_{art}_{achse}"] = roh[spalte]
    return werte.dropna().sort_values("zeit").drop_duplicates("zeit").reset_index(drop=True)


def lies_labels(session_ordner):
    """Liest die Label-Datei und gibt nur die Aktivitäten zurück (keine Events wie sync_flip).

    Dazu kommen drei Spalten:
      beginn_unix, ende_unix  Beginn und Ende als Unix-Sekunden, damit wir die Sensordaten
                              (epoch_ms) an genau dieser Stelle ausschneiden können
      segment_nr              die wievielte Strecke dieser Aktivität in der Session (1, 2, 3 ...)
    """
    labels = pd.read_csv(Path(session_ordner) / f"{Path(session_ordner).name}_labels.csv")
    akt = labels[labels.type == "activity"].sort_values("start_s").copy()
    akt["beginn_unix"] = [pd.Timestamp(t, tz=ZEITZONE).timestamp() for t in akt.start_time]
    akt["ende_unix"] = [pd.Timestamp(t, tz=ZEITZONE).timestamp() for t in akt.end_time]
    akt["segment_nr"] = akt.groupby("label").cumcount() + 1
    return akt.reset_index(drop=True)


def qualitaet(werte, ende_labels, max_luecke_s=config.MAX_LUECKE_S):
    """Kennzahlen einer Sensordatei für den Datenqualitätsbericht (Pipeline Abschnitt 3)."""
    abstaende = np.diff(werte.zeit)
    messwerte = werte.drop(columns="zeit").to_numpy()
    return {
        "dauer_s": werte.zeit.iloc[-1] - werte.zeit.iloc[0],
        "fs_hz": (len(werte) - 1) / (werte.zeit.iloc[-1] - werte.zeit.iloc[0]),
        "luecken": int((abstaende > max_luecke_s).sum()),
        "groesste_luecke_s": abstaende.max(),
        # > 0 heißt: der Sensor hört auf, bevor die letzte Aktivität vorbei ist (z. B. Akku leer)
        "endet_zu_frueh_s": max(0.0, ende_labels - werte.zeit.iloc[-1]),
        "betrag_median": np.median(np.linalg.norm(messwerte, axis=1)),   # acc: etwa 1 g
    }


def auf_raster(werte, raster, max_luecke_s=config.MAX_LUECKE_S):
    """Bringt eine Sensortabelle auf ein festes Zeitraster (lineare Interpolation).

    Vor dem Beginn, nach dem Ende und in Lücken über max_luecke_s steht NaN: Dort wird nicht
    geraten, sondern die Stelle bleibt leer (Pipeline Abschnitt 4).
    """
    t = werte.zeit.to_numpy()
    leer = (raster < t[0]) | (raster > t[-1])
    for i in np.flatnonzero(np.diff(t) > max_luecke_s):
        leer |= (raster > t[i]) & (raster < t[i + 1])
    ergebnis = {}
    for kanal in werte.columns.drop("zeit"):
        spalte = np.interp(raster, t, werte[kanal].to_numpy())
        spalte[leer] = np.nan
        ergebnis[kanal] = spalte
    return pd.DataFrame(ergebnis)


def lade_segmente(ordner, aktivitaeten=None, positionen=config.POSITIONEN, fs=config.FS,
                  rand_s=config.RAND_S, max_luecke_s=config.MAX_LUECKE_S, ungueltig=config.UNGUELTIG):
    """Lädt alle Sessions und schneidet jedes gelabelte Aktivitäts-Segment aus.

    Ein Segment ist ein Stück einer Aktivität am Stück, z. B. die zweite Gehstrecke von P03.
    Am Anfang und Ende jedes Segments werden rand_s Sekunden weggelassen, weil die Label-Grenzen
    (per Knopfdruck gesetzt) und die Uhr der Sensoren nicht auf die Sekunde genau sind.

    Rückgabe:
      segmente  Liste mit einem Eintrag pro Segment: id, person, session, aktivitaet, segment_nr,
                beginn_s (Sekunden auf der Zeitachse der Label-Datei) und daten (Tabelle: eine Zeile
                pro 1/fs Sekunde, eine Spalte pro Kanal)
      bericht   Datenqualitätsbericht mit einer Zeile pro Sensordatei
    """
    sessions = finde_sessions(ordner)
    print(f"{len(sessions)} Sessions gefunden, Positionen: {positionen}")
    segmente, bericht = [], []
    for _, s in sessions.iterrows():
        labels = lies_labels(s.pfad)
        sensoren = []
        for position in positionen:
            for art in SPALTEN:
                werte = lies_sensor(s.pfad, position, art)
                bericht.append({"session": s.id, "datei": f"{position}_{art}",
                                **qualitaet(werte, labels.ende_unix.max(), max_luecke_s)})
                sensoren.append(werte)
        if aktivitaeten is not None:
            labels = labels[labels.label.isin(aktivitaeten)]

        for _, seg in labels.iterrows():
            beginn, ende = seg.beginn_unix + rand_s, seg.ende_unix - rand_s
            if ende - beginn < config.FENSTER_S:      # zu kurz für ein einziges Fenster
                continue
            raster = np.arange(beginn, ende, 1 / fs)
            daten = pd.concat([auf_raster(werte, raster, max_luecke_s) for werte in sensoren], axis=1)
            beginn_s = seg.start_s + rand_s
            zeit_s = beginn_s + np.arange(len(raster)) / fs            # Zeitachse der Label-Datei
            for session_id, position, von, bis in ungueltig:         # Sperrliste aus config.py
                if session_id == s.id and position in positionen:
                    kanaele = [k for k in daten.columns if k.startswith(position)]
                    daten.loc[(zeit_s >= von) & (zeit_s <= bis), kanaele] = np.nan
            segmente.append({"id": f"{s.id}#{seg.label}{seg.segment_nr}", "person": s.person,
                             "session": s.id, "aktivitaet": seg.label, "segment_nr": int(seg.segment_nr),
                             "beginn_s": beginn_s, "daten": daten})
    return segmente, pd.DataFrame(bericht)
