"""Pipeline-Schritt 3: Clips und Fenster bilden, Train/Test-Splits ohne Data Leakage."""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

import config


def schneide_fenster(segmente, fs=config.FS, n_clips=config.N_CLIPS, fenster_s=config.FENSTER_S,
                     schritt_s=config.SCHRITT_S):
    """Teilt jedes Segment in n_clips gleich lange Clips und jeden Clip in überlappende Fenster.

    Die Clip-Grenzen werden VOR den Fenstern gezogen (Pipeline Abschnitt 8). Jedes Fenster liegt
    deshalb ganz in einem Clip und reicht nie über eine Grenze. Fenster mit fehlenden Werten
    (NaN, z. B. leerer Akku oder Datenlücke) werden verworfen.

    Rückgabe:
      X     Array (Anzahl Fenster, Samples pro Fenster, Anzahl Kanäle)
      info  Tabelle mit einer Zeile pro Fenster: person, session, aktivitaet, segment_nr,
            segment_id, clip_nr, clip_id, start_s und ende_s (Zeitachse der Session)
    """
    laenge = int(fenster_s * fs)          # 3 s * 50 Hz = 150 Samples
    schritt = int(schritt_s * fs)         # 1,5 s * 50 Hz = 75 Samples
    X, zeilen = [], []
    for seg in segmente:
        daten = seg["daten"].to_numpy()
        clip_laenge = len(daten) // n_clips
        for clip in range(n_clips):
            clip_beginn = clip * clip_laenge
            for start in range(clip_beginn, clip_beginn + clip_laenge - laenge + 1, schritt):
                fenster = daten[start:start + laenge]
                if np.isnan(fenster).any():
                    continue
                X.append(fenster)
                zeilen.append({"person": seg["person"], "session": seg["session"],
                               "aktivitaet": seg["aktivitaet"], "segment_nr": seg["segment_nr"],
                               "segment_id": seg["id"], "clip_nr": clip, "clip_id": f"{seg['id']}#{clip}",
                               "start_s": seg["beginn_s"] + start / fs,
                               "ende_s": seg["beginn_s"] + (start + laenge) / fs})
    return np.array(X, dtype=np.float32), pd.DataFrame(zeilen)


def abstaende(tr, te):
    """Zeitlicher Abstand (in s) zwischen jedem Fenster aus tr und jedem Fenster aus te.

    Rückgabe: Matrix (len(tr), len(te)). Negativ heißt: Die beiden Fenster überlappen.
    """
    test_danach = te.start_s.to_numpy()[None, :] - tr.ende_s.to_numpy()[:, None]
    test_davor = tr.start_s.to_numpy()[:, None] - te.ende_s.to_numpy()[None, :]
    return np.maximum(test_danach, test_davor)


def ohne_nahe_fenster(info, train, test, gap_s=config.GAP_S):
    """Entfernt aus train alle Fenster, die näher als gap_s an einem Testfenster derselben
    Session liegen (Pipeline Abschnitt 7). Rückgabe: die übrigen Zeilennummern von train."""
    train, test = np.asarray(train), np.asarray(test)
    zu_nah = np.zeros(len(train), dtype=bool)
    session_train = info.session.to_numpy()[train]
    for session, te in info.iloc[test].groupby("session"):
        hier = np.flatnonzero(session_train == session)       # Trainingsfenster dieser Session
        if len(hier):
            zu_nah[hier] = abstaende(info.iloc[train[hier]], te).min(axis=1) < gap_s
    return train[~zu_nah]


def segment_folds(info, n_folds=config.N_SEGMENT_FOLDS, gap_s=config.GAP_S):
    """Haupt-Split (Leave-one-segment-out).

    Fold k: Test ist die k-te Strecke (Segment) jeder Person, Training sind alle anderen Strecken.
    Zwischen zwei Gehstrecken einer Session liegen andere Aktivitäten (Fenster mindestens 22 s
    auseinander), Training und Test stammen also aus zeitlich getrennten Teilen der Messung.
    """
    folds = []
    for k in range(1, n_folds + 1):
        test = np.flatnonzero(info.segment_nr == k)
        train = ohne_nahe_fenster(info, np.flatnonzero(info.segment_nr != k), test, gap_s)
        folds.append((train, test))
    return folds


def block_folds(info, n_clips=config.N_CLIPS, gap_s=config.GAP_S):
    """Vergleichs-Split (Block-Split): Fold k testet den k-ten Clip JEDES Segments.

    Training sind die übrigen Clips, ohne Fenster, die näher als gap_s am Test liegen. Training
    und Test stammen hier aus derselben Strecke, das ist leichter als der Segment-Split.
    """
    folds = []
    for k in range(n_clips):
        test = np.flatnonzero(info.clip_nr == k)
        train = ohne_nahe_fenster(info, np.flatnonzero(info.clip_nr != k), test, gap_s)
        folds.append((train, test))
    return folds


def cross_activity_split(info, test_aktivitaet=config.HAUPT_AKTIVITAET, gap_s=config.GAP_S):
    """Training auf allen anderen Aktivitäten, Test auf test_aktivitaet (z. B. Gehen).

    Es zählen nur Personen, die auf beiden Seiten vorkommen: Das Modell kann nur Personen
    erkennen, die es im Training gesehen hat.
    """
    test = info.aktivitaet == test_aktivitaet
    personen = set(info.person[test]) & set(info.person[~test])
    bekannt = info.person.isin(personen)
    test_idx = np.flatnonzero(test & bekannt)
    return ohne_nahe_fenster(info, np.flatnonzero(~test & bekannt), test_idx, gap_s), test_idx


def sitzungs_folds(info):
    """Split über Messtage (E5): Wer zwei Sitzungen hat, wird mit der einen trainiert und mit
    der anderen getestet.

    Fold 0 testet die frühere Sitzung jeder solchen Person, Fold 1 die spätere. Die jeweils andere
    Sitzung bleibt im Training, ebenso alle Personen mit nur einer Sitzung: Das Modell muss also
    weiter zwischen allen Personen wählen. Training und Test stammen von verschiedenen Tagen,
    Fenster können sich deshalb nicht überlappen.
    Rückgabe: Liste von (train, test) mit Zeilennummern; leer, wenn niemand zwei Sitzungen hat.
    """
    sitzungen = info.groupby("person").session.unique()
    doppelt = [sorted(s) for s in sitzungen if len(s) >= 2]    # Ordnername beginnt mit dem Datum
    folds = []
    for k in range(2):
        test_sitzungen = [s[k] for s in doppelt]
        im_test = info.session.isin(test_sitzungen).to_numpy()
        if im_test.any():
            folds.append((np.flatnonzero(~im_test), np.flatnonzero(im_test)))
    return folds


def zufalls_folds(info, n_folds=config.N_SEGMENT_FOLDS, seed=config.SEED):
    """FALSCH, nur zum Vergleich: Fenster zufällig auf die Folds verteilen.

    Die Pipeline verbietet das (Abschnitt 8), weil sich überlappende Fenster dann in Training
    und Test wiederfinden. Wir rechnen es nur, um zu zeigen, wie stark das Ergebnis dadurch steigt.
    """
    return list(KFold(n_folds, shuffle=True, random_state=seed).split(info))


def kleinster_abstand(info, train, test):
    """Kleinster zeitlicher Abstand (in s) zwischen einem Trainings- und einem Testfenster
    aus derselben Session. Negativ heißt: Die Fenster überlappen, das ist Data Leakage.
    Unendlich heißt: Training und Test haben keine gemeinsame Session.
    """
    kleinster = np.inf
    for session, te in info.iloc[test].groupby("session"):
        tr = info.iloc[train][info.session.iloc[train] == session]
        if len(tr):
            kleinster = min(kleinster, abstaende(tr, te).min())
    return kleinster
