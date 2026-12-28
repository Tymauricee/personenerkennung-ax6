"""Automatische Prüfungen: Läuft bei jedem Push auf GitHub (Actions) und lokal mit  pytest

Wichtigste Tests: test_segment_split_ohne_leakage und test_block_split_ohne_leakage. Sie stellen
sicher, dass zwischen jedem Trainings- und jedem Testfenster derselben Session mindestens GAP_S
Sekunden liegen.
"""
import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

import beispieldaten
import config
from fenster import (block_folds, cross_activity_split, kleinster_abstand, schneide_fenster,
                     segment_folds, sitzungs_folds, zufalls_folds)
from laden import SESSION, lade_segmente
from merkmale import berechne_merkmale
from modelle import bewerte


@pytest.fixture(scope="module")
def daten(tmp_path_factory):
    """Kleiner künstlicher Datensatz: 4 Personen, eine Session pro Person, 4 Positionen.
    P02 hat eine Datenlücke, bei P03 ist der Akku am rechten Handgelenk nach 60 s leer."""
    ordner = tmp_path_factory.mktemp("daten")
    beispieldaten.erzeuge(ordner, n_personen=4, seed=1)
    segmente, bericht = lade_segmente(ordner)
    X, info = schneide_fenster(segmente)
    kanaele = list(segmente[0]["daten"].columns)
    return ordner, segmente, bericht, X, info, kanaele


@pytest.fixture(scope="module")
def gehen(daten):
    _, _, _, X, info, _ = daten
    return info[info.aktivitaet == "walking"].reset_index(drop=True)


def test_ordnername_wird_zerlegt():
    teile = SESSION.fullmatch("20261117_P03_S03_SC01")
    assert (teile["person"], teile["session"], teile["szenario"]) == ("P03", "S03", "SC01")
    assert SESSION.fullmatch("testlauf") is None


def test_laden_und_qualitaetsbericht(daten):
    _, segmente, bericht, X, info, kanaele = daten
    assert len(kanaele) == 4 * 6                                 # 4 Positionen x (3 acc + 3 gyro)
    assert sum(s["aktivitaet"] == "walking" for s in segmente) == 4 * 4   # 4 Personen x 4 Gehstrecken
    assert bericht.luecken.sum() == 2                            # P02 left_wrist: acc und gyro
    zu_frueh = bericht[bericht.endet_zu_frueh_s > 1]             # leerer Akku wurde erkannt
    assert set(zu_frueh.session) == {"20261117_P03_S03_SC01"}
    assert set(zu_frueh.datei) == {"right_wrist_acc", "right_wrist_gyro"}
    acc = bericht[bericht.datei.str.endswith("acc")]
    assert acc.betrag_median.between(0.9, 1.1).all()            # Beschleunigung in g


def test_fenster_bleiben_im_clip_und_ohne_luecken(daten):
    _, segmente, _, X, info, kanaele = daten
    assert X.shape == (len(info), int(config.FENSTER_S * config.FS), len(kanaele))
    assert not np.isnan(X).any()                                 # Fenster mit Lücke wurden verworfen
    clip_laenge = {s["id"]: len(s["daten"]) // config.N_CLIPS / config.FS for s in segmente}
    beginn = {s["id"]: s["beginn_s"] for s in segmente}
    clip_beginn = info.segment_id.map(beginn) + info.clip_nr * info.segment_id.map(clip_laenge)
    assert (info.start_s >= clip_beginn - 1e-6).all()
    assert (info.ende_s <= clip_beginn + info.segment_id.map(clip_laenge) + 1e-6).all()
    # nach dem leeren Akku (60 s) gibt es von P03 keine vollständigen Fenster mehr
    assert info[info.person == "P03"].ende_s.max() < 62


def test_segment_split_ohne_leakage(gehen):
    folds = segment_folds(gehen)
    assert len(folds) == config.N_SEGMENT_FOLDS
    for k, (train, test) in enumerate(folds, start=1):
        assert (gehen.segment_nr.iloc[test] == k).all()          # Test: die k-te Gehstrecke
        assert (gehen.segment_nr.iloc[train] != k).all()
        assert kleinster_abstand(gehen, train, test) >= config.GAP_S


def test_block_split_ohne_leakage(gehen):
    folds = block_folds(gehen)
    assert len(folds) == config.N_CLIPS
    for train, test in folds:
        assert len(set(train) & set(test)) == 0
        assert kleinster_abstand(gehen, train, test) >= config.GAP_S
        # jede getestete Person kommt auch im Training vor (geschlossene Menge)
        assert set(gehen.person.iloc[test]) <= set(gehen.person.iloc[train])


def test_zufallssplit_wird_als_leakage_erkannt(gehen):
    abstaende = [kleinster_abstand(gehen, train, test) for train, test in zufalls_folds(gehen)]
    assert min(abstaende) < 0                                    # überlappende Fenster


def test_cross_activity_trennt_aktivitaeten(daten):
    _, _, _, X, info, _ = daten
    train, test = cross_activity_split(info, "walking")
    assert (info.aktivitaet.iloc[test] == "walking").all()
    assert (info.aktivitaet.iloc[train] != "walking").all()
    assert kleinster_abstand(info, train, test) >= config.GAP_S


def test_sitzungs_folds_trennen_messtage():
    """P01 wurde an zwei Tagen gemessen, P02 und P03 nur an einem."""
    info = pd.DataFrame({
        "person": ["P01", "P01", "P01", "P02", "P02", "P03"],
        "session": ["20261117_P01_S01_SC01", "20261117_P01_S01_SC01", "20261211_P01_S04_SC02",
                    "20261120_P02_S02_SC01", "20261120_P02_S02_SC01", "20261124_P03_S03_SC01"]})
    folds = sitzungs_folds(info)
    assert len(folds) == 2
    for (train, test), tag in zip(folds, ["20261117", "20261211"]):   # erst der frühere Tag, dann der spätere
        assert set(info.session.iloc[test].str[:8]) == {tag}
        assert set(info.person.iloc[test]) == {"P01"}
        assert set(info.person.iloc[train]) == {"P01", "P02", "P03"}  # alle Personen bleiben zur Wahl
        assert not set(info.session.iloc[train]) & set(info.session.iloc[test])
    nur_ein_tag = info[info.session != "20261211_P01_S04_SC02"].reset_index(drop=True)
    assert sitzungs_folds(nur_ein_tag) == []                     # niemand mit zwei Tagen: nichts zu testen


def test_betrag_haengt_nicht_von_der_drehung_ab(daten):
    _, _, _, X, info, kanaele = daten
    gedreht = X.copy()
    for j in range(0, X.shape[2], 3):                            # je drei Achsen = ein Sensor, acc oder gyro
        drehung = Rotation.random(random_state=j).as_matrix()
        gedreht[:, :, j:j + 3] = X[:, :, j:j + 3] @ drehung.T
    vorher = berechne_merkmale(X, kanaele, "nur_betraege")
    nachher = berechne_merkmale(gedreht, kanaele, "nur_betraege")
    assert np.allclose(vorher, nachher, atol=1e-3)
    # die Achsen-Mittelwerte ändern sich dagegen: Sie hängen von der Sensorlage ab
    assert not np.allclose(berechne_merkmale(X, kanaele, "nur_mittelwerte"),
                           berechne_merkmale(gedreht, kanaele, "nur_mittelwerte"), atol=1e-3)


def test_bewertung_liefert_gueltige_werte(daten, gehen):
    _, _, _, X, info, kanaele = daten
    merkmale = berechne_merkmale(X[(info.aktivitaet == "walking").to_numpy()], kanaele)
    ergebnis, vorhersagen = bewerte("Random Forest", merkmale, gehen, segment_folds(gehen))
    assert len(ergebnis) == config.N_SEGMENT_FOLDS
    assert ergebnis[["f1_fenster", "f1_clip", "acc_clip"]].stack().between(0, 1).all()
    # Platz 1 heißt: Die richtige Person wurde erkannt
    assert ((vorhersagen.rang == 1) == (vorhersagen.wahr == vorhersagen.vorhergesagt)).all()
    # jeder Test-Clip genau einmal
    assert len(vorhersagen) == gehen[gehen.segment_nr <= config.N_SEGMENT_FOLDS].clip_id.nunique()


def test_sperrliste_macht_zeitraum_ungueltig(daten):
    ordner = daten[0]
    gesperrt = [("20261117_P01_S01_SC01", "torso", 0, 10_000)]   # ganze Session von P01
    segmente, _ = lade_segmente(ordner, aktivitaeten=["walking"], ungueltig=gesperrt)
    _, info = schneide_fenster(segmente)
    assert "P01" not in set(info.person)                         # alle Fenster von P01 verworfen
    assert {"P02", "P04"} <= set(info.person)
