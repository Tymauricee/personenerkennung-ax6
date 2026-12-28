"""Führt die Bestandsprüfung E0 und die Experimente E1 bis E6 aus und speichert Tabellen und Grafiken.

    python experimente.py          echte Daten aus config.DATEN_ORDNER -> ergebnisse/echt/
    python experimente.py --demo   künstliche Daten (vorher: python beispieldaten.py) -> ergebnisse/demo/
    python experimente.py --e0     nur die Bestandsprüfung E0, trainiert kein Modell

E0  Was steckt in den Daten, und was davon können wir benutzen?
E1  Welches Modell erkennt Personen am besten?             (Segment-Split: Gehstrecken)
E2  Wie stark hängt das Ergebnis vom Split ab?             (falscher Split bis Cross-Activity)
E3  Erkennt das Modell die Person oder nur die Sensorlage? (Merkmalssätze)
E4  Welche Sensorposition verrät die Person am besten?
E5  Erkennt das Modell eine Person an einem anderen Tag wieder? (Personen mit zwei Sitzungen)
E6  Gleicher Gang, aber die Sensoren sitzen im Test anders: Was bleibt übrig? (Dreh-Test)
"""
import sys
import textwrap
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # Grafiken nur als Datei speichern, kein Fenster öffnen
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score

import config
from fenster import (block_folds, cross_activity_split, kleinster_abstand, schneide_fenster,
                     segment_folds, sitzungs_folds, zufalls_folds)
from laden import finde_sessions, lade_segmente, lies_labels
from merkmale import berechne_merkmale
from modelle import bewerte, clip_entscheidung, erstelle_modell, zusammenfassen

FARBEN = ["#2b6cb0", "#dd6b20", "#718096"]   # blau, orange, grau
CROSS = "andere Aktivitäten -> Gehen"


def position(kanal):
    """Position aus dem Kanalnamen: "left_wrist_acc_x" -> "left_wrist"."""
    return kanal.rsplit("_", 2)[0]


def pruefe_split(info, folds, gap_s):
    """Bricht ab, wenn Trainings- und Testfenster näher als gap_s beieinander liegen."""
    for fold, (train, test) in enumerate(folds):
        abstand = kleinster_abstand(info, train, test)
        assert abstand >= gap_s - 1e-9, f"Leakage in Fold {fold}: Abstand nur {abstand:.2f} s"


def balkendiagramm(tabelle, x, titel, datei, gruppen=None, zufall=None):
    """Macro-F1 pro Clip als Balken: Mittelwert über die Folds, Fehlerbalken = Standardabweichung."""
    if gruppen is None:
        mittel = tabelle.set_index(x)["f1_clip_mittel"]
        sd = tabelle.set_index(x)["f1_clip_sd"]
        farbe = FARBEN[0]
    else:
        zeilen, spalten = tabelle[x].unique(), tabelle[gruppen].unique()
        mittel = tabelle.pivot(index=x, columns=gruppen, values="f1_clip_mittel").loc[zeilen, spalten]
        sd = tabelle.pivot(index=x, columns=gruppen, values="f1_clip_sd").loc[zeilen, spalten]
        farbe = FARBEN[:len(spalten)]
    ax = mittel.plot.bar(yerr=sd, capsize=3, color=farbe, figsize=(9, 4.5), rot=0, width=0.75)
    if zufall is not None:
        ax.axhline(zufall, color="gray", linestyle="--", linewidth=1)
        ax.text(ax.get_xlim()[0] + 0.05, zufall + 0.015, "Zufall", color="gray", fontsize=9)
    ax.set_xticks(range(len(mittel)), [textwrap.fill(str(name), 18) for name in mittel.index])
    ax.set(ylim=(0, 1.05), ylabel="Macro-F1 pro Clip", xlabel="", title=titel)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    if gruppen is not None:
        ax.legend(title=None, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=len(spalten),
                  frameon=False)
    plt.tight_layout()
    plt.savefig(datei, dpi=150)
    plt.close()


def confusion_matrix(vorhersagen, titel, datei):
    fig, ax = plt.subplots(figsize=(8, 8))
    ConfusionMatrixDisplay.from_predictions(vorhersagen.wahr, vorhersagen.vorhergesagt, ax=ax,
                                            cmap="Blues", colorbar=False, xticks_rotation=90,
                                            include_values=vorhersagen.wahr.nunique() <= 20)
    ax.set(title=titel, xlabel="vorhergesagte Person", ylabel="wahre Person")
    plt.tight_layout()
    plt.savefig(datei, dpi=150)
    plt.close()


def main():
    demo = "--demo" in sys.argv
    ordner = config.DEMO_ORDNER if demo else config.DATEN_ORDNER
    ziel = Path(config.ERGEBNIS_ORDNER) / ("demo" if demo else "echt")
    ziel.mkdir(parents=True, exist_ok=True)

    # --- Schritte 1-3: laden, prüfen, Fenster, Merkmale ---------------------------------------
    segmente, bericht = lade_segmente(ordner)
    bericht.round(3).to_csv(ziel / "qualitaet.csv", index=False)
    X, info = schneide_fenster(segmente)
    kanaele = list(segmente[0]["daten"].columns)
    merkmale = berechne_merkmale(X, kanaele, "alle")
    gehen = (info.aktivitaet == config.HAUPT_AKTIVITAET).to_numpy()
    info_g = info[gehen].reset_index(drop=True)
    merkmale_g = merkmale[gehen].reset_index(drop=True)
    folds_g = segment_folds(info_g)
    pruefe_split(info_g, folds_g, config.GAP_S)
    zufall = 1 / info_g.person.nunique()

    alle_personen = sorted({seg["person"] for seg in segmente})
    ohne_fenster = sorted(set(alle_personen) - set(info.person))
    with open(ziel / "protokoll.txt", "w", encoding="utf-8") as f:     # Pipeline Abschnitt 9
        f.write(f"Lauf: {datetime.now():%Y-%m-%d %H:%M}   Daten: {ordner}\n")
        f.write(f"{len({seg['session'] for seg in segmente})} Sessions, {len(segmente)} Segmente, "
                f"{info.person.nunique()} von {len(alle_personen)} Personen mit vollständigen Fenstern "
                f"(ohne: {', '.join(ohne_fenster) or '-'})\n")
        f.write(f"{info.clip_id.nunique()} Clips, {len(info)} Fenster, {merkmale.shape[1]} Merkmale, "
                f"Positionen: {config.POSITIONEN}\n")
        f.write(f"fs={config.FS} Hz, Fenster={config.FENSTER_S} s, Schritt={config.SCHRITT_S} s, "
                f"Gap={config.GAP_S} s, Clips pro Segment={config.N_CLIPS}, Rand={config.RAND_S} s, "
                f"Segment-Folds={config.N_SEGMENT_FOLDS}, Seed={config.SEED}\n")
        f.write(f"Gesperrte Zeiträume: {config.UNGUELTIG}\n\nFenster pro Person und Aktivität:\n")
        f.write(pd.crosstab(info.person, info.aktivitaet).to_string())
    print(f"{len(info)} Fenster, {info.clip_id.nunique()} Clips, {info.person.nunique()} Personen "
          f"(ohne vollständige Fenster: {ohne_fenster or '-'})")

    e0_bestand(ordner, info, ziel)
    if "--e0" in sys.argv:
        return

    # --- E1: Modellvergleich (Gehen, Segment-Split) ------------------------------------------
    zeilen, alle_vorhersagen = [], []
    for modell in config.MODELLE:
        ergebnis, vorhersagen = bewerte(modell, merkmale_g, info_g, folds_g)
        zeilen.append({"modell": modell, **zusammenfassen(ergebnis)})
        alle_vorhersagen.append(vorhersagen.assign(
            modell=modell, richtig=vorhersagen.wahr == vorhersagen.vorhergesagt))
        if modell == "Random Forest":
            confusion_matrix(vorhersagen, "Random Forest, Gehen, alle Folds", ziel / "e1_confusion_rf.png")
            bericht_pro_person = classification_report(vorhersagen.wahr, vorhersagen.vorhergesagt,
                                                        output_dict=True, zero_division=0)
            pd.DataFrame(bericht_pro_person).T.round(3).to_csv(ziel / "e1_pro_person_rf.csv")
        print(f"E1  {modell:18s} F1 Clip {zeilen[-1]['f1_clip_mittel']:.3f}")
    e1 = pd.DataFrame(zeilen)
    e1.round(3).to_csv(ziel / "e1_modelle.csv", index=False)
    pd.concat(alle_vorhersagen)[["modell", "fold", "clip_id", "wahr", "vorhergesagt", "richtig"]].to_csv(
        ziel / "e1_vorhersagen.csv", index=False)              # pro Test-Clip: richtig oder falsch erkannt
    balkendiagramm(e1, "modell", "E1: Modellvergleich (Gehen, Segment-Split)", ziel / "e1_modelle.png",
                   zufall=zufall)

    # --- E2: Wie stark hängt das Ergebnis vom Split ab? (Random Forest) ------------------------
    splits = {
        "Zufällige Fenster (falsch)": (info_g, merkmale_g, zufalls_folds(info_g)),
        "Block ohne Gap": (info_g, merkmale_g, block_folds(info_g, gap_s=0)),
        "Block mit Gap": (info_g, merkmale_g, block_folds(info_g)),
        "Segment-Split (Gehstrecken)": (info_g, merkmale_g, folds_g),
        CROSS: (info, merkmale, [cross_activity_split(info)]),
    }
    zeilen = []
    for name, (inf, mm, folds) in splits.items():
        abstand = min(kleinster_abstand(inf, train, test) for train, test in folds)
        ergebnis, _ = bewerte("Random Forest", mm, inf, folds)
        zeilen.append({"split": name, "kleinster_abstand_s": abstand, **zusammenfassen(ergebnis)})
        print(f"E2  {name:28s} Abstand {abstand:6.1f} s   F1 Fenster {zeilen[-1]['f1_fenster_mittel']:.3f}"
              f"   F1 Clip {zeilen[-1]['f1_clip_mittel']:.3f}")
    e2 = pd.DataFrame(zeilen)
    e2.round(3).to_csv(ziel / "e2_splits.csv", index=False)
    balkendiagramm(e2, "split", "E2: Gleiches Modell, verschiedene Splits (Random Forest)",
                   ziel / "e2_splits.png", zufall=zufall)

    # --- E3: Person oder Sensorlage? (Random Forest) -------------------------------------------
    zeilen = []
    for satz in ["alle", "nur_mittelwerte", "nur_betraege"]:
        mm = berechne_merkmale(X, kanaele, satz)
        mm_g = mm[gehen].reset_index(drop=True)
        for split_name, inf, m, folds in [("Segment-Split", info_g, mm_g, folds_g),
                                          (CROSS, info, mm, [cross_activity_split(info)])]:
            ergebnis, _ = bewerte("Random Forest", m, inf, folds)
            zeilen.append({"merkmale": satz, "split": split_name, "anzahl": mm.shape[1],
                           **zusammenfassen(ergebnis)})
            print(f"E3  {satz:16s} {split_name:28s} F1 Clip {zeilen[-1]['f1_clip_mittel']:.3f}")
    e3 = pd.DataFrame(zeilen)
    e3.round(3).to_csv(ziel / "e3_merkmale.csv", index=False)
    balkendiagramm(e3, "merkmale", "E3: Person oder Sensorlage? (Random Forest)", ziel / "e3_merkmale.png",
                   gruppen="split", zufall=zufall)

    # --- E4: Welche Sensorposition? (Random Forest, Gehen, Segment-Split) ----------------------
    positionen = [p for p in config.POSITIONEN if any(position(k) == p for k in kanaele)]
    zeilen = []
    for auswahl in [[p] for p in positionen] + [positionen]:
        spalten = [j for j, kanal in enumerate(kanaele) if position(kanal) in auswahl]
        mm = berechne_merkmale(X[gehen][:, :, spalten], [kanaele[j] for j in spalten], "alle")
        ergebnis, _ = bewerte("Random Forest", mm, info_g, folds_g)
        name = auswahl[0] if len(auswahl) == 1 else "alle zusammen"
        zeilen.append({"sensoren": name, **zusammenfassen(ergebnis)})
        print(f"E4  {name:20s} F1 Clip {zeilen[-1]['f1_clip_mittel']:.3f}")
    e4 = pd.DataFrame(zeilen)
    e4.round(3).to_csv(ziel / "e4_sensoren.csv", index=False)
    balkendiagramm(e4, "sensoren", "E4: Sensorposition (Random Forest, Gehen)", ziel / "e4_sensoren.png",
                   zufall=zufall)

    e5_neuer_messtag(ordner, segmente, X, info, kanaele, ziel)
    e5_zurueckgedreht(X[gehen], info_g, kanaele, ziel)
    e6_dreh_test(X[gehen], info_g, kanaele, ziel)
    print(f"Fertig. Ergebnisse in {ziel}/")


def e0_bestand(ordner, info, ziel):
    """E0: Bestandsprüfung vor dem ersten Modell (Idee und erste Fassung: Luan Jasari, 10.12.2026).

    Geht alle gelabelten Aktivitäten durch und schreibt auf, wie viele Fenster daraus wurden. Ohne
    Fenster gibt es zwei Gründe: Die Strecke ist zu kurz, oder ein Sensor fehlt dort oder ist gesperrt.
    """
    fenster = info.groupby("segment_id").size()
    zeilen = []
    for _, sitzung in finde_sessions(ordner).iterrows():
        for _, seg in lies_labels(sitzung.pfad).iterrows():
            dauer = seg.end_s - seg.start_s
            clip_s = (dauer - 2 * config.RAND_S) / config.N_CLIPS
            anzahl = int(fenster.get(f"{sitzung.id}#{seg.label}{seg.segment_nr}", 0))
            status = "benutzt" if anzahl else (
                "zu kurz" if clip_s < config.FENSTER_S else "Sensor fehlt oder gesperrt")
            zeilen.append({"session": sitzung.id, "person": sitzung.person, "aktivitaet": seg.label,
                           "segment_nr": seg.segment_nr, "dauer_s": dauer, "fenster": anzahl, "status": status})
    segmente = pd.DataFrame(zeilen)
    segmente.round(1).to_csv(ziel / "e0_segmente.csv", index=False)
    benutzt = segmente[segmente.status == "benutzt"]
    tabelle = pd.DataFrame({
        "gelabelt": segmente.groupby("aktivitaet").size(),
        "benutzt": benutzt.groupby("aktivitaet").size(),
        "personen": benutzt.groupby("aktivitaet").person.nunique(),
        "fenster": benutzt.groupby("aktivitaet").fenster.sum(),
    }).fillna(0).astype(int).sort_values("fenster", ascending=False)
    tabelle.to_csv(ziel / "e0_aktivitaeten.csv")
    print(f"E0  {len(segmente)} gelabelte Aktivitäten: "
          + ", ".join(f"{n} {status}" for status, n in segmente.status.value_counts().items()))


def e5_neuer_messtag(ordner, segmente, X, info, kanaele, ziel):
    """E5: Erkennt das Modell eine Person an einem anderen Tag wieder? (Random Forest, Gehen)

    Wer an zwei Tagen gemessen wurde, wird mit dem einen Tag trainiert und mit dem anderen
    getestet, in beiden Richtungen (sitzungs_folds). Vergleich: dieselben Personen im
    Segment-Split, also Training und Test vom selben Tag. Zweite Variante ohne rechtes
    Handgelenk, weil dort bei einer Person am ersten Tag der Akku leer war.
    """
    sitzungen = {}
    for seg in segmente:
        sitzungen.setdefault(seg["person"], set()).add(seg["session"])
    if not any(len(s) >= 2 for s in sitzungen.values()):
        print("E5  übersprungen: keine Person mit zwei Sitzungen")
        return
    ohne_rechtes_hg = [p for p in config.POSITIONEN if p != "right_wrist"]
    segmente3, _ = lade_segmente(ordner, positionen=ohne_rechtes_hg)
    X3, info3 = schneide_fenster(segmente3)
    varianten = {"4 Sensoren": (X, info, kanaele),
                 "3 Sensoren (ohne rechtes Handgelenk)": (X3, info3, list(segmente3[0]["daten"].columns))}
    zeilen, pro_person = [], []
    for variante, (Xv, infov, kanaelev) in varianten.items():
        gehen = (infov.aktivitaet == config.HAUPT_AKTIVITAET).to_numpy()
        info_g = infov[gehen].reset_index(drop=True)
        folds_tag = sitzungs_folds(info_g)
        if not folds_tag:
            continue
        getestet = sorted(set(info_g.person.iloc[np.concatenate([te for _, te in folds_tag])]))
        folds_seg = segment_folds(info_g)
        for satz in ["alle", "nur_mittelwerte", "nur_betraege"]:
            mm = berechne_merkmale(Xv[gehen], kanaelev, satz)
            _, neu = bewerte("Random Forest", mm, info_g, folds_tag)
            _, gleich = bewerte("Random Forest", mm, info_g, folds_seg)
            gleich = gleich[gleich.wahr.isin(getestet)]             # dieselben Personen, selber Tag
            zeilen.append({"variante": variante, "merkmale": satz, "getestet": ", ".join(getestet),
                           "personen_zur_wahl": info_g.person.nunique(), "clips": len(neu),
                           "treffer_neuer_tag": (neu.wahr == neu.vorhergesagt).mean(),
                           "top3_neuer_tag": (neu.rang <= 3).mean(),
                           "treffer_gleicher_tag": (gleich.wahr == gleich.vorhergesagt).mean()})
            for (fold, person), g in neu.groupby(["fold", "wahr"]):
                falsch = g.vorhergesagt[g.vorhergesagt != g.wahr].value_counts()
                pro_person.append({"variante": variante, "merkmale": satz, "person": person,
                                   "test_sitzung": info_g.session[info_g.clip_id.isin(g.clip_id)].iloc[0],
                                   "clips": len(g), "richtig": int((g.wahr == g.vorhergesagt).sum()),
                                   "top3": int((g.rang <= 3).sum()),
                                   "stattdessen": ", ".join(f"{p} x{n}" for p, n in falsch.items())})
            z = zeilen[-1]
            print(f"E5  {variante:38s} {satz:16s} neuer Tag {z['treffer_neuer_tag']:.0%} "
                  f"(Top 3: {z['top3_neuer_tag']:.0%})   gleicher Tag {z['treffer_gleicher_tag']:.0%}")
    pd.DataFrame(zeilen).round(3).to_csv(ziel / "e5_neuer_messtag.csv", index=False)
    pd.DataFrame(pro_person).to_csv(ziel / "e5_pro_person.csv", index=False)


def drehe(X, zeilen, kanaele, pos, drehung):
    """Dreht den Sensor pos in den Fenstern zeilen am Computer (Beschleunigung und Drehrate). Ändert X."""
    for art in ("acc", "gyro"):
        achsen = [kanaele.index(f"{pos}_{art}_{achse}") for achse in "xyz"]
        X[np.ix_(zeilen, np.arange(X.shape[1]), achsen)] = (
            X[zeilen][:, :, achsen] @ drehung.as_matrix().T.astype(X.dtype))


def sensorlage(X, zeilen, kanaele, pos):
    """Lage eines Sensors beim Gehen als zwei Richtungen im Koordinatensystem des Sensors:
    wo die Schwerkraft hinzeigt und um welche Achse das Körperteil schwingt."""
    acc, gyro = [X[zeilen][:, :, [kanaele.index(f"{pos}_{art}_{achse}") for achse in "xyz"]].reshape(-1, 3)
                 for art in ("acc", "gyro")]
    schwere = acc.mean(axis=0)
    gyro = gyro - gyro.mean(axis=0)
    schwung = np.linalg.eigh(gyro.T @ gyro)[1][:, -1]          # Richtung der stärksten Drehung
    schwung = schwung * np.sign(((gyro @ schwung) ** 3).mean())  # Vorwärtsschwung zeigt immer gleich herum
    return np.array([schwere / np.linalg.norm(schwere), schwung])


def e5_zurueckgedreht(X, info, kanaele, ziel, pos="right_thigh"):
    """Diagnose zu E5: Saß der Oberschenkel-Sensor am anderen Messtag verdreht? Und was passiert,
    wenn wir die Testdaten am Computer in die Lage vom Trainingstag zurückdrehen?

    Das ist kein fairer Test, denn zum Zurückdrehen muss man die Person schon kennen. Es zeigt nur,
    ob ein Fehler am Sitz des Sensors lag.
    """
    folds = sitzungs_folds(info)
    if not folds or f"{pos}_acc_x" not in kanaele:
        return
    zeilen = []
    for train, test in folds:
        X_neu = X.copy()
        winkel = {}
        for session in info.session.iloc[test].unique():
            hier = np.flatnonzero(info.session == session)
            anderer_tag = np.flatnonzero((info.person == info.person.iloc[hier[0]]) & (info.session != session))
            drehung, _ = Rotation.align_vectors(sensorlage(X, anderer_tag, kanaele, pos),
                                                sensorlage(X, hier, kanaele, pos))
            winkel[session] = np.degrees(drehung.magnitude())
            drehe(X_neu, hier, kanaele, pos, drehung)
        session_von = info.groupby("clip_id").session.first()
        treffer = {}
        for name, daten in [("vorher", X), ("zurueckgedreht", X_neu)]:
            _, v = bewerte("Random Forest", berechne_merkmale(daten, kanaele), info, [(train, test)])
            treffer[name] = (v.wahr == v.vorhergesagt).groupby(v.clip_id.map(session_von).to_numpy()).agg(["sum", "size"])
        for session, grad in winkel.items():
            zeilen.append({"test_sitzung": session, "verdreht_grad": grad,
                           "clips": treffer["vorher"].loc[session, "size"],
                           "richtig_vorher": treffer["vorher"].loc[session, "sum"],
                           "richtig_zurueckgedreht": treffer["zurueckgedreht"].loc[session, "sum"]})
    tabelle = pd.DataFrame(zeilen)
    tabelle.round(1).to_csv(ziel / "e5_zurueckgedreht.csv", index=False)
    summe = tabelle[["clips", "richtig_vorher", "richtig_zurueckgedreht"]].sum()
    print(f"E5  Sensor {pos} zurückgedreht: {summe.richtig_zurueckgedreht / summe.clips:.0%} statt "
          f"{summe.richtig_vorher / summe.clips:.0%} der Clips erkannt")


def e6_dreh_test(X, info, kanaele, ziel):
    """E6: Dreh-Test (Random Forest, Gehen, Segment-Split).

    Trainiert wird wie immer. Nur im Test drehen wir jeden Sensor am Computer um einen festen Winkel
    in eine zufällige Richtung, so als hätte man ihn neu und etwas anders angelegt. Der Gang ist exakt
    derselbe. Wird das Ergebnis trotzdem schlechter, erkennt das Modell den Sitz und nicht nur den Gang.
    Die Beträge ändern sich beim Drehen nicht, ihr Ergebnis muss gleich bleiben.
    """
    folds = segment_folds(info)
    positionen = [p for p in config.POSITIONEN if f"{p}_acc_x" in kanaele]
    saetze = ["alle", "nur_mittelwerte", "nur_betraege"]
    modelle = {}
    for satz in saetze:
        merkmale = berechne_merkmale(X, kanaele, satz)
        modelle[satz] = [erstelle_modell("Random Forest").fit(merkmale.iloc[train], info.person.iloc[train])
                         for train, _ in folds]
    zeilen = []
    for grad in config.DREHWINKEL:
        for wiederholung in range(1 if grad == 0 else config.N_DREHUNGEN):
            rng = np.random.default_rng(config.SEED + wiederholung)
            X_neu = X.copy()
            for session in info.session.unique():              # ein Sensor wird pro Sitzung einmal angelegt
                hier = np.flatnonzero(info.session == session)
                for pos in positionen:
                    richtung = rng.normal(size=3)
                    richtung /= np.linalg.norm(richtung)
                    drehe(X_neu, hier, kanaele, pos, Rotation.from_rotvec(np.radians(grad) * richtung))
            for satz in saetze:
                merkmale = berechne_merkmale(X_neu, kanaele, satz)
                for modell, (_, test) in zip(modelle[satz], folds):
                    clips = info.clip_id.iloc[test]
                    vorher = clip_entscheidung(modell.predict_proba(merkmale.iloc[test]), clips, modell.classes_)
                    wahr = info.iloc[test].groupby("clip_id").person.first().loc[vorher.index]
                    zeilen.append({"grad": grad, "merkmale": satz, "f1_clip": f1_score(
                        wahr, vorher, average="macro", labels=sorted(wahr.unique()), zero_division=0)})
    e6 = pd.DataFrame(zeilen).groupby(["merkmale", "grad"]).f1_clip.agg(["mean", "std"]).reset_index()
    e6.round(3).to_csv(ziel / "e6_dreh_test.csv", index=False)
    ax = e6.pivot(index="grad", columns="merkmale", values="mean")[saetze].plot(
        marker="o", color=FARBEN, figsize=(9, 4.5))
    ax.set(ylim=(0, 1.05), ylabel="Macro-F1 pro Clip", xlabel="Sensoren im Test verdreht um (Grad)",
           title="E6: Gleicher Gang, anderer Sensorsitz (Random Forest)")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(ziel / "e6_dreh_test.png", dpi=150)
    plt.close()
    for satz in saetze:
        werte = e6[e6.merkmale == satz]
        print(f"E6  {satz:16s} " + "  ".join(f"{g}°: {m:.2f}" for g, m in zip(werte.grad, werte["mean"])))


if __name__ == "__main__":
    main()
