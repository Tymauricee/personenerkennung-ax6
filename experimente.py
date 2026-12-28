"""Führt die Experimente E1 bis E4 aus und speichert Tabellen und Grafiken.

    python experimente.py          echte Daten aus config.DATEN_ORDNER -> ergebnisse/echt/
    python experimente.py --demo   künstliche Daten (vorher: python beispieldaten.py) -> ergebnisse/demo/

E1  Welches Modell erkennt Personen am besten?             (Segment-Split: Gehstrecken)
E2  Wie stark hängt das Ergebnis vom Split ab?             (falscher Split bis Cross-Activity)
E3  Erkennt das Modell die Person oder nur die Sensorlage? (Merkmalssätze)
E4  Welche Sensorposition verrät die Person am besten?
E5  Erkennt das Modell eine Person an einem anderen Tag wieder? (Personen mit zwei Sitzungen)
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
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

import config
from fenster import (block_folds, cross_activity_split, kleinster_abstand, schneide_fenster,
                     segment_folds, sitzungs_folds, zufalls_folds)
from laden import lade_segmente
from merkmale import berechne_merkmale
from modelle import bewerte, zusammenfassen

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

    # --- E1: Modellvergleich (Gehen, Segment-Split) ------------------------------------------
    zeilen = []
    for modell in config.MODELLE:
        ergebnis, vorhersagen = bewerte(modell, merkmale_g, info_g, folds_g)
        zeilen.append({"modell": modell, **zusammenfassen(ergebnis)})
        if modell == "Random Forest":
            confusion_matrix(vorhersagen, "Random Forest, Gehen, alle Folds", ziel / "e1_confusion_rf.png")
            bericht_pro_person = classification_report(vorhersagen.wahr, vorhersagen.vorhergesagt,
                                                        output_dict=True, zero_division=0)
            pd.DataFrame(bericht_pro_person).T.round(3).to_csv(ziel / "e1_pro_person_rf.csv")
        print(f"E1  {modell:18s} F1 Clip {zeilen[-1]['f1_clip_mittel']:.3f}")
    e1 = pd.DataFrame(zeilen)
    e1.round(3).to_csv(ziel / "e1_modelle.csv", index=False)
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
    print(f"Fertig. Ergebnisse in {ziel}/")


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


if __name__ == "__main__":
    main()
