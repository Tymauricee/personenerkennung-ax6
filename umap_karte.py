"""UMAP-Karte: Jedes Fenster wird ein Punkt, ähnliche Fenster liegen nah beieinander.

    python umap_karte.py          echte Daten aus config.DATEN_ORDNER -> ergebnisse/echt/
    python umap_karte.py --demo   künstliche Daten (vorher: python beispieldaten.py) -> ergebnisse/demo/

Ein Fenster hat 192 Merkmale, das kann man nicht zeichnen. UMAP macht daraus zwei Zahlen (x, y).
UMAP sieht dabei nur die Merkmale, nie Aktivität oder Person. Die Farben kommen erst beim Zeichnen dazu.
Vorsicht beim Lesen: Die Achsen haben keine Einheit, und der Abstand zwischen weit entfernten Gruppen
bedeutet wenig. Deshalb messen wir zusätzlich in den 192 Merkmalen nach (nachbarn_gleich, vertausch_test).

Karte 1  alle Aktivitäten mit genug Fenstern, Farbe = Aktivität
Karte 2  nur Gehen, Farbe = Person und, falls die Datei PROBANDEN existiert, Größe und aktive Tage
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from scipy.stats import rankdata
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler

import config
from fenster import schneide_fenster
from laden import lade_segmente
from merkmale import berechne_merkmale

PROBANDEN = "data/probanden.csv"   # Spalten person, groesse_cm, aktive_tage (wird nie committet)
MIN_FENSTER = 100                  # Aktivitäten mit weniger Fenstern werden nicht gezeichnet
N_NACHBARN = 30                    # so viele ähnliche Fenster berücksichtigt UMAP pro Punkt
K = 15                             # so viele ähnlichste Fenster zählt nachbarn_gleich
FARBEN = [*plt.cm.tab20.colors, "black", "gold"]                       # 22 Farben, eine pro Person
VERLAUF = ListedColormap(plt.cm.Blues(np.linspace(0.25, 1, 256)))      # hell -> dunkel, ohne fast weiße Töne


def skaliere(merkmale):
    """Alle Merkmale auf eine gemeinsame Skala bringen, sonst zählen nur die mit großen Zahlen."""
    return StandardScaler().fit_transform(merkmale)


def karte(Z):
    """192 Merkmale -> 2 Zahlen pro Fenster. Fester Zufallswert, damit jede Karte gleich aussieht."""
    from umap import UMAP          # erst hier, weil das Laden einige Sekunden dauert
    return UMAP(n_neighbors=N_NACHBARN, min_dist=0.3, random_state=config.SEED).fit_transform(Z)


def nachbarn_gleich(Z, gruppe, gesperrt, k=K):
    """Anteil der k ähnlichsten Fenster, die zur selben Gruppe gehören (gemessen in den 192 Merkmalen).

    Fenster mit demselben Wert in gesperrt zählen nicht als Nachbarn. Ohne diese Sperre wären die
    ähnlichsten Fenster oft die direkten, überlappenden Nachbarfenster, und der Anteil wäre zu hoch.
    """
    gruppe, gesperrt = np.asarray(gruppe), np.asarray(gesperrt)
    abstand = pairwise_distances(Z)
    abstand[gesperrt[:, None] == gesperrt[None, :]] = np.inf
    naechste = np.argsort(abstand, axis=1)[:, :k]
    return (gruppe[naechste] == gruppe[:, None]).mean()


def vertausch_test(Z, personen, werte, n=9999, seed=config.SEED):
    """Gibt es einen Verlauf, gehen also z. B. ähnlich große Personen auch ähnlich? (Mantel-Test)

    Verglichen werden Personen, nicht Fenster: Für jedes Personenpaar der Unterschied in den Merkmalen
    und der Unterschied im Wert (z. B. Größe). rho nahe 0 heißt: kein Zusammenhang. Dann vertauschen
    wir die Werte n-mal zufällig zwischen den Personen. p sagt, wie oft der Zufall allein einen
    mindestens so starken Zusammenhang ergibt.
    """
    mittel = pd.DataFrame(Z).groupby(np.asarray(personen)).mean()
    werte = werte.reindex(mittel.index).astype(float)
    bekannt = werte.notna().to_numpy()
    y = werte.to_numpy()[bekannt]
    paare = np.triu_indices(len(y), 1)
    rang_gang = rankdata(pairwise_distances(mittel[bekannt])[paare])
    unterschied = np.abs(y[:, None] - y[None, :])

    def rho(reihenfolge):
        return np.corrcoef(rang_gang, rankdata(unterschied[np.ix_(reihenfolge, reihenfolge)][paare]))[0, 1]

    rng = np.random.default_rng(seed)
    echt = rho(np.arange(len(y)))
    zufall = [rho(rng.permutation(len(y))) for _ in range(n)]
    return echt, (np.sum(np.array(zufall) >= echt - 1e-12) + 1) / (n + 1), len(y)


def zeichne(xy, farbe, titel, datei):
    """Zeichnet eine Karte. farbe: Text (Gruppen, eine Farbe je Gruppe) oder Zahl (Verlauf hell -> dunkel)."""
    fig, ax = plt.subplots(figsize=(8, 7))
    farbe = pd.Series(farbe).reset_index(drop=True)
    if farbe.dtype.kind == "f":
        ax.scatter(*xy[farbe.isna()].T, s=6, color="#dddddd")          # Wert unbekannt
        punkte = ax.scatter(*xy[farbe.notna()].T, s=8, c=farbe.dropna(), cmap=VERLAUF)
        fig.colorbar(punkte, ax=ax)
    else:
        for i, gruppe in enumerate(farbe.value_counts().index):
            ax.scatter(*xy[farbe == gruppe].T, s=8, color=FARBEN[i % len(FARBEN)], label=gruppe)
        ax.legend(markerscale=2, fontsize=8, ncol=1 + farbe.nunique() // 12, frameon=False)
    ax.set(title=titel, xticks=[], yticks=[])
    plt.tight_layout()
    plt.savefig(datei, dpi=150)
    plt.close()


def main():
    demo = "--demo" in sys.argv
    ziel = Path(config.ERGEBNIS_ORDNER) / ("demo" if demo else "echt")
    ziel.mkdir(parents=True, exist_ok=True)
    segmente, _ = lade_segmente(config.DEMO_ORDNER if demo else config.DATEN_ORDNER)
    X, info = schneide_fenster(segmente)
    merkmale = berechne_merkmale(X, list(segmente[0]["daten"].columns))

    haeufig = (info.groupby("aktivitaet").person.transform("size") >= MIN_FENSTER).to_numpy()
    info1, Z1 = info[haeufig], skaliere(merkmale[haeufig])
    zeichne(karte(Z1), info1.aktivitaet, "Karte 1: Aktivitäten", ziel / "umap_aktivitaeten.png")
    print(f"Karte 1  {len(info1)} Fenster, {info1.aktivitaet.nunique()} Aktivitäten. Von den {K} ähnlichsten "
          f"Fenstern ANDERER Personen zeigen {nachbarn_gleich(Z1, info1.aktivitaet, info1.person):.0%} "
          "dieselbe Aktivität")

    gehen = (info.aktivitaet == config.HAUPT_AKTIVITAET).to_numpy()
    info2, Z2 = info[gehen], skaliere(merkmale[gehen])
    xy2 = karte(Z2)
    zeichne(xy2, info2.person, "Karte 2: Personen beim Gehen", ziel / "umap_personen.png")
    print(f"Karte 2  {len(info2)} Fenster, {info2.person.nunique()} Personen. Von den {K} ähnlichsten Fenstern "
          f"ANDERER Gehstrecken gehören {nachbarn_gleich(Z2, info2.person, info2.segment_id):.0%} "
          "zur selben Person")

    if demo or not Path(PROBANDEN).exists():
        return
    probanden = pd.read_csv(PROBANDEN).set_index("person")
    for spalte, titel in [("groesse_cm", "Größe in cm"), ("aktive_tage", "aktive Tage pro Woche")]:
        zeichne(xy2, info2.person.map(probanden[spalte]).astype(float), f"Karte 2: {titel}",
                ziel / f"umap_{spalte}.png")
        rho, p, n = vertausch_test(Z2, info2.person, probanden[spalte])
        print(f"Verlauf  {titel}: rho = {rho:+.2f}, p = {p:.2f} ({n} Personen)")


if __name__ == "__main__":
    main()
