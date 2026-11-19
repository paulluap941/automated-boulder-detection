"""
Two figures for the report that the notebooks only show on screen.

`schnitt.png` is the split along the river, one bar per scene, redrawn with
group names that say what the ground is instead of the short keys used in the
code. `kacheln.png` shows what a tile is: the grid of 1024 px tiles over a
stretch of corridor on the left, and two of them with their labels on the
right.

    python bilder.py
"""
import json

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from shapely import contains_xy

import config
from common import crops, labels, splits, station, tiles

AUS = config.ROOT / "image" if hasattr(config, "ROOT") else None
if AUS is None:
    from pathlib import Path
    AUS = Path(__file__).resolve().parent / "image"

COLOURS = {"fold1": "#4c72b0", "fold2": "#dd8452", "fold3": "#55a868",
           "fold4": "#c44e52", "test": "black", "buffer": "0.75"}
KINDS = list(COLOURS)
NAMEN = {"vantor_soft": "Vantor blurred",
         "shared_soft": "Vantor blurred, shared",
         "shared_sharp": "Vantor sharp, shared"}

ZOOM_KM = 55.0          # km, hier wird das Kachelgitter gezeigt
ZOOM_HALB = 420.0       # m, halbe Kantenlaenge


def schnitt(split, xy, km):
    """Der Schnitt entlang des Flusses, eine Leiste je Szene."""
    laenge = station.length()
    bands = ((0, config.MAPPED[0], "vantor_soft"),
             (config.MAPPED[0], config.VANTOR_SEAM, "shared_soft"),
             (config.VANTOR_SEAM, laenge, "shared_sharp"))
    grid = np.arange(0, laenge, 0.02)
    code = np.array([KINDS.index(k) for k in splits.label(grid, split)], float)

    def gedeckt(scene):
        area = (labels.checked_area(scene) if scene in config.VANTOR
                else gpd.read_file(config.corridor(scene))
                .to_crs(config.CRS).union_all())
        hier = tiles.labelled(scene)[1]
        out = np.zeros(grid.shape, bool)
        out[np.clip(np.searchsorted(
            grid, km[contains_xy(area, xy[:, 0], xy[:, 1])]),
            0, len(grid) - 1)] = True
        out &= (grid >= hier.min()) & (grid <= hier.max())
        if scene == "vantor_post":
            out &= ~((grid > config.VANTOR_GAP[0])
                     & (grid < config.VANTOR_GAP[1]))
        return out

    fig, axes = plt.subplots(len(config.ALL_SCENES) + 1, 1, figsize=(12, 5.2),
                             sharex=True)
    cmap = ListedColormap([COLOURS[k] for k in KINDS])
    norm = BoundaryNorm(np.arange(len(KINDS) + 1) - 0.5, len(KINDS))
    for ax, scene in zip(axes, config.ALL_SCENES):
        ax.imshow(np.where(gedeckt(scene), code, np.nan)[None, :],
                  aspect="auto", cmap=cmap, norm=norm,
                  interpolation="nearest", extent=(0, laenge, 0, 1))
        ax.set_yticks([])
        ax.set_ylabel(scene, rotation=0, ha="right", va="center", fontsize=9)

    ax = axes[-1]
    for a, b, name in bands:
        ax.axvspan(a, b, color="0.85" if name == "shared_soft" else "0.93")
        if b - a > 12:
            ax.text((a + b) / 2, 0.5, NAMEN[name], ha="center", va="center",
                    fontsize=8)
        else:
            # das mittlere Band ist zu schmal fuer seinen Namen
            ax.annotate(NAMEN[name], ((a + b) / 2, 0.75),
                        xytext=(0, 26), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8,
                        arrowprops=dict(arrowstyle="-", lw=0.8))
    ax.set_yticks([])
    ax.set_ylabel("ground", rotation=0, ha="right", va="center", fontsize=9)
    ax.set_xlabel("river kilometre, 0 is upstream")
    ax.set_xlim(0, laenge)
    axes[0].legend(
        handles=[plt.Rectangle((0, 0), 1, 1, facecolor=COLOURS[k],
                               edgecolor="0.5", label=k) for k in KINDS],
        ncol=len(KINDS), loc="lower center", bbox_to_anchor=(0.5, 1.2),
        fontsize=8, frameon=False)
    plt.tight_layout()
    datei = AUS / "schnitt.png"
    fig.savefig(datei, dpi=150)
    plt.close(fig)
    print("->", datei)


def kacheln(idx, xy, km):
    """Was eine Kachel ist: das Gitter am Fluss und zwei Kacheln von nahem."""
    mitte = xy[int(np.argmin(np.abs(km - ZOOM_KM)))]
    fenster = (mitte[0] - ZOOM_HALB, mitte[1] - ZOOM_HALB,
               mitte[0] + ZOOM_HALB, mitte[1] + ZOOM_HALB)

    hier = idx[idx.scene == "vantor_pre"].copy()
    kante = np.array(hier.bounds.tolist())
    drin = ((kante[:, 0] < fenster[2]) & (kante[:, 2] > fenster[0])
            & (kante[:, 1] < fenster[3]) & (kante[:, 3] > fenster[1]))
    hier = hier[drin]

    fig = plt.figure(figsize=(14.0, 5.6))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.6, 1.0, 1.0])
    links = fig.add_subplot(gs[:, 0])

    korridor = labels.checked_area("vantor_pre")
    gpd.GeoSeries([korridor], crs=config.CRS).plot(
        ax=links, facecolor="#cfe3f3", edgecolor="#3b7dbd", linewidth=0.8)
    for _, z in hier.iterrows():
        b = z.bounds
        links.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1],
                                      fill=False, edgecolor="#555555",
                                      linewidth=0.6))
    gezeigt = hier.nlargest(2, "n_inner")
    for _, z in gezeigt.iterrows():
        b = z.bounds
        links.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1],
                                      fill=False, edgecolor="#d62728",
                                      linewidth=2.0))
    links.set_xlim(fenster[0], fenster[2])
    links.set_ylim(fenster[1], fenster[3])
    links.set_xticks([])
    links.set_yticks([])
    links.set_aspect("equal")
    links.set_title("tiles of 1024 px over the corridor, 128 m of ground each,\n"
                    "neighbours overlap by 32 m", fontsize=10)

    for spalte, (_, z) in enumerate(gezeigt.iterrows()):
        bild, lab, corr = crops.read_tile(z["name"], config.ARCHIVE)
        gut = bild > 0
        lo, hi = np.percentile(bild[gut], config.PERCENTILE)
        for reihe, was in enumerate(("bild", "labels")):
            ax = fig.add_subplot(gs[reihe, spalte + 1])
            ax.imshow(np.clip((bild - lo) / max(hi - lo, 1), 0, 1), cmap="gray")
            if was == "labels":
                ax.contour(lab > 0, levels=[0.5], colors="red", linewidths=0.8)
                ax.contour(corr, levels=[0.5], colors="deepskyblue",
                           linewidths=0.8)
            ax.set_xticks([])
            ax.set_yticks([])
            if reihe == 0:
                ax.set_title(f"{z['name']}, {z['n_inner']} boulders",
                             fontsize=9)
            else:
                ax.set_xlabel("red: outlines, blue: edge of the corridor",
                              fontsize=8)
    fig.tight_layout()
    datei = AUS / "kacheln.png"
    fig.savefig(datei, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("->", datei)


def main():
    AUS.mkdir(parents=True, exist_ok=True)
    xy, km = station.grid()
    split = splits.read()
    idx = pd.DataFrame(tiles.read_index(config.ARCHIVE / "index.json"))
    schnitt(split, xy, km)
    kacheln(idx, xy, km)


if __name__ == "__main__":
    main()
