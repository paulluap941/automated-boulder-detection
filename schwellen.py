"""
Die Kennzahlen des Endmodells ab einer Blockgroesse, nicht je Band.

Gleiche Regel wie in 04_combine, gleiche Teststuecke, gleicher Bootstrap ueber
die zehn Stuecke. Fuer jede Schwelle: Recall, Precision und AP, jeweils nur auf
den Objekten ab dieser Groesse, mit dem 95-Prozent-Intervall.
"""
import json
import sys

import numpy as np
import pandas as pd

import config
from common import combine, crops, evaluate, predictions, splits, tiles

predictions.use(config.PREDICTIONS)
MODELS = ["cellpose_unet", "cellpose_sam", "maskrcnn"]
GATE = 10.0
CUTS = [3.5, 5.0, 6.0, 8.0, 10.0, 15.0]
DRAWS = 2000

idx = pd.DataFrame(tiles.read_index(config.ARCHIVE / "index.json"))
place = idx.set_index("name")
test_names = splits.test_tiles(idx)
print(f"{len(test_names)} Kacheln, {int(place.loc[test_names].n_inner.sum())} Umrisse",
      flush=True)


def rule(name):
    rasters = [predictions.load(f"{m}_full", "test", name) for m in MODELS]
    labels, who = combine.agree_with_members(rasters)
    d = evaluate.diameter_m(labels, config.RES)
    taken = [i + 1 for i, g in enumerate(who) if len(g) >= 2 or d[i] >= GATE]
    return evaluate.drop_small(
        np.where(np.isin(labels, taken), labels, 0).astype(np.uint16),
        config.RES, config.MIN_DIAMETER)


scored = {}
for k, name in enumerate(test_names):
    img, true, valid = crops.read_tile(name, config.ARCHIVE)
    scored[name] = evaluate.score(*predictions.scored(rule(name), true, valid))
    if (k + 1) % 50 == 0:
        print(f"  {k + 1} Kacheln", flush=True)


def ab(scores, cut):
    """Recall, Precision und AP auf den Objekten ab `cut` Meter."""
    found = np.array([x for s in scores for x in s["d_true"]])
    mapped = np.array([x for s in scores for x in s["d_true_all"]])
    right = np.array([x for s in scores for x in s["d_pred"]])
    drawn = np.array([x for s in scores for x in s["d_pred_all"]])
    tp = int(np.sum(found >= cut))
    fn = int(np.sum(mapped >= cut)) - tp
    fp = int(np.sum(drawn >= cut)) - int(np.sum(right >= cut))
    return dict(mapped=int(np.sum(mapped >= cut)), found=tp,
                drawn=int(np.sum(drawn >= cut)),
                right=int(np.sum(right >= cut)),
                recall=tp / max(tp + fn, 1),
                precision=int(np.sum(right >= cut)) / max(int(np.sum(drawn >= cut)), 1),
                ap=tp / max(tp + fp + fn, 1))


pieces = splits.read()["test"]


def piece_of(name):
    km = place.loc[name, "km"]
    return min(range(len(pieces)),
               key=lambda k: max(pieces[k]["from"] - km, km - pieces[k]["to"], 0.0))


clusters = {}
for name in test_names:
    clusters.setdefault(piece_of(name), []).append(scored[name])
keys = sorted(clusters)

rng = np.random.default_rng(0)
zieh = []
for _ in range(DRAWS):
    pick = rng.integers(0, len(keys), len(keys))
    rows = [s for i in pick for s in clusters[keys[i]]]
    zieh.append([[ab(rows, c)[k] for k in ("recall", "precision", "ap")]
                 for c in CUTS])
zieh = np.array(zieh)                      # Ziehung, Schwelle, Kennzahl
lo = np.percentile(zieh, 2.5, axis=0)
hi = np.percentile(zieh, 97.5, axis=0)

alle = [scored[n] for n in test_names]
out = []
for i, c in enumerate(CUTS):
    w = ab(alle, c)
    out.append(dict(ab_m=c, kartiert=w["mapped"], gefunden=w["found"],
                    recall=round(w["recall"], 3),
                    recall_lo=round(lo[i, 0], 3), recall_hi=round(hi[i, 0], 3),
                    gezeichnet=w["drawn"], richtig=w["right"],
                    precision=round(w["precision"], 3),
                    prec_lo=round(lo[i, 1], 3), prec_hi=round(hi[i, 1], 3),
                    ap=round(w["ap"], 3),
                    ap_lo=round(lo[i, 2], 3), ap_hi=round(hi[i, 2], 3)))
tab = pd.DataFrame(out).set_index("ab_m")
print()
print(tab.to_string())
tab.to_csv(config.RESULTS / "schwellen.csv")
print("\n->", config.RESULTS / "schwellen.csv")
