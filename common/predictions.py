"""
Keeping predicted masks and looking at them.

The models cannot share an environment, so each one writes its tiles here and
the comparison reads them back. That is also what lets the comparison draw all
of them over the same tile.

In the overlays green is a hit, orange a false positive and red a boulder that
was missed, so a glance says what kind of mistake was made and not only that
one was.
"""
import numpy as np

import config
from common import evaluate


_ROOT = None


def use(root):
    """where the masks of this run are kept, so two runs never mix"""
    global _ROOT
    _ROOT = root


def folder(model, part):
    return (_ROOT or config.PREDICTIONS) / model / part


def save(model, part, name, labels):
    out = folder(model, part)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{name}.npz", labels=labels.astype(np.uint16))


def load(model, part, name):
    with np.load(folder(model, part) / f"{name}.npz") as f:
        return f["labels"]


def have(model, part, name):
    return (folder(model, part) / f"{name}.npz").exists()


def scored(pred, true, valid):
    """both rasters cut down to what counts: the corridor and the inner region"""
    keep = valid.astype(bool) & evaluate.inner_mask(true.shape)
    return evaluate.restrict(pred, keep), evaluate.restrict(true, keep)


def stretch(image, percentile=None):
    lo, hi = np.percentile(image[image > 0], percentile or config.PERCENTILE)
    return np.clip((image - lo) / max(hi - lo, 1), 0, 1)


def overlay(ax, image, pred, true, threshold=0.5):
    """one tile with its outlines, returns the hit, false and missed counts"""
    pairs, tp, fp, fn = evaluate.match(pred, true, threshold)
    hit = [i for i, _, _ in pairs]
    found = [j for _, j, _ in pairs]

    def rest(labels, taken):
        return [i for i in range(1, int(labels.max()) + 1) if i not in taken]

    ax.imshow(stretch(image), cmap="gray")
    for labels, ids, colour in ((pred, hit, "lime"),
                                (pred, rest(pred, hit), "orange"),
                                (true, rest(true, found), "red")):
        if ids:
            ax.contour(np.isin(labels, ids), levels=[0.5], colors=colour,
                       linewidths=0.9)
    ax.contour(evaluate.inner_mask(image.shape), levels=[0.5], colors="white",
               linewidths=0.6, linestyles="dashed")
    ax.set_xticks([])
    ax.set_yticks([])
    return tp, fp, fn
