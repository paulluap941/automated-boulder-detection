"""
Combining several label rasters of the same tile into one.

Every object of every raster is a candidate. Candidates that overlap above the
threshold form a group, and a group becomes an object once enough rasters are
in it. The outline is the pixel majority of the group, so a shape nobody drew
is never invented.

Used twice: over the four fold models of one architecture, and then over the
architectures.
"""
import numpy as np

import config
from common import evaluate


def groups(rasters, threshold=0.5):
    """objects the rasters agree on, as a list of {raster index: object id}"""
    ious = [[evaluate.iou_matrix(a, b) for b in rasters] for a in rasters]
    taken = [set() for _ in rasters]
    out = []
    for first, labels in enumerate(rasters):
        for i in range(1, int(labels.max()) + 1):
            if i in taken[first]:
                continue
            group = {first: i}
            for other in range(len(rasters)):
                if other == first or not ious[first][other].size:
                    continue
                row = ious[first][other][i - 1]
                j = int(np.argmax(row)) + 1
                if row[j - 1] >= threshold and j not in taken[other]:
                    group[other] = j
            for who, which in group.items():
                taken[who].add(which)
            out.append(group)
    return out


def fuse(rasters, found, support):
    """the groups at least `support` rasters are in, pixels by majority"""
    out = np.zeros(rasters[0].shape, np.uint16)
    new_id = 0
    for group in found:
        if len(group) < support:
            continue
        votes = sum((rasters[w] == i).astype(np.uint8) for w, i in group.items())
        # an object whose pixels are all taken by an earlier one is dropped,
        # an empty id would break the matching later on
        free = (2 * votes >= len(group)) & (out == 0)
        if free.any():
            new_id += 1
            out[free] = new_id
    return out


def agree(rasters, support):
    return fuse(rasters, groups(rasters), support)


def agree_with_members(rasters):
    """
    The same fusion at one vote, plus who stood behind each object.

    Groups are taken best supported first, so an object several rasters agree
    on claims its pixels before one that only a single raster drew. Selecting
    the objects with at least n members then gives what fusing at support n
    gives, and one run answers every support level instead of one.
    """
    found = sorted(groups(rasters), key=lambda g: -len(g))
    out = np.zeros(rasters[0].shape, np.uint16)
    members = []
    for group in found:
        stack = sum((rasters[w] == i).astype(np.uint8) for w, i in group.items())
        free = (2 * stack >= len(group)) & (out == 0)
        if free.any():
            members.append(sorted(group))
            out[free] = len(members)
    return out, members


def pick(labels, members, support=2, gate=None, res=None, min_d=None):
    """
    The rule the folds settled, applied to an already fused tile: an object
    counts when `support` of the rasters drew it, and from `gate` metres
    upwards a single raster is enough. Objects below `min_d` are dropped.
    """
    res = res or config.RES
    min_d = min_d or config.MIN_DIAMETER
    d = evaluate.diameter_m(labels, res)
    keep = [i + 1 for i, who in enumerate(members)
            if len(who) >= support or (gate is not None and d[i] >= gate)]
    out = np.where(np.isin(labels, keep), labels, 0).astype(np.uint16)
    return evaluate.drop_small(out, res, min_d)


def vote(rasters, support=2, gate=None, res=None, min_d=None):
    """The same rule starting from the separate rasters."""
    labels, members = agree_with_members(rasters)
    return pick(labels, members, support, gate, res, min_d), members
