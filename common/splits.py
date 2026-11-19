"""
Where the river is cut into test pieces and folds.

One station for all five scenes, so a cut is a kilometre of river and holds in
every scene that covers it. That matters because the scenes are the same
ground photographed again, the three mapped ones included: their 26 km lie
inside the 68 km of the two Vantor scenes, at km 40.4 to 66.6. A kilometre
that was training in one scene and test in another would put the same boulders
on both sides.

Three groups, so that every fold sees all three kinds of ground and the test
pieces are spread over them:

    vantor_soft     up to km 40.4, the two Vantor scenes alone, soft image
    shared_soft     40.4 to the seam at 47.5, all five scenes, soft image
    shared_sharp    from the seam downstream, sharp image, all five scenes
                    except the last 1.8 km, which only Vantor reaches

Ten test pieces of 1 km. The first one is the kilometre at 61.4, the upstream
end of the block the first training was tested on, so that the two trainings
can still be read against each other on ground both of them held out. The
other nine are drawn at random, one out of each equal share of a group, so
that they do not clump. Every piece takes 200 m on each side with it, a little
more than one tile width, so that no training tile holds ground from inside a
piece.

The rest is cut into blocks of 2 km and each block goes to the fold that holds
the fewest labels so far, within its group. Blocks, not kilometres, because the
groups differ in how many boulders a kilometre carries.

The result is written to `splits.json` and read from there. It is not
recomputed on the fly: a different seed or a redrawn corridor would move the
test set silently, and then nothing measured before would be comparable.
"""
import json

import numpy as np
import pandas as pd

import config

STEP = 0.1                  # km, the resolution every range is handled at
MIN_LABELS = 10             # a test piece with fewer labels is not drawn
GROUPS = ("vantor_soft", "shared_soft", "shared_sharp")
N_TEST = {"vantor_soft": 4, "shared_soft": 2, "shared_sharp": 3}
FIXED = {"from": config.OLD_TEST[0],
         "to": round(config.OLD_TEST[0] + config.TEST_PIECE, 2),
         "group": "shared_sharp"}


def group_of(km):
    """
    What a kilometre carries and how sharp it is.

    The three mapped scenes start at `config.MAPPED[0]`, the imagery turns
    sharp at the seam. The last 1.8 km, where the mapped scenes have ended
    again, stay with the sharp group: the image there is the same.
    """
    km = np.asarray(km, float)
    return np.where(km < config.MAPPED[0], GROUPS[0],
                    np.where(km < config.VANTOR_SEAM, GROUPS[1], GROUPS[2]))


def stations(min_d=None):
    """every label of every scene with its station and group"""
    from common import geo, labels, station      # only needed while building

    min_d = min_d or config.MIN_DIAMETER
    rows = []
    for scene in config.ALL_SCENES:
        if config.reach_of(scene) == "vantor":
            g = labels.load(scene, min_d=min_d)
        else:
            g = geo.load_outlines(scene, nov=True, min_d=min_d)
        km = station.km_of(g.geometry)
        rows.append(pd.DataFrame({"scene": scene, "km": km,
                                  "group": group_of(km)}))
    return pd.concat(rows, ignore_index=True)


def _edges():
    from common import station
    return 0.0, round(station.length(), 1)


def _bounds(group):
    """the stretch one group covers"""
    lo, hi = _edges()
    if group == GROUPS[0]:
        return max(lo, config.VANTOR_CUT), config.MAPPED[0]
    if group == GROUPS[1]:
        return config.MAPPED[0], config.VANTOR_SEAM
    return config.VANTOR_SEAM, hi


def _count(table, a, b):
    return int(((table.km >= a) & (table.km < b)).sum())


def _free(taken, a, b):
    buf = config.TEST_BUFFER
    return not any(a - buf < t[1] and b + buf > t[0] for t in taken)


def _draw_one(table, taken, starts, rng):
    """the first free start in a shuffled stretch, or nothing if none fits"""
    starts = list(starts)
    rng.shuffle(starts)
    for a in starts:
        b = a + config.TEST_PIECE
        if _free(taken, a, b) and _count(table, a, b) >= MIN_LABELS:
            return float(a)
    return None


def draw_test(table, seed=None):
    rng = np.random.default_rng(seed if seed is not None else config.SPLIT_SEED)
    pieces = [dict(FIXED)]
    taken = [(FIXED["from"], FIXED["to"])]

    def add(a, group):
        b = a + config.TEST_PIECE
        pieces.append({"from": round(a, 2), "to": round(b, 2), "group": group})
        taken.append((a, b))

    for group, n in N_TEST.items():
        lo, hi = _bounds(group)
        starts = np.arange(lo, hi - config.TEST_PIECE, STEP)
        if group == GROUPS[0]:                # post has no image in the gap
            starts = starts[(starts + config.TEST_PIECE <= config.VANTOR_GAP[0])
                            | (starts >= config.VANTOR_GAP[1])]
        drawn = 0
        # one piece out of each equal share of the group, so they do not clump
        for part in np.array_split(starts, n):
            a = _draw_one(table, taken, part, rng)
            if a is not None:
                add(a, group)
                drawn += 1
        while drawn < n:                      # a share that had no room left
            a = _draw_one(table, taken, starts, rng)
            if a is None:
                raise RuntimeError(f"{group}: only {drawn} of {n} test pieces fit")
            add(a, group)
            drawn += 1
    return pieces


def _runs(pieces):
    """the stretches left over once the test pieces and their buffers are gone"""
    lo, hi = _edges()
    buf = config.TEST_BUFFER
    blocked = [(p["from"] - buf, p["to"] + buf) for p in pieces]
    grid = np.arange(lo, hi, STEP)
    free = np.ones(grid.shape, bool)
    for a, b in blocked:
        free &= ~((grid >= a - STEP / 2) & (grid < b))
    out, start = [], None
    for i, ok in enumerate(free):
        if ok and start is None:
            start = grid[i]
        if not ok and start is not None:
            out.append((start, grid[i]))
            start = None
    if start is not None:
        out.append((start, hi))
    return out


def _split_at_groups(runs):
    """no block may straddle two groups, or its balance would mean nothing"""
    cuts = (config.MAPPED[0], config.VANTOR_SEAM)
    out = []
    for a, b in runs:
        edges = [a] + [c for c in cuts if a < c < b] + [b]
        out += list(zip(edges[:-1], edges[1:]))
    return out


def cut_blocks(table, pieces):
    blocks = []
    for a, b in _split_at_groups(_runs(pieces)):
        n = max(1, int(round((b - a) / config.BLOCK)))
        for x, y in zip(np.linspace(a, b, n + 1)[:-1],
                        np.linspace(a, b, n + 1)[1:]):
            blocks.append({"from": round(float(x), 2), "to": round(float(y), 2),
                           "group": str(group_of([(x + y) / 2])[0]),
                           "n": _count(table, x, y)})
    return blocks


def assign(blocks, n_folds=None):
    """each block to the fold that is smallest in its group so far"""
    n_folds = n_folds or config.N_FOLDS
    names = [f"fold{i + 1}" for i in range(n_folds)]
    load = {g: dict.fromkeys(names, 0) for g in GROUPS}
    for b in sorted(blocks, key=lambda b: -b["n"]):
        pot = load[b["group"]]
        pick = min(names, key=lambda f: (pot[f], f))
        b["fold"] = pick
        pot[pick] += b["n"]
    return blocks


def build(seed=None, verbose=True):
    table = stations()
    pieces = draw_test(table, seed)
    for p in pieces:
        p["n"] = _count(table, p["from"], p["to"])
    blocks = assign(cut_blocks(table, pieces))
    out = {"seed": int(seed if seed is not None else config.SPLIT_SEED),
           "piece_km": config.TEST_PIECE, "buffer_km": config.TEST_BUFFER,
           "block_km": config.BLOCK, "folds": config.N_FOLDS,
           "seam_km": config.VANTOR_SEAM, "mapped_km": list(config.MAPPED),
           "test": pieces, "blocks": blocks}
    config.SPLITS.write_text(json.dumps(out, indent=1), encoding="utf-8")
    if verbose:
        print(f"{len(pieces)} test pieces, {len(blocks)} blocks -> {config.SPLITS}")
    return out


def read():
    if not config.SPLITS.exists():
        return build(verbose=False)
    return json.loads(config.SPLITS.read_text(encoding="utf-8"))


def label(km, split=None):
    """test, fold1 to fold4, or buffer for the ground next to a test piece"""
    split = split or read()
    km = np.atleast_1d(np.asarray(km, float))
    out = np.full(km.shape, "buffer", dtype=object)
    for b in split["blocks"]:
        out[(km >= b["from"]) & (km < b["to"])] = b["fold"]
    for p in split["test"]:
        out[(km >= p["from"]) & (km < p["to"])] = "test"
    return out if out.size > 1 else out[0]


def summary(split=None):
    split = split or read()
    rows = []
    for b in split["blocks"]:
        rows.append({**b, "kind": b["fold"]})
    for p in split["test"]:
        rows.append({**p, "kind": "test", "fold": "test"})
    df = pd.DataFrame(rows)
    df["km"] = df["to"] - df["from"]
    return df


def fold_names(split=None):
    split = split or read()
    return [f"fold{i + 1}" for i in range(split["folds"])]


def sets(index, fold, split=None):
    """
    Training and validation tiles for one fold.

    Validation is that fold, training is the other folds. A training tile that
    sits closer than the buffer to a validation block is left out, because a
    tile is 128 m wide and would otherwise carry ground from inside the fold it
    is being measured on. Test pieces and the ground next to them are in
    neither.
    """
    split = split or read()
    buf = split["buffer_km"]
    near = [(b["from"] - buf, b["to"] + buf) for b in split["blocks"]
            if b["fold"] == fold]

    labelled = index[index.n_inner > 0]
    val = labelled[labelled.fold == fold]
    train = labelled[labelled.fold.isin([f for f in fold_names(split)
                                         if f != fold])]
    drop = np.zeros(len(train), bool)
    for a, b in near:
        drop |= ((train.km >= a) & (train.km < b)).values
    return train[~drop].name.tolist(), val.name.tolist()


def test_tiles(index):
    labelled = index[index.n_inner > 0]
    return labelled[labelled.fold == "test"].name.tolist()
