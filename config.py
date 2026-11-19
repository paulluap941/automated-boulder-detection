"""Paths and parameters. Everything that I had to decide on lives here."""
import os
from pathlib import Path

WINDOWS = os.name == "nt"


HERE = Path(__file__).resolve().parent

# the two machines this was developed on, tried in this order
_RAW = [r"C:\Users\pauls\Desktop\Potsdam_Master\Internship_Uni",
        "/DATA/schrepel/Internship_Uni"]
_OUT = [r"C:\Users\pauls\Desktop\Potsdam_Master\Internship_Uni\trishuli_netz_data",
        "/DATA/schrepel/trishuli_daten"]


def _path(variable, known, fallback):
    """the environment variable, else a known machine, else next to the code"""
    if os.environ.get(variable):
        return Path(os.environ[variable]).expanduser()
    for p in known:
        if Path(p).exists():
            return Path(p)
    return HERE / fallback


RAW = _path("TRISHULI_RAW", _RAW, "scenes")
DATA = _path("TRISHULI_DATA", _OUT, "data")

# the first training, kept only for the comparison on the one kilometre both
# of them held out
ARCHIVE_OLD = DATA / "archive_old"
MODELS_OLD = DATA / "models_old"
RESULTS_OLD = DATA / "results_old"
PREDICTIONS_OLD = DATA / "predictions_old"

PRETRAINED = DATA / "pretrained"     # the ImageGrains release, not trained here
LOGS = DATA / "logs"

# folder names are German, they come from the mapping project
OUTLINES = RAW / "ergebnisse"
MASKS = RAW / "masken_R"
VALLEY_AXIS = RAW / "talachse.gpkg"

CRS = "EPSG:32645"


# pan band, not pansharpened. correlation pan/pansharpened, three spots per
# scene: mar 0.90-0.95, feb 0.87-0.92, nov 0.59-0.70.
# ms files stay for a second luminance version, Vantor is RGB only.
SCENES = {
    "mar": {"pan": "03Mar2025_epsg32645.tif", "ms": "03Mar2025_pan_ms.tif",
            "res": 0.3271, "date": "2025-03-03"},
    "nov": {"pan": "04Nov2025_epsg32645.tif", "ms": "04Nov2025_pan_ms.tif",
            "res": 0.4659, "date": "2025-11-04"},
    "feb": {"pan": "05Feb2026_epsg32645.tif", "ms": "05Feb2026_pan_ms.tif",
            "res": 0.3516, "date": "2026-02-05"},
}
REFERENCE = "nov"

# before and after the 2026 flood. the files carry no acquisition dates and are
# in EPSG:4326, so the resolution is the ground pixel measured at the corridor.
# post starts at km 3.9, pre covers the whole axis.
VANTOR = {
    "vantor_pre": {"file": "neue_daten/vantor/pre_flood_clipped.tif", "res": 0.455},
    "vantor_post": {"file": "neue_daten/vantor/post_flood_clipped2.tif", "res": 0.355},
}


# one ground resolution for all scenes, otherwise 3.5 m is 7.5 / 10.7 / 10.0 px
# depending on the scene. at 0.25 a median boulder covers 4.6 cells on P2 and
# sits below the smallest default anchor, at 0.125 it is 9.3 cells.
RES = 0.125
TILE = 1024          # 128 m
OVERLAP = 256        # 32 m
INNER = TILE - OVERLAP

# corridor is 26 km long and about 90 m wide, so square tiles fit it badly:
# 35 % of a 1024 px tile is inside it, 22 % of a 2048 px one. outside is
# uninspected, not background. tiles below this share are skipped.
MIN_CORRIDOR = 0.05

# ring around each outline that also counts as inspected, for boulders that
# sit on or past the corridor edge
LABEL_BUFFER = 5.0

PERCENTILE = (2, 98)     # applied per crop on load, not baked into the tiles

# dropped before tiling, so never a label and never scored
MIN_DIAMETER = 3.5


# absolute kilometres, so a stretch of river is training or validation in all
# three scenes. per scene it would hit different ground, the reaches differ by
# several km (mar stops at 24.7, feb starts at 7.7).
TEST_FROM, TEST_TO = 20.9, 24.8
FOLD_EDGES = [7.5, 11.8, 15.0, 18.1, 20.9]
ALWAYS_TRAIN = [(0.0, 7.5), (24.8, 26.2)]


def image(scene, pansharp=False):
    return RAW / SCENES[scene]["ms" if pansharp else "pan"]


def corridor(scene):
    return MASKS / f"korridor_{scene}.gpkg"


def outlines(scene, nov=False):
    """nov=False is the scene's own system, nov=True is november's"""
    return OUTLINES / (f"{scene}_bloecke_nov.gpkg" if nov else f"{scene}_bloecke.gpkg")


def make_dirs():
    for p in (ARCHIVE, MODELS, RESULTS, LOGS):
        p.mkdir(parents=True, exist_ok=True)


def check_paths():
    if not RAW.exists():
        raise FileNotFoundError(
            f"no source data at {RAW}\n"
            f"set TRISHULI_RAW, or change the default at the top of config.py")
    missing = [p.name for p in
               [VALLEY_AXIS, MASKS, OUTLINES] + [image(s) for s in SCENES]
               if not p.exists()]
    if missing:
        raise FileNotFoundError(f"missing under {RAW}: {', '.join(missing)}")


# --- the training in this repository ---------------------------------------
# All five scenes together: the three mapped ones and both Vantor scenes, whose
# labels come from the first models plus the hand check.

ARCHIVE = DATA / "archive"
MODELS = DATA / "models"
RESULTS = DATA / "results"
PREDICTIONS = DATA / "predictions"
LABELS = DATA / "labels"
CHECK = DATA / "vantor"              # correction points and redrawn outlines
SPLITS = Path(__file__).parent / "splits.json"

# One station for all five scenes, measured inside the corridor and not on the
# drawn axis, because that axis covers only the 26 km that were mapped by hand
# while the imagery runs for 68 km of the same river. km 0 is upstream.
STATION_CELL = 10.0
VANTOR_AXIS = RAW / "neue_daten/vantor/talachse_vantor.gpkg"

# where the three mapped scenes reach on that station, the two ends of the
# drawn axis. feb starts at 47.8, the other two at 40.4.
MAPPED = (40.4, 66.6)

# the block that was the test set of the first training, on this station
OLD_TEST = (61.4, 65.3)

# where the hand check of post reaches. it started at km 7.3 and was carried
# up to the top of the reach afterwards, so the checked area now runs from the
# first kilometre. the split in splits.json was frozen with the old value and
# keeps it, test pieces are not allowed above VANTOR_CUT
POST_CHECK = 0.0
VANTOR_CUT = 7.3

# the orthophoto of post has no pixels between these two stations
VANTOR_GAP = (28.25, 44.30)

# where the imagery changes: downstream of it sharp, upstream of it blurred,
# measured in the hand check of vantor_pre
VANTOR_SEAM = 47.5

# test pieces and folds, see common/splits.py
TEST_PIECE = 1.0        # km, the length of one piece
TEST_BUFFER = 0.2       # km, dropped on both sides of every piece
BLOCK = 1.0             # km, the unit the rest is cut into. at 2 km the two
                        # short groups hold fewer blocks than there are folds
N_FOLDS = 4
SPLIT_SEED = 7

VANTOR_CRS_SOURCE = "EPSG:4326"


def folds_to_run(names):
    """
    The folds a run covers.

    `TRISHULI_FOLDS=fold1` cuts it down to the first fold, which is enough to
    settle the vote and the size gate and costs a quarter of the time. The
    remaining folds are the comparison number and can follow afterwards, since
    a fold whose result file is already there is skipped.
    """
    wanted = os.environ.get("TRISHULI_FOLDS")
    if not wanted:
        return names
    return [f for f in names if f in wanted.replace(" ", "").split(",")]


def vantor_outlines(scene):
    """training labels for one Vantor scene, written by common/labels.py"""
    return LABELS / f"bloecke_{scene}.gpkg"


def reach_of(scene):
    return "vantor" if scene.startswith("vantor") else "trishuli"


ALL_SCENES = list(SCENES) + list(VANTOR)
