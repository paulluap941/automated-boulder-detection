"""
Runs a model of the first training over the tiles of the second.

The kilometre at 61.4 was held out by the first training and is a test piece
here as well, so on that stretch both are honest and the two can be held
against each other on the same tiles with the same labels.
The masks land under `<architecture>_old`, next to the ones of the second
training, and `04_combine` reads them from there.

    python compare_stages.py maskrcnn
    python compare_stages.py cellpose_unet
    python compare_stages.py cellpose_sam

Called once per environment, like the notebooks. It needs the models of the
first training, which are not published with this repository.
"""
import json
import sys

import pandas as pd

import config
from common import crops, predictions, splits, tiles
from train_full import predictor

ARCH = sys.argv[1]
WEIGHTS = {
    "cellpose_unet": config.MODELS_OLD / "cellpose_unet_full/models/full_epoch_149",
    "cellpose_sam": config.MODELS_OLD / "cellpose_sam_full/models/full",
    "maskrcnn": config.MODELS_OLD / "maskrcnn_full/model_0011714.pth"}


def common_ground():
    """the kilometre both trainings held out, mapped scenes only"""
    idx = pd.DataFrame(tiles.read_index(config.ARCHIVE / "index.json"))
    place = idx.set_index("name")
    return [n for n in splits.test_tiles(idx)
            if place.loc[n, "reach"] == "trishuli"
            and splits.FIXED["from"] <= place.loc[n, "km"] < splits.FIXED["to"]]


def main(arch):
    threshold = json.loads(
        (config.RESULTS_OLD / f"thresholds_{arch}.json").read_text())["best"]
    run = predictor(arch, WEIGHTS[arch], threshold)
    names = common_ground()
    print(f"{arch} at {threshold} on {len(names)} tiles", flush=True)

    for k, name in enumerate(names):
        image, true, valid = crops.read_tile(name, config.ARCHIVE)
        pred, _ = predictions.scored(run(image), true, valid)
        predictions.save(f"{arch}_old", "test", name, pred)
        if (k + 1) % 50 == 0:
            print(f"  {k + 1} tiles", flush=True)
    print("written", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
