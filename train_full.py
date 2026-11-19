"""
Trains one model per architecture on everything except the test pieces.

The fold models each saw three quarters of the valley, this one sees all of it,
so it has about a third more boulders to learn from and there is one model to
apply instead of four. The test pieces and the ground inside their buffer stay
untouched, which is what lets the two be compared afterwards.

    python train_full.py maskrcnn
    python train_full.py cellpose_unet
    python train_full.py cellpose_sam

Called once per environment, like the notebooks it comes from. The budget is
unchanged: cellpose draws 250 crops in each of 150 epochs and detectron2 runs
18750 iterations at batch 2, so both still see 37500 crops whatever the size of
the training set.

Without a held out fold there is nothing to pick a checkpoint on, so the
checkpoint taken is the one with the best mean AP over the four folds. That is
epoch 149 for the U-Net, epoch 80 for Cellpose-SAM and iteration 14999 of 18750
for Mask R-CNN, which against the best checkpoint of each single fold costs
0.032, 0.012 and 0.025 AP.

After training the model is scored once on the test pieces, at the operating
point its fold models settled on.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import config
from common import crops, evaluate, predictions, splits, tiles

# a second argument cuts the run down to a few minutes, for checking that the
# whole way through still works before spending the night on it. it writes
# under its own name, so a check leaves the real model alone.
SMOKE = len(sys.argv) > 2

NAME = "smoke" if SMOKE else "full"
EPOCHS, PER_EPOCH = 150, 250
GAIN, OFFSET = (0.8, 1.25), (-0.1, 0.1)
SAVE_EVERY = 20
CHECKPOINT_EVERY = 2500      # as in the fold notebooks, so the names line up

# the folder each architecture saves into, the files to consider, and the one
# to carry forward. the checkpoint is the one the folds settled on.
ARCHIVE, OUT = config.ARCHIVE, config.MODELS
RESULTS, PREDICTIONS = config.RESULTS, config.PREDICTIONS
CHECKPOINTS = {
    "cellpose_unet": ("models", f"{NAME}*", f"{NAME}_epoch_149"),
    "cellpose_sam": ("models", f"{NAME}*", f"{NAME}_epoch_0080"),
    "maskrcnn": ("", "model_*.pth", "model_0014999.pth")}

predictions.use(PREDICTIONS)


def index():
    return pd.DataFrame(tiles.read_index(ARCHIVE / "index.json"))


def training_crops():
    """every labelled tile outside the test pieces and outside their buffer"""
    idx = index()
    names = idx.loc[~idx.fold.isin(["test", "buffer"]) & (idx.n_inner > 0),
                    "name"].tolist()
    if SMOKE:
        names = names[:40]
    x, y = crops.build(names, seed=0, verbose=False, archive=ARCHIVE)
    print(f"{len(names)} tiles, {len(x)} crops, "
          f"{sum(int(b.max()) for b in y)} boulders", flush=True)
    return x, y


def test_tiles():
    return splits.test_tiles(index())


def operating_point(name):
    return json.loads(
        (RESULTS / f"thresholds_{name}.json").read_text())["best"]


def to_bgr(image):
    """one grey band stretched to 0 to 255 and repeated three times"""
    lo, hi = np.percentile(image, config.PERCENTILE)
    grey = np.clip((image - lo) / max(hi - lo, 1e-6), 0, 1)
    return np.repeat((grey * 255).astype(np.uint8)[:, :, None], 3, axis=2)


def keep(folder, wanted, pattern):
    """
    The checkpoint to carry forward.

    Cellpose names the finished model after the run and the intermediate ones
    after their epoch, detectron2 numbers its iterations and writes its logs
    into the same folder, hence the pattern. The wanted one is taken when it is
    there and the last written one otherwise, which is what a shortened run
    leaves behind.
    """
    found = sorted(folder.glob(pattern))
    exact = [f for f in found if f.stem == wanted or f.name == wanted]
    if exact:
        return exact[0]
    print(f"  {wanted} is not there, taking the last of "
          f"{[f.name for f in found]}", flush=True)
    return max(found, key=lambda f: f.stat().st_mtime)


def train_cellpose_unet(x, y, out):
    import logging
    from cellpose import core, models, transforms

    rotate = transforms.random_rotate_and_resize

    def rotate_and_jitter(*args, **kwargs):
        imgs, lbls, scale = rotate(*args, **kwargs)
        rng = np.random.default_rng()
        g = rng.uniform(*GAIN, size=(imgs.shape[0], 1, 1)).astype(np.float32)
        o = rng.uniform(*OFFSET, size=(imgs.shape[0], 1, 1)).astype(np.float32)
        imgs[:, 0] = imgs[:, 0] * g + o
        return imgs, lbls, scale

    transforms.random_rotate_and_resize = rotate_and_jitter

    def mode(a):
        """scipy.stats.mode returns a scalar now, cellpose 2.3.2 indexes it twice"""
        values, counts = np.unique(np.asarray(a), return_counts=True)
        return (np.array([values[counts.argmax()]]),)

    core.mode = mode

    def schedule(epochs, lr):
        s = np.linspace(0, lr, 10)
        s = np.append(s, lr * np.ones(max(0, epochs - 10)))
        s = s[:-50]
        for _ in range(10):
            s = np.append(s, s[-1] / 2 * np.ones(5))
        return list(s)

    epochs = 2 if SMOKE else EPOCHS
    logging.getLogger("cellpose.core").setLevel(logging.INFO)
    net = models.CellposeModel(
        gpu=True, pretrained_model=str(config.PRETRAINED / "IG2_full_set.200525"))
    net.train(train_data=[a.astype(np.float32) for a in x], train_labels=y,
              channels=[0, 0], normalize=True,
              batch_size=8, n_epochs=epochs, nimg_per_epoch=PER_EPOCH,
              learning_rate=0.2 if SMOKE else schedule(EPOCHS, 0.2),
              weight_decay=1e-5,
              rescale=False, min_train_masks=1,
              save_path=str(out), save_every=SAVE_EVERY, save_each=True,
              model_name=NAME)


def train_cellpose_sam(x, y, out):
    from cellpose import models, train

    rotate = train.random_rotate_and_resize

    def rotate_and_jitter(*args, **kwargs):
        imgs, lbls, scale = rotate(*args, **kwargs)
        g = torch.empty(imgs.shape[0], 1, 1, 1, device=imgs.device).uniform_(*GAIN)
        o = torch.empty_like(g).uniform_(*OFFSET)
        return imgs * g + o, lbls, scale

    train.random_rotate_and_resize = rotate_and_jitter

    epochs = 2 if SMOKE else EPOCHS
    net = models.CellposeModel(
        gpu=True, pretrained_model=str(config.PRETRAINED / "IG2_full_set_cp_SAM")).net
    train.train_seg(net, train_data=x, train_labels=y,
                    batch_size=1, n_epochs=epochs, nimg_per_epoch=PER_EPOCH,
                    learning_rate=1e-5, weight_decay=0.1,
                    scale_range=0.5, bsize=256,
                    normalize={"percentile": list(config.PERCENTILE)},
                    min_train_masks=1,
                    save_path=str(out), save_every=SAVE_EVERY, save_each=True,
                    model_name=NAME)


def train_maskrcnn(x, y, out):
    from detectron2 import model_zoo
    from detectron2.config import get_cfg
    from detectron2.data import (DatasetCatalog, MetadataCatalog,
                                 build_detection_train_loader)
    from detectron2.engine import DefaultTrainer
    from detectron2.structures import BitMasks, Boxes, Instances

    base = "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
    iters = 100 if SMOKE else 18750

    def to_instances(label):
        ids = np.unique(label)
        ids = ids[ids > 0]
        masks = np.array([label == i for i in ids], bool).reshape(-1, *label.shape)
        boxes = []
        for mask in masks:
            ys, xs = np.nonzero(mask)
            boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
        found = Instances(label.shape)
        found.gt_classes = torch.zeros(len(ids), dtype=torch.int64)
        found.gt_boxes = Boxes(torch.as_tensor(
            np.array(boxes, np.float32).reshape(-1, 4)))
        found.gt_masks = BitMasks(torch.as_tensor(masks))
        return found

    def mapper(record):
        image, label = x[record["index"]], y[record["index"]]
        if np.random.random() < 0.5:
            image, label = np.flip(image, 1), np.flip(label, 1)
        if np.random.random() < 0.5:
            image, label = np.flip(image, 0), np.flip(label, 0)
        image, label = np.ascontiguousarray(image), np.ascontiguousarray(label)
        return {"image": torch.as_tensor(to_bgr(image).transpose(2, 0, 1).copy()),
                "instances": to_instances(label),
                "height": label.shape[0], "width": label.shape[1]}

    class Trainer(DefaultTrainer):
        @classmethod
        def build_train_loader(cls, cfg):
            return build_detection_train_loader(cfg, mapper=mapper)

    if NAME in DatasetCatalog.list():
        DatasetCatalog.remove(NAME)
    DatasetCatalog.register(NAME, lambda: [{"index": i} for i in range(len(x))])
    MetadataCatalog.get(NAME).set(thing_classes=["boulder"])

    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(base))
    cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(base)
    cfg.DATASETS.TRAIN = (NAME,)
    cfg.DATASETS.TEST = ()
    cfg.DATALOADER.NUM_WORKERS = 4
    cfg.SOLVER.IMS_PER_BATCH = 2
    cfg.SOLVER.BASE_LR = 0.0025
    cfg.SOLVER.MAX_ITER = iters
    cfg.SOLVER.STEPS = (int(0.7 * iters), int(0.9 * iters))
    cfg.SOLVER.CHECKPOINT_PERIOD = CHECKPOINT_EVERY
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1
    cfg.INPUT.MIN_SIZE_TRAIN = (crops.SIZE,)
    cfg.INPUT.MAX_SIZE_TRAIN = crops.SIZE
    cfg.INPUT.MIN_SIZE_TEST = 0
    cfg.OUTPUT_DIR = str(out)
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    trainer = Trainer(cfg)
    trainer.resume_or_load(resume=False)
    trainer.train()


TRAIN = {"cellpose_unet": train_cellpose_unet,
         "cellpose_sam": train_cellpose_sam,
         "maskrcnn": train_maskrcnn}


def predictor(name, weights, threshold):
    """one tile in, a label raster out, at the architecture's own settings"""
    if name == "maskrcnn":
        from detectron2 import model_zoo
        from detectron2.config import get_cfg
        from detectron2.engine import DefaultPredictor

        cfg = get_cfg()
        cfg.merge_from_file(model_zoo.get_config_file(
            "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
        cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = threshold
        cfg.INPUT.MIN_SIZE_TEST = 0
        cfg.MODEL.WEIGHTS = str(weights)
        model = DefaultPredictor(cfg)

        def run(image):
            found = model(to_bgr(image))["instances"].to("cpu")
            if len(found) == 0:
                return np.zeros(image.shape, np.uint16)
            masks = found.pred_masks.numpy()
            labels = np.zeros(image.shape, np.uint16)
            for new_id, i in enumerate(np.argsort(-found.scores.numpy()), start=1):
                labels[masks[i] & (labels == 0)] = new_id
            return labels
        return run

    from cellpose import models
    model = models.CellposeModel(gpu=True, pretrained_model=str(weights))

    if name == "cellpose_unet":
        def run(image):
            pred, _, _ = model.eval(image.astype(np.float32), channels=[0, 0],
                                    diameter=float(model.diam_mean), normalize=True,
                                    flow_threshold=0.4, cellprob_threshold=threshold,
                                    min_size=15)
            return pred.astype(np.uint16)
        return run

    def run(image):
        pred, _, _ = model.eval(image.astype(np.float32), batch_size=8,
                                normalize={"percentile": list(config.PERCENTILE)},
                                flow_threshold=0.4, cellprob_threshold=threshold,
                                min_size=15)
        return pred.astype(np.uint16)
    return run


def score(name, weights, info):
    threshold = operating_point(name)
    run = predictor(name, weights, threshold)
    names = test_tiles()[:6] if SMOKE else test_tiles()
    rows = []
    for tile in names:
        image, true, valid = crops.read_tile(tile, ARCHIVE)
        pred, truth = predictions.scored(run(image), true, valid)
        predictions.save(f"{name}_{NAME}", "test", tile, pred)
        rows.append(evaluate.score(pred, truth))
    s = evaluate.summarise(rows)

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{name}_{NAME}.json").write_text(json.dumps(
        dict(model=f"{name}_{NAME}", checkpoint=Path(weights).name,
             threshold=threshold, **info,
             **{k: v for k, v in s.items() if not isinstance(v, list)}),
        indent=1), encoding="utf-8")
    print(f"test pieces: AP {s['ap']:.3f}  P {s['precision']:.3f}  "
          f"R {s['recall']:.3f}  D50 {s['d50_pred']:.2f} against "
          f"{s['d50_true']:.2f}", flush=True)


def main(name):
    out = OUT / f"{name}_{NAME}"
    folder, pattern, wanted = CHECKPOINTS[name]
    weights, info = out / folder / wanted, {}
    if weights.exists():
        print(f"{wanted} is already trained", flush=True)
    else:
        out.mkdir(parents=True, exist_ok=True)
        x, y = training_crops()
        if SMOKE:
            x, y = x[:60], y[:60]
        t0 = time.time()
        TRAIN[name](x, y, out)
        info = {"crops": len(x), "hours": (time.time() - t0) / 3600}
        torch.cuda.empty_cache()
        weights = keep(out / folder, wanted, pattern)
        print(f"trained in {info['hours']:.2f} h, keeping {weights.name}",
              flush=True)
    score(name, weights, info)


if __name__ == "__main__":
    main(sys.argv[1])
