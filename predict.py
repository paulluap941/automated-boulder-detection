"""
Runs one architecture over any orthophoto and writes a label raster per tile.

Called once per environment, because cellpose 2.x, cellpose 4.x and detectron2
cannot be installed together:

    python predict.py image.tif cellpose_unet
    python predict.py image.tif cellpose_sam
    python predict.py image.tif maskrcnn

The image is resampled to 0.125 m/px and cut into tiles of 1024 px with 256 px
overlap, the same grid the models were trained on. A geographic image is warped
into its UTM zone first, since the models work in metres.

`--mask` takes a polygon file, usually the river bed. Tiles that hold almost
none of it are skipped and objects whose centre falls outside it are dropped.
Without it the whole image is processed, which costs time and puts detections
on ground the models never saw in training.

Tiles already on disk are skipped, so an interrupted run carries on. The masks
land next to the image in `<image>_predictions/<architecture>`, where
`05_apply_model` reads them.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import calculate_default_transform

import config
from common import evaluate, tiles
from train_full import predictor

THREE = ["cellpose_unet", "cellpose_sam", "maskrcnn"]
MIN_COVER = 0.05        # tiles below this share of the mask are skipped


def working_crs(src):
    """the CRS the tiles are cut in: the image's own, or its UTM zone"""
    if src.crs is not None and src.crs.is_projected:
        return src.crs
    lon = (src.bounds.left + src.bounds.right) / 2
    lat = (src.bounds.bottom + src.bounds.top) / 2
    zone = int(math.floor((lon + 180) / 6) + 1)
    return rasterio.crs.CRS.from_epsg((32600 if lat >= 0 else 32700) + zone)


def weights_of(name, given):
    """the checkpoint, either given or the one the training run recorded"""
    if given:
        return Path(given)
    run = json.loads((config.RESULTS / f"{name}_full.json").read_text())
    folder = config.MODELS / f"{name}_full"
    if name == "maskrcnn":
        return folder / run["checkpoint"]
    return folder / "models" / run["checkpoint"]


def threshold_of(name, given):
    if given is not None:
        return float(given)
    return json.loads(
        (config.RESULTS / f"thresholds_{name}.json").read_text())["best"]


def main(image, name, mask_file=None, weights=None, threshold=None, out=None):
    image = Path(image)
    out = Path(out) if out else image.parent / f"{image.stem}_predictions"
    here = out / name
    here.mkdir(parents=True, exist_ok=True)

    run = predictor(name, weights_of(name, weights),
                    threshold_of(name, threshold))

    with rasterio.open(image) as src:
        crs = working_crs(src)
        if src.crs == crs:
            bounds = src.bounds
        else:
            transform, w, h = calculate_default_transform(
                src.crs, crs, src.width, src.height, *src.bounds)
            bounds = rasterio.transform.array_bounds(h, w, transform)
            bounds = (bounds[0], bounds[1], bounds[2], bounds[3])

        cover = None
        if mask_file:
            import geopandas as gpd
            cover = gpd.read_file(mask_file).to_crs(crs).union_all()

        plan = list(tiles.grid(tuple(bounds)))
        print(f"{name}: {len(plan)} tiles of {config.TILE} px at "
              f"{config.RES} m/px in {crs.to_string()}", flush=True)

        index, t0, done = [], time.time(), 0
        for i, j, box in plan:
            tile_name = f"{image.stem}_{i:04d}_{j:04d}"
            share = 1.0
            if cover is not None:
                import shapely
                share = (cover.intersection(shapely.box(*box)).area
                         / ((box[2] - box[0]) * (box[3] - box[1])))
                if share < MIN_COVER:
                    continue
            index.append({"name": tile_name, "bounds": list(box),
                          "cover": round(share, 3)})
            path = here / f"{tile_name}.tif"
            if path.exists():
                continue
            grey = tiles.read_grey(src, crs, box, config.TILE,
                                   config.RES)
            if not np.any(grey > 0):
                continue
            labels = run(grey)
            keep = evaluate.inner_mask(labels.shape)
            if cover is not None:
                import shapely
                from rasterio.features import rasterize
                keep = keep & rasterize(
                    [cover], out_shape=labels.shape, fill=0, default_value=1,
                    transform=rasterio.transform.from_origin(
                        box[0], box[3], config.RES, config.RES)).astype(bool)
            tiles.write_raster(path, evaluate.restrict(labels, keep).astype(
                np.uint16), box, config.RES)
            done += 1
            if done % 50 == 0:
                rate = (time.time() - t0) / done
                print(f"  {done} tiles, "
                      f"{(len(plan) - done) * rate / 60:.0f} min left",
                      flush=True)

    (out / "tiles.json").write_text(json.dumps(
        {"image": str(image), "crs": crs.to_string(), "res": config.RES,
         "tile": config.TILE, "overlap": config.OVERLAP, "tiles": index},
        indent=1), encoding="utf-8")
    print(f"{name}: {len(index)} tiles, {done} of them new -> {here}",
          flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("image")
    p.add_argument("architecture", choices=THREE)
    p.add_argument("--mask", default=None,
                   help="polygon file of the river bed, optional")
    p.add_argument("--weights", default=None)
    p.add_argument("--threshold", default=None)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    main(a.image, a.architecture, a.mask, a.weights, a.threshold, a.out)
