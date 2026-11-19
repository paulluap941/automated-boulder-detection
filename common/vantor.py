"""
Cuts the Vantor scenes into the same tiles the models were trained on.

The three mapped scenes keep their own coordinate system and are only
resampled. Vantor cannot: the files are in EPSG:4326, so a window has to be
warped onto the project grid as well as resampled. That happens here, once,
tile by tile, so the big files are never read whole.

The bands are averaged into one grey channel. Luminance, green alone and the
plain mean differ in the third decimal on these scenes, which is what a
pansharpened RGB looks like, so the mean is taken for being the simplest.

Three files per tile, the same names and shapes the archive uses, so every
reader in the project works unchanged. The label raster is all zeros, there
are no outlines here.

    <scene>_<col>_<row>.tif           image, uint16
    <scene>_<col>_<row>_masks.tif     zeros
    <scene>_<col>_<row>_corridor.tif  uint8, 1 where the corridor has pixels
"""
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import from_bounds
from shapely import intersects, prepare
from shapely.geometry import box

import config
from common import tiles

PAD = 8          # source pixels kept around the window, so warping has edges


def masks_dir():
    return config.MASKS


def area_of(scene):
    """the drawn corridor without the drawn clouds, in project coordinates"""
    kind = scene.replace("vantor_", "")
    corr = gpd.read_file(masks_dir() / f"korridor_vantor_{kind}.gpkg")
    cloud = masks_dir() / f"clouds_vantor_{kind}.gpkg"
    geom = corr.to_crs(config.CRS).union_all()
    if cloud.exists():
        geom = geom.difference(gpd.read_file(cloud).to_crs(config.CRS).union_all())
    return geom


def read_grey(src, bounds, size, res):
    """the mean of the bands over one tile, warped onto the project grid"""
    left, bottom, right, top = transform_bounds(config.CRS, src.crs, *bounds)
    win = from_bounds(left, bottom, right, top, transform=src.transform)
    win = win.round_offsets().round_lengths()
    win = rasterio.windows.Window(win.col_off - PAD, win.row_off - PAD,
                                  win.width + 2 * PAD, win.height + 2 * PAD)
    data = src.read(window=win, boundless=True, fill_value=0)
    out = np.zeros((data.shape[0], size, size), np.float32)
    reproject(data, out,
              src_transform=src.window_transform(win), src_crs=src.crs,
              dst_transform=from_origin(bounds[0], bounds[3], res, res),
              dst_crs=config.CRS, resampling=Resampling.bilinear)
    return out.mean(axis=0)


def build_scene(scene, out_dir, res=None, tile=None, overlap=None, verbose=True):
    res = res or config.RES
    tile = tile or config.TILE
    overlap = overlap or config.OVERLAP
    out_dir.mkdir(parents=True, exist_ok=True)

    corr = area_of(scene)
    prepare(corr)
    path = config.RAW / config.VANTOR[scene]["file"]
    area = (tile * res) ** 2
    zeros = np.zeros((tile, tile), np.uint16)
    index = []

    with rasterio.open(path) as src:
        for col, row, b in tiles.grid(corr.bounds, res, tile, overlap):
            bx = box(*b)
            if not intersects(corr, bx):
                continue
            share = corr.intersection(bx).area / area
            if share < config.MIN_CORRIDOR:
                continue

            image = read_grey(src, b, tile, res)
            mask = tiles.burn([(corr.intersection(bx), 1)], b, tile, res,
                              dtype=np.uint8)
            mask &= (image > 0).astype(np.uint8)
            if mask.mean() < config.MIN_CORRIDOR:
                continue                  # the corridor is there, the image is not

            name = f"{scene}_{col:03d}_{row:03d}"
            tiles.write_raster(out_dir / f"{name}.tif", image.astype(np.uint16), b, res)
            tiles.write_raster(out_dir / f"{name}_masks.tif", zeros, b, res)
            tiles.write_raster(out_dir / f"{name}_corridor.tif", mask, b, res)

            index.append(dict(name=name, scene=scene, col=col, row=row,
                              bounds=[round(v, 2) for v in b],
                              n_labels=0, n_inner=0, fold="vantor",
                              corridor=round(float(share), 3),
                              valid=round(float(mask.mean()), 3)))
            if verbose and len(index) % 100 == 0:
                print(f"  {len(index)} tiles", flush=True)

    if verbose:
        print(f"  {scene}: {len(index)} tiles, corridor share "
              f"{np.mean([t['corridor'] for t in index]):.0%}, "
              f"image share {np.mean([t['valid'] for t in index]):.0%}",
              flush=True)
    return index
