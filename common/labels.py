"""
Training labels for the two Vantor scenes.

There are no hand drawn outlines for Vantor. What exists is the output of the
first training plus a check of every object by hand: a point inside a polygon
that holds no boulder, and a redrawn outline where one was missed. The label
set is therefore

    shown by the rule, minus the ones carrying a point, plus the redrawn ones

with `quelle` saying which of the two a row came from. These files are for
training only. The inventory that carries the grain size result is built
separately and keeps its own names.

Post is only checked below the northernmost seam in the mosaic, so its labelled
area stops there. The 16 km without image data need no cut, those tiles have no
pixels and are skipped while tiling.
"""
import geopandas as gpd
import numpy as np
from rasterio.features import rasterize, shapes
from rasterio.transform import from_origin
from shapely.geometry import shape

import config
from common import geo, station, vantor


def _kind(scene):
    return scene.replace("vantor_", "")


def sources(scene):
    k = _kind(scene)
    return (config.CHECK / f"boulders_vantor_{k}.gpkg",
            config.CHECK / f"{k}_correction.gpkg",
            config.CHECK / f"{k}_added_boulders.gpkg")


def checked_area(scene):
    """the corridor without the clouds, cut where the hand check stops"""
    area = vantor.area_of(scene)
    if scene != "vantor_post":
        return area

    cell = config.STATION_CELL
    xmin, ymin, xmax, ymax = area.bounds
    xmin, ymin = xmin - cell, ymin - cell
    w = int(np.ceil((xmax - xmin) / cell)) + 2
    h = int(np.ceil((ymax - ymin) / cell)) + 2
    tr = from_origin(xmin, ymin + h * cell, cell, cell)
    grid = rasterize([area], out_shape=(h, w), transform=tr,
                     all_touched=True).astype(np.uint8)
    rr, cc = np.nonzero(grid)
    xs = xmin + (cc + 0.5) * cell
    ys = ymin + h * cell - (rr + 0.5) * cell
    km = station.km_of(gpd.points_from_xy(xs, ys))
    grid[rr[km < config.POST_CHECK], cc[km < config.POST_CHECK]] = 0

    parts = [shape(s) for s, v in shapes(grid, mask=grid == 1, transform=tr)]
    return gpd.GeoSeries(parts, crs=config.CRS).union_all().intersection(area)


def build(scene, min_d=None, verbose=True):
    min_d = min_d or config.MIN_DIAMETER
    det_path, pts_path, add_path = sources(scene)
    det = gpd.read_file(det_path).to_crs(config.CRS)
    pts = gpd.read_file(pts_path).to_crs(config.CRS)[["geometry"]]
    add = gpd.read_file(add_path).to_crs(config.CRS)[["geometry"]]

    shown = det[(det.votes >= 2) & (det.d_m >= min_d)][["geometry"]].reset_index(
        drop=True)
    hit = gpd.sjoin(pts, shown, how="inner", predicate="within")
    wrong = set(hit.index_right.astype(int))
    kept = shown.drop(index=sorted(wrong))

    add["d_m"] = geo.diameter(add)
    add = add[add.d_m >= min_d][["geometry"]]

    out = gpd.GeoDataFrame(
        {"quelle": ["modell"] * len(kept) + ["hand"] * len(add)},
        geometry=list(kept.geometry) + list(add.geometry), crs=config.CRS)
    out["d_m"] = geo.diameter(out)

    area = checked_area(scene)
    out = out[out.geometry.centroid.within(area)].reset_index(drop=True)
    out["km"] = station.km_of(out.geometry)

    config.LABELS.mkdir(parents=True, exist_ok=True)
    out.to_file(config.vantor_outlines(scene), driver="GPKG")
    if verbose:
        print(f"{scene}: {len(shown)} shown, {len(wrong)} of them marked wrong, "
              f"{len(add)} redrawn, {len(out)} labels")
    return out


def load(scene, min_d=None):
    path = config.vantor_outlines(scene)
    if not path.exists():
        return build(scene, min_d, verbose=False)
    g = gpd.read_file(path).to_crs(config.CRS)
    if min_d is not None:
        g = g[g.d_m >= min_d].reset_index(drop=True)
    return g


def outlines(scene, min_d=None):
    """labels for any scene, mapped by hand or built from the check"""
    if config.reach_of(scene) == "vantor":
        return load(scene, min_d)
    return geo.load_outlines(scene, min_d=min_d)
