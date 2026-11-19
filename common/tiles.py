"""
Cuts the scenes into tiles and burns the outlines into label rasters.

Each scene stays in its own coordinate system. I only resample to 0.125 m/px,
I do not warp anything onto a common grid. Two reasons: the labels then sit
exactly where I drew them, and the data gets interpolated once instead of
twice. For training the scenes do not need to line up with each other anyway.

Three files per tile:
    <scene>_<col>_<row>.tif           image, uint16, raw values
    <scene>_<col>_<row>_masks.tif     label raster, one id per boulder
    <scene>_<col>_<row>_corridor.tif  uint8, 1 where I actually looked
"""
import json
import numpy as np
import rasterio
import geopandas as gpd
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
from rasterio.transform import from_origin
from rasterio.features import rasterize
from shapely.geometry import box
from shapely import points, prepare, intersects

import config
from common.offset import Offset
from common import folds, geo


def in_scene(scene, geom):
    """geometry from the november system into one scene's own coordinates"""
    if config.reach_of(scene) == "vantor" or scene == config.REFERENCE:
        return geom
    return Offset(config.VALLEY_AXIS, scene).nov_to_scene(geom)


def corridor_in_scene(scene):
    return in_scene(scene, gpd.read_file(config.corridor(scene))
                    .to_crs(config.CRS).union_all())


def grid(bounds, res=None, tile=None, overlap=None):
    """tile origins, stepping by the inner width so the inner regions tile the area"""
    res = res or config.RES
    tile = tile or config.TILE
    overlap = overlap or config.OVERLAP

    step = (tile - overlap) * res
    size = tile * res
    pad = overlap * res / 2
    x0, y0, x1, y1 = bounds
    xs = np.arange(np.floor((x0 - pad) / step) * step, x1 + pad, step)
    ys = np.arange(np.floor((y0 - pad) / step) * step, y1 + pad, step)
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            yield i, j, (x, y, x + size, y + size)


def transform(bounds, res):
    return from_origin(bounds[0], bounds[3], res, res)


def read_window(path, bounds, size):
    """read a window and resample it to size x size"""
    with rasterio.open(path) as r:
        win = from_bounds(*bounds, transform=r.transform)
        return r.read(1, window=win, out_shape=(size, size),
                      resampling=Resampling.bilinear,
                      boundless=True, fill_value=0)


def read_grey(src, crs, bounds, size, res):
    """one tile, single band, resampled and if needed warped onto the grid"""
    if src.crs == crs:
        win = from_bounds(*bounds, transform=src.transform)
        return src.read(1, window=win, out_shape=(size, size),
                        resampling=Resampling.bilinear,
                        boundless=True, fill_value=0).astype(np.float32)
    from rasterio.warp import reproject
    out = np.zeros((size, size), np.float32)
    reproject(source=rasterio.band(src, 1), destination=out,
              src_transform=src.transform, src_crs=src.crs,
              dst_transform=from_origin(bounds[0], bounds[3], res, res),
              dst_crs=crs, resampling=Resampling.bilinear)
    return out


def burn(geoms, bounds, size, res, dtype=np.uint16):
    """rasterise (geometry, value) pairs onto the tile grid"""
    return rasterize(geoms, out_shape=(size, size), transform=transform(bounds, res),
                     fill=0, dtype=dtype)


def write_raster(path, array, bounds, res):
    with rasterio.open(path, "w", driver="GTiff",
                       height=array.shape[0], width=array.shape[1], count=1,
                       dtype=array.dtype, crs=config.CRS,
                       transform=transform(bounds, res),
                       compress="deflate", tiled=True,
                       blockxsize=256, blockysize=256) as w:
        w.write(array, 1)


def inside(gdf, geom):
    """rows whose centroid lies in geom, using the spatial index"""
    hit = gdf.iloc[list(gdf.sindex.query(geom, predicate="intersects"))]
    return hit[hit.geometry.centroid.within(geom)]


def build_scene(scene, out_dir=None, res=None, tile=None, overlap=None, min_d=None,
                verbose=True):
    out_dir = out_dir or config.ARCHIVE_OLD
    res = res or config.RES
    tile = tile or config.TILE
    overlap = overlap or config.OVERLAP
    min_d = min_d or config.MIN_DIAMETER
    out_dir.mkdir(parents=True, exist_ok=True)

    img = config.image(scene)
    corr = corridor_in_scene(scene)
    prepare(corr)

    # one mask for both, the transform moves areas across the threshold
    own = geo.load_outlines(scene)
    nov = geo.load_outlines(scene, nov=True)
    assert len(own) == len(nov), f"{scene}: the two outline files are out of sync"

    keep = own.d_m >= min_d
    own = own[keep].reset_index(drop=True)
    nov = nov[keep].reset_index(drop=True)
    own["fold"] = folds.label(folds.station_km(nov.geometry))
    own.sindex

    def read(bounds, size):
        return read_window(img, bounds, size)

    def fold_at(point):
        return folds.label(folds.station_km(point))

    return _loop(scene, out_dir, read, corr, own, fold_at, res, tile, overlap,
                 verbose)


def _loop(scene, out_dir, read, corr, own, fold_at, res, tile, overlap, verbose):
    """
    One pass over the grid: window, label raster, corridor mask, index row.

    `read(bounds, size)` hands back the image, `own` carries the outlines in
    the scene's own coordinates with a fold per row, and `fold_at(point)` names
    the fold of an empty tile.
    """
    half = overlap * res / 2
    area = (tile * res) ** 2
    index = []

    for col, row, b in grid(corr.bounds, res, tile, overlap):
        bx = box(*b)
        if not intersects(corr, bx):
            continue
        share = corr.intersection(bx).area / area
        if share < config.MIN_CORRIDOR:
            continue

        image = read(b, tile)
        if (image > 0).mean() < 0.9:
            continue                      # too much of it is past the image edge

        hit = own.iloc[list(own.sindex.query(bx, predicate="intersects"))]
        labels = burn(((g, i) for i, g in enumerate(hit.geometry.values, start=1)),
                      b, tile, res) if len(hit) else np.zeros((tile, tile), np.uint16)

        # corridor plus a ring around each outline, only where there is image data
        known = [(corr.intersection(bx), 1)]
        if len(hit):
            known += [(g.buffer(config.LABEL_BUFFER), 1) for g in hit.geometry.values]
        mask = burn(known, b, tile, res, dtype=np.uint8)
        mask &= (image > 0).astype(np.uint8)

        name = f"{scene}_{col:03d}_{row:03d}"
        write_raster(out_dir / f"{name}.tif", image.astype(np.uint16), b, res)
        write_raster(out_dir / f"{name}_masks.tif", labels, b, res)
        write_raster(out_dir / f"{name}_corridor.tif", mask, b, res)

        # majority of the boulders inside, empty tiles go by their centre
        inner = box(b[0] + half, b[1] + half, b[2] - half, b[3] - half)
        sel = inside(own, inner)
        if len(sel):
            fold = sel["fold"].mode().iloc[0]
        else:
            centre = gpd.GeoSeries.from_xy([(b[0] + b[2]) / 2], [(b[1] + b[3]) / 2],
                                           crs=config.CRS)
            fold = fold_at(centre)

        index.append(dict(name=name, scene=scene, col=col, row=row,
                          bounds=[round(v, 2) for v in b],
                          n_labels=int(labels.max()), n_inner=len(sel),
                          fold=str(fold),
                          corridor=round(float(share), 3),
                          valid=round(float((image > 0).mean()), 3)))
        if verbose and len(index) % 50 == 0:
            print(f"  {len(index)} tiles")

    if verbose:
        print(f"  {len(index)} tiles, {sum(t['n_inner'] for t in index)} boulders "
              f"in inner regions, corridor share "
              f"{np.mean([t['corridor'] for t in index]):.0%}")
    return index


def write_index(index, path=None):
    path = path or config.ARCHIVE / "index.json"
    path.write_text(json.dumps(index, indent=1), encoding="utf-8")
    return path


def read_index(path=None):
    path = path or config.ARCHIVE / "index.json"
    return json.loads(path.read_text(encoding="utf-8"))


def to_nov(scene, geoms):
    """
    Geometry of one scene in the system the station grid lives in.

    A tile is cut in its scene's own coordinates, and mar and feb are shifted
    against november by 20 to 140 m along the valley. Without moving a tile
    back first, its station would be wrong by that much, which is more than
    half a tile. The outlines are not affected, they come in both systems.
    """
    if config.reach_of(scene) == "vantor" or scene == config.REFERENCE:
        return geoms
    moved = Offset(config.VALLEY_AXIS, scene).scene_to_nov(
        gpd.GeoSeries(geoms, crs=config.CRS).values)
    return gpd.GeoSeries(moved, crs=config.CRS)


def labelled(scene, min_d=None):
    """
    The outlines of one scene in its own coordinates, with their station.

    The mapped scenes carry a second file in the november system, and that is
    the one the station is read from, because the station grid lives there.
    The two files hold the same objects in the same order, so the filter by
    diameter is applied to both at once: the transform moves areas across the
    threshold and would otherwise drop a different set.
    """
    from common import labels as label_files, station

    min_d = min_d or config.MIN_DIAMETER
    if config.reach_of(scene) == "vantor":
        own = label_files.outlines(scene, min_d=min_d).reset_index(drop=True)
        return own, own["km"].values
    own = geo.load_outlines(scene)
    nov = geo.load_outlines(scene, nov=True)
    assert len(own) == len(nov), f"{scene}: the two outline files are out of sync"
    keep = (own.d_m >= min_d).values
    return (own[keep].reset_index(drop=True),
            station.km_of(nov[keep].geometry))


def build_any(scene, out_dir=None, res=None, tile=None, overlap=None,
              min_d=None, verbose=True):
    """
    Tiles for the second training, for any of the five scenes.

    The three mapped scenes come in their own coordinates and only get
    resampled, the two Vantor scenes are in EPSG:4326 and have to be warped
    onto the project grid as well. Their labels are the ones built from the
    first output plus the hand check, and their station is measured inside the
    corridor rather than on the drawn axis.
    """
    import rasterio
    from common import labels as label_files, splits, station, vantor

    out_dir = out_dir or config.ARCHIVE
    res = res or config.RES
    tile = tile or config.TILE
    overlap = overlap or config.OVERLAP
    min_d = min_d or config.MIN_DIAMETER
    out_dir.mkdir(parents=True, exist_ok=True)
    reach = config.reach_of(scene)
    split = splits.read()

    own, km = labelled(scene, min_d)
    if reach == "vantor":
        corr = label_files.checked_area(scene)
        src = rasterio.open(config.RAW / config.VANTOR[scene]["file"])

        def read(bounds, size):
            return vantor.read_grey(src, bounds, size, res)
    else:
        corr = corridor_in_scene(scene)

        def read(bounds, size):
            return read_window(config.image(scene), bounds, size)

    own["fold"] = splits.label(km, split)
    own.sindex
    prepare(corr)

    def fold_at(point):
        return splits.label(station.km_of(to_nov(scene, point)), split)

    index = _loop(scene, out_dir, read, corr, own, fold_at, res, tile, overlap,
                  verbose)
    if index:
        centres = gpd.GeoSeries.from_xy(
            [(r["bounds"][0] + r["bounds"][2]) / 2 for r in index],
            [(r["bounds"][1] + r["bounds"][3]) / 2 for r in index],
            crs=config.CRS)
        for row, km_mid in zip(index, station.km_of(to_nov(scene, centres))):
            row["reach"] = reach
            row["km"] = round(float(km_mid), 3)
    return index


def reindex(index, split=None, min_d=None, res=None, overlap=None):
    """
    The station and the fold of every tile again, after the split has moved.

    Nothing in the pixels depends on the split, only the bookkeeping does, so
    a new split does not mean cutting the scenes again. How a tile gets its
    fold is the same as while tiling: the majority of the boulders in its
    inner region, and for an empty tile its own centre. The count of those
    boulders has to come out as it stands in the index, which is the check.
    """
    from common import splits, station

    res = res or config.RES
    overlap = overlap or config.OVERLAP
    half = overlap * res / 2
    split = split or splits.read()

    for scene in sorted({row["scene"] for row in index}):
        own, km = labelled(scene, min_d)
        own["fold"] = splits.label(km, split)
        own.sindex
        rows = [row for row in index if row["scene"] == scene]
        centres = gpd.GeoSeries.from_xy(
            [(r["bounds"][0] + r["bounds"][2]) / 2 for r in rows],
            [(r["bounds"][1] + r["bounds"][3]) / 2 for r in rows],
            crs=config.CRS)
        for row, km_mid in zip(rows, station.km_of(to_nov(scene, centres))):
            b = row["bounds"]
            sel = inside(own, box(b[0] + half, b[1] + half,
                                  b[2] - half, b[3] - half))
            assert len(sel) == row["n_inner"], (
                f"{row['name']}: {len(sel)} boulders inside, "
                f"{row['n_inner']} in the index")
            row["fold"] = (str(sel["fold"].mode().iloc[0]) if len(sel)
                           else str(splits.label(km_mid, split)))
            row["km"] = round(float(km_mid), 3)
    return index
