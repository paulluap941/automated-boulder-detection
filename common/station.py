"""
Distance along the river, one axis for all five scenes.

The drawn axis covers the 26 km that were mapped by hand, the imagery runs for
68 km, and both are the same river. So the station is measured in the corridor
instead: the corridor polygon is rasterized to a 10 m grid, every cell is
joined to its neighbours, and the kilometre of a cell is the shortest path
through them to the upstream end. Kilometre 0 is the cell farthest from the
downstream end of the drawn axis. The grid is built once and cached next to
the archive, because the split and every tile ask for it.

All five scenes are stationed on this one grid, so a kilometre is the same
place in each of them. That is what lets the river be cut once for all scenes
and the analysis put them on one axis.
"""
import numpy as np
import geopandas as gpd
from rasterio.features import rasterize
from rasterio.transform import from_origin
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from shapely.ops import linemerge

import config

_CACHE = {}


def cache_path():
    return config.DATA / "station.npz"


def _corridor():
    """
    The pre corridor, for all five scenes.

    The post corridor covers two and a half times the area, so a station built
    on the union would run shorter and every kilometre in the hand check would
    move. Objects outside the narrower band take the station of the nearest
    cell in it, which is what the check did as well.
    """
    return gpd.read_file(config.MASKS / "korridor_vantor_pre.gpkg").to_crs(
        config.CRS).union_all()


def build(verbose=True):
    cell = config.STATION_CELL
    corr = _corridor()
    axis = gpd.read_file(config.VANTOR_AXIS).to_crs(config.CRS)
    line = (linemerge(axis.geometry.union_all()) if len(axis) > 1
            else axis.geometry.iloc[0])

    xmin, ymin, xmax, ymax = corr.bounds
    xmin, ymin = xmin - cell, ymin - cell
    w = int(np.ceil((xmax - xmin) / cell)) + 2
    h = int(np.ceil((ymax - ymin) / cell)) + 2
    tr = from_origin(xmin, ymin + h * cell, cell, cell)
    grid = rasterize([corr], out_shape=(h, w), transform=tr,
                     all_touched=True).astype(bool)
    rr, cc = np.nonzero(grid)
    idx = -np.ones((h, w), np.int64)
    idx[rr, cc] = np.arange(len(rr))

    rows, cols, vals = [], [], []
    for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:
        r2, c2 = rr + dr, cc + dc
        ok = (r2 >= 0) & (r2 < h) & (c2 >= 0) & (c2 < w)
        j = np.where(ok, idx[np.clip(r2, 0, h - 1), np.clip(c2, 0, w - 1)], -1)
        m = j >= 0
        rows.append(np.arange(len(rr))[m])
        cols.append(j[m])
        vals.append(np.full(int(m.sum()), cell * (np.sqrt(2) if dr and dc else 1.0)))
    n = len(rr)
    graph = coo_matrix((np.concatenate(vals),
                        (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))

    xy = np.column_stack([xmin + (cc + 0.5) * cell,
                          ymin + h * cell - (rr + 0.5) * cell])
    start = cKDTree(xy).query(np.asarray(line.coords[-1]))[1]
    away = dijkstra(graph, directed=False, indices=start)
    top = int(np.nanargmax(np.where(np.isfinite(away), away, -1)))
    km = dijkstra(graph, directed=False, indices=top) / 1000.0

    good = np.isfinite(km)
    np.savez(cache_path(), xy=xy[good], km=km[good])
    if verbose:
        print(f"{int(good.sum())} corridor cells of {cell:.0f} m, "
              f"the river runs from 0 to {km[good].max():.2f} km")
    return xy[good], km[good]


def grid(rebuild=False):
    if rebuild or not cache_path().exists():
        _CACHE["km"] = build()
    if "km" not in _CACHE:
        z = np.load(cache_path())
        _CACHE["km"] = (z["xy"], z["km"])
    return _CACHE["km"]


def km_of(geoms):
    """station of the nearest corridor cell, in km"""
    xy, km = grid()
    cent = gpd.GeoSeries(geoms, crs=config.CRS).centroid
    _, j = cKDTree(xy).query(np.column_stack([cent.x, cent.y]))
    return km[j]


def length():
    return float(grid()[1].max())
