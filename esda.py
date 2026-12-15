"""Exploratory spatial data analysis: Global/Local Moran's I with a
k-nearest-neighbour spatial weights matrix, kept independent of Streamlit
so the statistics can be unit-tested directly (see tests/test_esda.py).

Mirrors the thesis's Chapter 4 setup (k = 5 nearest neighbours,
row-standardized weights, 999 conditional permutations). Centroids are
vertex means of the geojson polygons rather than true area-weighted
centroids, so the live Global Moran's I can differ from the published
table by ~0.01; the published per-year values ship separately in
moran_i_by_year.csv and are treated as authoritative.
"""
from dataclasses import dataclass

import numpy as np

# Standard LISA cluster palette (Anselin): red = High-High, blue = Low-Low,
# orange = High-Low outlier, light blue = Low-High outlier.
LISA_COLORS = {
    "High-High": "#CA0020",
    "Low-Low":   "#0571B0",
    "High-Low":  "#F4A582",
    "Low-High":  "#92C5DE",
    "Not significant": "#555555",
}
LISA_ORDER = ["High-High", "Low-Low", "High-Low", "Low-High", "Not significant"]


def polygon_centroids(geojson: dict) -> dict:
    """Vertex-mean centroid of each feature, keyed by NUTS_ID."""
    out = {}
    for feature in geojson["features"]:
        coords = []

        def collect(c):
            if isinstance(c[0], (int, float)):
                coords.append(c)
            else:
                for x in c:
                    collect(x)

        collect(feature["geometry"]["coordinates"])
        arr = np.asarray(coords, dtype=float)
        out[feature["properties"]["NUTS_ID"]] = (arr[:, 0].mean(), arr[:, 1].mean())
    return out


def knn_weights(coords: np.ndarray, k: int = 5) -> np.ndarray:
    """Row-standardized k-nearest-neighbour weights from lon/lat coordinates,
    using a planar approximation with cos-latitude correction (adequate at
    the ex-Yugoslav spatial scale).
    """
    coords = np.asarray(coords, dtype=float)
    lat0 = np.deg2rad(coords[:, 1].mean())
    xy = np.column_stack([coords[:, 0] * np.cos(lat0), coords[:, 1]])
    d = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(d, np.inf)
    W = np.zeros_like(d)
    nearest = np.argsort(d, axis=1)[:, :k]
    for i, js in enumerate(nearest):
        W[i, js] = 1.0 / k
    return W


@dataclass
class MoranScatter:
    z: np.ndarray        # standardized values
    lag: np.ndarray      # spatial lag of z
    moran_i: float       # slope of lag on z == Global Moran's I
    quadrant: list       # High-High / Low-Low / High-Low / Low-High per region


def moran_scatter(y, W: np.ndarray) -> MoranScatter:
    """Moran scatterplot data: standardized income, its spatial lag, the
    Global Moran's I (OLS slope through the origin), and the quadrant of
    each observation.
    """
    y = np.asarray(y, dtype=float)
    z = (y - y.mean()) / y.std()
    lag = W @ z
    moran_i = float((z @ lag) / (z @ z))
    quadrant = [
        "High-High" if zi >= 0 and li >= 0 else
        "Low-Low"   if zi < 0 and li < 0 else
        "High-Low"  if zi >= 0 else
        "Low-High"
        for zi, li in zip(z, lag)
    ]
    return MoranScatter(z=z, lag=lag, moran_i=moran_i, quadrant=quadrant)


@dataclass
class LisaResult:
    local_i: np.ndarray
    p_value: np.ndarray
    cluster: list  # LISA_ORDER label per region


def lisa_clusters(y, W: np.ndarray, permutations: int = 999,
                  alpha: float = 0.05, seed: int = 42) -> LisaResult:
    """Local Moran's I with conditional permutation inference (Anselin 1995):
    each region's own value is held fixed while neighbour values are drawn
    from the remaining regions. Regions significant at `alpha` are labelled
    by their Moran-scatter quadrant; the rest are 'Not significant'.
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    z = (y - y.mean()) / y.std()
    lag = W @ z
    local_i = z * lag

    k = int(round(1.0 / W[W > 0].min()))  # neighbours per region (row-standardized kNN)
    rng = np.random.default_rng(seed)
    p = np.empty(n)
    for i in range(n):
        pool = np.delete(z, i)
        draws = rng.random((permutations, n - 1)).argsort(axis=1)[:, :k]
        sim = z[i] * pool[draws].mean(axis=1)
        if local_i[i] >= 0:
            p[i] = (np.sum(sim >= local_i[i]) + 1) / (permutations + 1)
        else:
            p[i] = (np.sum(sim <= local_i[i]) + 1) / (permutations + 1)

    cluster = []
    for zi, li, pi in zip(z, lag, p):
        if pi >= alpha:
            cluster.append("Not significant")
        elif zi >= 0 and li >= 0:
            cluster.append("High-High")
        elif zi < 0 and li < 0:
            cluster.append("Low-Low")
        elif zi >= 0:
            cluster.append("High-Low")
        else:
            cluster.append("Low-High")
    return LisaResult(local_i=local_i, p_value=p, cluster=cluster)
