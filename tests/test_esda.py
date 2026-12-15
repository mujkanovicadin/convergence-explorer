import numpy as np
import pytest

from esda import knn_weights, moran_scatter, lisa_clusters, LISA_ORDER


def grid_coords(side=6):
    """side x side lattice of lon/lat points near the study area's latitude."""
    lon, lat = np.meshgrid(np.arange(side, dtype=float), 44 + np.arange(side, dtype=float) * 0.5)
    return np.column_stack([lon.ravel(), lat.ravel()])


def test_knn_weights_shape_and_row_sums():
    coords = grid_coords()
    W = knn_weights(coords, k=5)
    n = len(coords)
    assert W.shape == (n, n)
    assert np.allclose(W.sum(axis=1), 1.0)
    assert np.all(np.diag(W) == 0)
    assert np.all((W > 0).sum(axis=1) == 5)


def test_moran_scatter_positive_for_clustered_data():
    coords = grid_coords()
    W = knn_weights(coords, k=5)
    # Smooth east-west gradient -> strong positive spatial autocorrelation.
    y = coords[:, 0] + 0.01 * np.random.default_rng(0).normal(size=len(coords))
    res = moran_scatter(y, W)
    assert res.moran_i > 0.5
    assert len(res.quadrant) == len(coords)
    assert set(res.quadrant) <= {"High-High", "Low-Low", "High-Low", "Low-High"}


def test_moran_scatter_slope_matches_direct_formula():
    coords = grid_coords()
    W = knn_weights(coords, k=5)
    y = np.random.default_rng(1).normal(size=len(coords))
    res = moran_scatter(y, W)
    z = (y - y.mean()) / y.std()
    expected = (z @ (W @ z)) / (z @ z)
    assert res.moran_i == pytest.approx(expected)


def test_lisa_labels_valid_and_detects_clusters():
    coords = grid_coords()
    W = knn_weights(coords, k=5)
    y = coords[:, 0] + 0.01 * np.random.default_rng(2).normal(size=len(coords))
    res = lisa_clusters(y, W, permutations=199, seed=0)
    assert set(res.cluster) <= set(LISA_ORDER)
    assert len(res.p_value) == len(coords)
    assert np.all((res.p_value > 0) & (res.p_value <= 1))
    # A clean spatial gradient must yield significant HH and LL clusters.
    assert "High-High" in res.cluster
    assert "Low-Low" in res.cluster


def test_lisa_mostly_insignificant_for_random_data():
    coords = grid_coords()
    W = knn_weights(coords, k=5)
    y = np.random.default_rng(3).normal(size=len(coords))
    res = lisa_clusters(y, W, permutations=199, seed=0)
    share_ns = res.cluster.count("Not significant") / len(res.cluster)
    assert share_ns > 0.6
