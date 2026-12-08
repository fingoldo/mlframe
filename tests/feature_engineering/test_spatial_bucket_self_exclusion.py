"""knn_within_bucket_aggregate drops the query row's OWN entry (by tree index), not the first distance-0 entry, when the query pool is the reference pool."""

import numpy as np

from mlframe.feature_engineering.spatial import knn_within_bucket_aggregate


def test_bucket_aggregate_excludes_own_entry_among_coincident_duplicates() -> None:
    """Three coincident rows per site, k=2: each row's ring must hold the OTHER two labels, whatever order the tree ranks the ties in."""
    nan_row = [[np.nan, np.nan]]
    coords = np.array(nan_row + [[0.0, 0.0]] * 3 + [[5.0, 5.0]] * 3 + [[9.0, 9.0]] * 3, dtype=np.float64)
    labels = np.array([0.0, 1.0, 10.0, 100.0, 2.0, 20.0, 200.0, 3.0, 30.0, 300.0])
    bucket = np.array(["a", "a", "a", "a", "b", "b", "b", "a", "a", "a"])
    out = knn_within_bucket_aggregate(coords, coords, labels, q_bucket=bucket, ref_bucket=bucket, k=2, agg_fns=("mean",))
    expected = np.array([55.0, 50.5, 5.5, 110.0, 101.0, 11.0, 165.0, 151.5, 16.5])
    np.testing.assert_allclose(out["mean"][1:], expected)
    assert np.all(out["_nearest_distance"][1:] == 0.0)
