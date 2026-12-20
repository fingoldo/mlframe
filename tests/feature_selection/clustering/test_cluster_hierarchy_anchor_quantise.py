"""The hierarchy quantises only the anchor columns: their codes are the codes a quantisation of the whole frame gives them, and the hierarchy is the one built from the whole frame."""

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters import _cluster_hierarchy as H


def test_anchor_codes_equal_the_whole_frame_codes():
    """Codes and bin counts of the kept columns are those of the full quantisation, in the frame's order."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame({f"c{i}": rng.standard_normal(3000).astype(np.float32) for i in range(12)})
    X["c3"] = np.round(X["c3"])
    fd, fn, names = H._quantize_for_su(X)
    keep = {"c9", "c3", "c7"}
    fd_k, fn_k, names_k = H._quantize_for_su(X, only=keep)
    assert names_k == ["c3", "c7", "c9"]
    pos = [names.index(c) for c in names_k]
    np.testing.assert_array_equal(fd_k, fd[:, pos])
    np.testing.assert_array_equal(fn_k, np.asarray(fn)[pos])
    fa, _fna, na = H._quantize_for_su(X.to_numpy(), only={"col_2", "col_5"})
    assert na == ["col_2", "col_5"]
    np.testing.assert_array_equal(fa, fd[:, [2, 5]])


def test_hierarchy_is_the_one_built_from_every_column(monkeypatch):
    """The anchor-only quantisation gives the same levels as quantising every column."""
    rng = np.random.default_rng(1)
    base = rng.standard_normal((4000, 3))
    cols = {}
    for g in range(3):
        for r in range(3):
            cols[f"g{g}_{r}"] = (base[:, g] + 0.3 * rng.standard_normal(4000)).astype(np.float32)
    cols["a01"] = (base[:, 0] + base[:, 1]).astype(np.float32)
    X = pd.DataFrame(cols)
    summary = {"cluster_anchors_names": {"g0_0": [], "g1_0": [], "g2_0": [], "a01": []}}
    got = H.build_cluster_hierarchy(summary, X, super_tau=0.05)
    real = H._quantize_for_su
    monkeypatch.setattr(H, "_quantize_for_su", lambda X, only=None: real(X))
    assert got == H.build_cluster_hierarchy(summary, X, super_tau=0.05)
