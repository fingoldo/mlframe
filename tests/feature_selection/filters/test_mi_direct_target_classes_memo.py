"""The analytic-null path of ``mi_direct`` builds the target classes of a code matrix once: later calls reuse them, give the same MI and confidence, and an in-place edit of the target column is not served stale."""

import numpy as np

from mlframe.feature_selection.filters import _permutation_mi_direct_paths as P
from mlframe.feature_selection.filters.info_theory import merge_vars
from mlframe.feature_selection.filters.permutation import mi_direct


def _codes(n=60000, p=6, seed=0):
    """An int8 code matrix: column 0 the target (3 classes), the others codes of up to 10 bins, column 1 related to the target."""
    rng = np.random.default_rng(seed)
    fd = rng.integers(0, 10, (n, p)).astype(np.int8)
    fd[:, 0] = rng.integers(0, 3, n)
    fd[:, 1] = np.where(rng.random(n) < 0.3, fd[:, 0] * 3, fd[:, 1])
    return fd, np.array([3] + [10] * (p - 1), dtype=np.int64)


def test_target_classes_are_built_once_and_results_unchanged(monkeypatch):
    """Two relevances against the same target: one merge of the target, the same numbers as with the memo bypassed."""
    fd, nb = _codes()
    calls = []
    real = P.merge_vars

    def counting(*_args, **kw):
        """The real merge, counted."""
        calls.append(tuple(kw["vars_indices"]))
        return real(*_args, **kw)

    monkeypatch.setattr(P, "merge_vars", counting)
    monkeypatch.setattr(P, "_TARGET_MEMO", {})
    got = [mi_direct(fd, x=(j,), y=(0,), factors_nbins=nb, npermutations=10) for j in (1, 2, 3)]
    assert calls.count((0,)) == 1
    monkeypatch.setattr(P, "_target_classes", lambda fd_, y_, nb_, dt_: real(factors_data=fd_, vars_indices=y_, var_is_nominal=None, factors_nbins=nb_, dtype=dt_)[:2])
    want = [mi_direct(fd, x=(j,), y=(0,), factors_nbins=nb, npermutations=10) for j in (1, 2, 3)]
    assert got == want


def test_an_edited_target_column_is_not_served_stale(monkeypatch):
    """Editing the target column in place (on the probed rows) gives the classes of the new values."""
    fd, nb = _codes(n=1000)
    monkeypatch.setattr(P, "_TARGET_MEMO", {})
    first, _ = P._target_classes(fd, (0,), nb, np.int32)
    fd[:, 0] = (fd[:, 0] + 1) % 3
    second, _ = P._target_classes(fd, (0,), nb, np.int32)
    ref, _, _ = merge_vars(factors_data=fd, vars_indices=(0,), var_is_nominal=None, factors_nbins=nb, dtype=np.int32)
    np.testing.assert_array_equal(second, ref)
    assert not np.array_equal(first, second) or np.array_equal(first, ref)


def test_served_arrays_are_read_only(monkeypatch):
    """The shared classes cannot be edited by a caller."""
    fd, nb = _codes(n=1000)
    monkeypatch.setattr(P, "_TARGET_MEMO", {})
    c, f = P._target_classes(fd, (0,), nb, np.int32)
    assert not c.flags.writeable and not f.flags.writeable
