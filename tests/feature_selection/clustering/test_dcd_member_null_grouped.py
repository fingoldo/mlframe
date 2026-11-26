"""The member permutation null of the DCD swap counts the occupied (conditioning class, x) cells of each draw by grouping the rows by class once, instead of zeroing and scanning a dense (classes x nb_x) histogram per draw
and per joint (``GROUPED_MIN_CELLS``). The draws, the partitions and the p-value are those of the dense kernel; the entropies agree to the summation order."""

import numpy as np

from mlframe.feature_selection.filters._dynamic_cluster_discovery import _dcd_swap_null as N
from mlframe.feature_selection.filters.info_theory import conditional_mi, entropy, merge_vars
from mlframe.feature_selection.filters._numba_utils import unpack_and_sort
from tests.feature_selection.clustering.test_dcd_member_null_parallel import _make_state, _serial_member_pvalue


def _wide_conditioning(n=30000, ncols=16, nb=12, seed=3):
    """Codes whose conditioning set is near-distinct (many classes), so the dense histogram of one draw has more than ``GROUPED_MIN_CELLS`` cells."""
    rng = np.random.default_rng(seed)
    data = rng.integers(0, nb, size=(n, ncols)).astype(np.int32)
    data[:, 0] = np.clip((data[:, 1] + data[:, 2] + rng.integers(0, 3, n)) // 2, 0, nb - 1)  # a member that carries signal about the conditioning set
    return data, np.full(ncols, nb, dtype=np.int64)


def test_the_grouped_kernel_counts_the_same_exceeding_draws_as_the_dense_one():
    """Same shuffles, same classes: the number of draws at or above ``member_rel`` is equal for the dense and the grouped kernel, for thresholds below, inside and above the null."""
    data, nbins = _wide_conditioning()
    member, y, z = 0, 15, np.array([1, 2, 3, 4, 5], dtype=np.int64)
    zc, fz, znc = merge_vars(data, z, None, nbins)
    yzc, fyz, yznc = merge_vars(data, unpack_and_sort(np.array([y]), z), None, nbins)
    h_z, h_yz = float(entropy(fz)), float(entropy(fyz))
    rng = np.random.default_rng(5)
    col = data[:, member].astype(np.int8)
    shuffles = np.empty((60, col.shape[0]), dtype=np.int8)
    for b in range(60):
        s = col.copy()
        rng.shuffle(s)
        shuffles[b] = s
    order_z, start_z = N._group_layout(zc.astype(np.int64), int(znc))
    order_yz, start_yz = N._group_layout(yzc.astype(np.int64), int(yznc))
    ks = np.arange(col.shape[0] + 1, dtype=np.float64)
    clogc = ks * np.log(np.maximum(ks, 1.0))
    vals = [float(N.conditional_mi_col(shuffles[b].astype(np.int64), 12, zc.astype(np.int64), int(znc), yzc.astype(np.int64), int(yznc), h_z, h_yz)) for b in range(60)]
    for rel in (0.0, float(np.quantile(vals, 0.5)) + 1e-9, float(np.quantile(vals, 0.9)) + 1e-9, max(vals) + 1.0):  # off any draw's value: a tie at 1e-15 is the one place the summation order can show
        dense = N._member_null_cmi_prange(shuffles.astype(np.int64), 12, zc.astype(np.int64), int(znc), yzc.astype(np.int64), int(yznc), h_z, h_yz, rel)
        grouped = N._member_null_cmi_prange_grouped(shuffles, 12, order_z, start_z, order_yz, start_yz, clogc, h_z, h_yz, rel)
        assert dense == grouped, f"member_rel={rel}: dense {dense} vs grouped {grouped}"


def test_the_p_value_through_run_member_null_equals_the_serial_reference(monkeypatch):
    """``run_member_null`` on the grouped path agrees with the exact mutate-restore serial null (one 1/(B+1) tie flip allowed) and takes the same accept/reject decision."""
    monkeypatch.setattr(N, "GROUPED_MIN_CELLS", 1 << 10)  # the fixture is small: force the grouped route
    called = []
    real = N._member_null_cmi_prange_grouped
    monkeypatch.setattr(N, "_member_null_cmi_prange_grouped", lambda *a, **k: called.append(1) or real(*a, **k))
    data, nbins = _wide_conditioning(n=24000)
    member, y_idx, z_idx, B = 0, 15, [1, 2, 3, 4, 5], 99
    y = np.array([y_idx], dtype=np.int64)
    z = np.sort(np.array(z_idx, dtype=np.int64))
    member_rel = float(conditional_mi(factors_data=data, x=np.array([member]), y=y, z=z, var_is_nominal=None, factors_nbins=nbins, entropy_cache=None, can_use_x_cache=False, can_use_y_cache=False))
    p_serial = _serial_member_pvalue(data.copy(), nbins, member, y_idx, z_idx, member_rel, B, seed=999)
    state = _make_state(data.copy(), nbins)
    state._perm_seed = 999 - member
    p = N.run_member_null(state=state, member_idx=member, member_rel=member_rel, B_=B, anchor=0, target=y, S_minus_anchor=list(z_idx))
    assert called, "the grouped kernel must have run"
    assert (p_serial < 0.05) == (p < 0.05) and abs(p_serial - p) <= 1.0 / (B + 1) + 1e-12


def test_below_the_cell_threshold_the_dense_kernel_is_still_the_one_used(monkeypatch):
    """With the threshold above the fixture's cell count the grouped kernel is not called (the small-joint behaviour is unchanged)."""
    data, nbins = _wide_conditioning(n=6000)
    monkeypatch.setattr(N, "GROUPED_MIN_CELLS", 1 << 40)
    called = []
    monkeypatch.setattr(N, "_member_null_cmi_prange_grouped", lambda *a, **k: called.append(1) or 0)
    state = _make_state(data, nbins)
    y = np.array([15], dtype=np.int64)
    p = N.run_member_null(state=state, member_idx=0, member_rel=0.0, B_=20, anchor=2, target=y, S_minus_anchor=[1, 2, 3])
    assert not called and 0.0 < p <= 1.0
