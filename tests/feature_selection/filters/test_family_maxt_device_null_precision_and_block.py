"""Device family gate: null maxima are rounded exactly like the observed values and the permutation block honours the index budget (run on a numpy stand-in for cupy)."""

import numpy as np

from mlframe.feature_selection.filters import _family_maxt_gate as G
from mlframe.feature_selection.filters import _family_maxt_gate_device as D


class _FakeFam(D._FamilyOnDevice):
    """A device family whose ``_parts`` are host blocks, so ``null_max`` runs without a card."""

    def __init__(self, n: int, values: np.ndarray) -> None:
        """Set only what ``null_max`` reads."""
        self.cp = np
        np.asarray  # noqa: B018
        self.y = np.zeros(n, dtype=np.int64)
        self.n, self.n_y, self.words = n, 2, (n + 63) // 64
        self._values = values

    def _parts(self, cls_host):
        """One ``(B, 1)`` block holding the preset value for each permutation row."""
        yield np.full((cls_host.shape[0], 1), self._values)


class _NpAsCupy:
    """numpy with the one cupy function ``null_max`` needs beyond numpy's own."""

    maximum = staticmethod(np.maximum)
    asnumpy = staticmethod(np.asarray)


def test_null_max_is_rounded_exactly_like_the_observed_values(monkeypatch):
    """The null maxima carry the rounding of the observed values they are compared with (the criterion dtype): a null maximum equal to an observed value in double precision
    stays equal after both are rounded, so a permutation tie still counts against the column. With the strict double criterion nothing is rounded."""
    from mlframe.feature_selection.filters._batch_mi_noise_gate_bits import crit_scores_to_host

    monkeypatch.setattr(G, "_permutation_block", lambda rng, y, m: np.zeros((m, y.shape[0]), dtype=np.int32))
    value = 1.0 + 1e-9
    monkeypatch.setenv("MLFRAME_CRIT_DTYPE_RELAXED", "1")
    fam = _FakeFam(64, value)
    fam.cp = _NpAsCupy
    got = fam.null_max(3, np.random.default_rng(0))
    observed = crit_scores_to_host(_NpAsCupy, np.array([value]))
    assert np.all(got == observed[0]) and observed[0] == np.float64(np.float32(value))
    monkeypatch.setenv("MLFRAME_CRIT_DTYPE_RELAXED", "0")
    assert np.all(fam.null_max(3, np.random.default_rng(0)) == value)
    assert crit_scores_to_host(_NpAsCupy, np.array([value]))[0] == value


def test_null_max_draws_permutations_in_blocks_within_the_index_budget(monkeypatch):
    """With a tiny index budget the device null draws small blocks, as the host null does, instead of a fixed 256."""
    sizes = []

    def _blk(rng, y, m):
        """Record the block size asked for."""
        sizes.append(m)
        return np.zeros((m, y.shape[0]), dtype=np.int32)

    monkeypatch.setattr(G, "_permutation_block", _blk)
    monkeypatch.setattr(G, "_PERM_BLOCK_BUDGET_BYTES", 64 * 2 * 10)  # 10 permutations of 64 rows at 2 bytes
    fam = _FakeFam(64, 0.5)
    fam.cp = _NpAsCupy
    out = fam.null_max(25, np.random.default_rng(0))
    assert out.shape == (25,)
    assert sizes == [10, 10, 5]
