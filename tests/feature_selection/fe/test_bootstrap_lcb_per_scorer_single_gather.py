"""``_bootstrap_lcb_per_scorer`` gathers each bootstrap resample once for all scorers and returns the per-scorer LCBs the per-scorer loop gave."""

import numpy as np

from mlframe.feature_selection.filters import _orth_auto_scorer_fe as m
from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype


def _reference(x, y, boot_idx, seed, call, pre):
    """The previous shape of the loop: one gather per (scorer, draw)."""
    out = {}
    for s in m.SCORER_NAMES:
        if pre is not None and s in pre:
            out[s] = m._compute_lcb(pre[s])
            continue
        vals = np.empty(len(boot_idx), dtype=np.float64)
        for b, idx in enumerate(boot_idx):
            vals[b] = call(s, np.asarray(x[idx], dtype=_crit_np_dtype()), y[idx], seed + b)  # the resample in the criterion dtype, as the batched path reads it
        out[s] = m._compute_lcb(vals)
    return out


def test_single_gather_per_draw_and_same_lcbs():
    """Same LCBs as the per-scorer loop, with and without precomputed scorers, and as many gathers as draws."""
    rng = np.random.default_rng(1)
    n = 400
    x = rng.standard_normal(n)
    y = rng.standard_normal(n)
    boot_idx = [rng.integers(0, n, n) for _ in range(6)]

    def call(name, xv, yv, seed):
        """A deterministic scorer depending on the name, the data and the seed."""
        return float(abs(np.corrcoef(xv, yv)[0, 1]) * (1 + len(name) % 3) + seed * 1e-3)

    pre = {m.SCORER_NAMES[0]: rng.random(6)}
    for given in (None, pre):
        assert m._bootstrap_lcb_per_scorer(x, y, boot_idx, 7, call, given) == _reference(x, y, boot_idx, 7, call, given)

    gathers = []

    class Spy(np.ndarray):
        """ndarray whose fancy indexing is counted."""

        def __getitem__(self, key):
            """Count the array-index gathers."""
            if isinstance(key, np.ndarray):
                gathers.append(1)
            return super().__getitem__(key)

    m._bootstrap_lcb_per_scorer(x.view(Spy), y.view(Spy), boot_idx, 7, call, None)
    assert len(gathers) == 2 * len(boot_idx)  # x and y once per draw, whatever the number of scorers
