"""The pair search vetoes a degenerate or noise-wrapped winner whether or not the shared candidate buffer fits in free RAM.

On the recompute path (no buffer holds the winner) the veto block used to find no winner values, skip both vetoes and let pairs such as ``max(log(x2), abs(x2 * x3))`` through: the selection depended on
the free RAM of the moment (a correlated copy of a signal column reached the output).
"""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest


def test_recomputed_winner_is_the_operator_on_the_operand_columns():
    """The winner column is the binary operator on the two operand columns of its transformations, scrubbed and in the buffer dtype."""
    from mlframe.feature_selection.filters._feature_engineering_pairs._pairs_score_steps import _recomputed_winner_column

    rng = np.random.default_rng(0)
    tv = rng.uniform(0.1, 2.0, (50, 4))
    tv[3, 1] = 0.0
    vars_tr = {(0, "identity"): 0, (1, "log"): 1, (2, "sqr"): 3}
    best = ((((0, "identity"), (2, "sqr"))), "div", 17)
    binary = {"div": lambda a, b: a / b, "add": lambda a, b: a + b}
    st = SimpleNamespace(_col_buf_1d=np.empty(1, dtype=np.float32))
    got = _recomputed_winner_column(st, (best[0], best[1], best[2]), vars_tr, binary, tv)
    want = (tv[:, 0] / tv[:, 3]).astype(np.float32)
    assert got.dtype == np.float32 and got.shape == (50,)
    np.testing.assert_allclose(got, want, rtol=1e-6)
    zero = _recomputed_winner_column(st, (((1, "log"), (0, "identity")), "div", 0), vars_tr, binary, tv)
    assert np.isfinite(zero).all()  # the division by the zeroed cell is scrubbed like the buffered column


@pytest.mark.slow
def test_no_buffer_path_selects_what_the_buffered_path_selects_on_correlated_copies(monkeypatch):
    """Several signal columns plus noisy copies of them: the same names with the candidate buffer refused as with it hoisted, and no copy in the output."""
    from sklearn.model_selection import train_test_split

    from mlframe.feature_selection.filters import _feature_engineering_mem_budget as mb
    from mlframe.feature_selection.filters.mrmr import MRMR
    from tests.feature_selection.fe.unary_credit.test_unary_credit_pass import _multi_frame

    X, y = _multi_frame(True)
    Xtr, _Xte, ytr, _yte = train_test_split(X, y, test_size=0.4, random_state=1)

    def fit():
        """Names of a fit with a fixed seed (the fit cache is emptied: an identical second fit would be replayed, not run)."""
        MRMR._FIT_CACHE.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return sorted(str(n) for n in MRMR(verbose=0, random_state=0, n_jobs=1, fe_max_steps=1).fit(Xtr, ytr).get_feature_names_out())

    buffered = fit()
    real = mb._decide_hoist_shared_buffer
    monkeypatch.setattr(mb, "_decide_hoist_shared_buffer", lambda buf, *a, **k: (False, buf, real(buf, *a, **k)[2]))
    recomputed = fit()
    assert recomputed == buffered
    assert not [n for n in recomputed if any(c in n for c in ("c1", "c2", "c3", "c4"))], recomputed
