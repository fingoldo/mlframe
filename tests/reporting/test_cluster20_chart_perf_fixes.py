"""Regression tests for audit 20-F20..F24: chart data prep stays exact while no longer doing O(n) Python or full-length passes."""

import numpy as np
import pandas as pd


def _old_top1_loop(sorted_y_true, sorted_y_score, group_starts, sizes, buckets):
    """The per-query Python loop this replaced, kept as the reference."""
    correct = [0] * len(buckets)
    counts = [0] * len(buckets)
    for gi in range(int(sizes.size)):
        n = int(sizes[gi])
        if n < 2:
            continue
        lo_i = int(group_starts[gi])
        rels_q = sorted_y_true[lo_i : lo_i + n]
        scores_q = sorted_y_score[lo_i : lo_i + n]
        rel_max = rels_q.max()
        if rel_max <= 0:
            continue
        finite = np.isfinite(scores_q)
        if not finite.any():
            continue
        top = int(np.argmax(scores_q)) if finite.all() else int(np.nanargmax(scores_q))
        ok = rels_q[top] == rel_max
        for b_idx, (blo, bhi) in enumerate(buckets):
            if blo <= n <= bhi:
                counts[b_idx] += 1
                if ok:
                    correct[b_idx] += 1
                break
    return correct, counts


def test_vectorised_top1_by_query_size_matches_the_loop():
    """20-F20: identical counts on random queries with NaN, +-inf, ties, size-1 and no-relevant groups."""
    from mlframe.reporting.charts.ltr import _top1_correct_by_bucket

    buckets = [(2, 3), (4, 5), (6, 8), (9, 15), (16, 10**9)]
    rng = np.random.default_rng(0)
    for trial in range(30):
        sizes = rng.integers(1, 25, size=int(rng.integers(1, 60)))
        starts = np.concatenate([[0], np.cumsum(sizes)])
        n = int(starts[-1])
        rels = rng.integers(0, 3, size=n).astype(float)
        scores = np.round(rng.normal(size=n), 1)
        scores[rng.random(n) < 0.08] = np.nan
        scores[rng.random(n) < 0.03] = np.inf
        scores[rng.random(n) < 0.03] = -np.inf
        want = _old_top1_loop(rels, scores, starts, sizes, buckets)
        got = _top1_correct_by_bucket(rels, scores, starts, sizes, buckets)
        assert got == want, trial


def test_bounded_probe_for_non_scalar_object_columns():
    """20-F22/F24: a list-holding column is detected from the head, strings are not, and the scan is bounded."""
    from mlframe.reporting.charts._coerce_shared import holds_non_scalar_elements

    assert holds_non_scalar_elements(pd.Series([None, [1, 2], [3, 4]], dtype=object))
    assert holds_non_scalar_elements(pd.Series([np.zeros(2)] * 5, dtype=object))
    assert not holds_non_scalar_elements(pd.Series(["a", "b", None], dtype=object))
    late = pd.Series(["a"] * 5000 + [[1, 2]], dtype=object)
    assert not holds_non_scalar_elements(late, probe_rows=1000)  # the probe is bounded by design
    assert holds_non_scalar_elements(late, probe_rows=6000)


def test_residual_bins_use_one_sort_and_keep_the_same_rows():
    """20-F21: the per-bin rows from one stable sort equal the boolean-mask rows."""
    rng = np.random.default_rng(1)
    which = rng.integers(0, 20, 50_000)
    resid = rng.normal(size=50_000)
    w16 = which.astype(np.int16)
    order = np.argsort(w16, kind="stable")
    bounds = np.searchsorted(w16[order], np.arange(21))
    for b in range(20):
        assert np.array_equal(resid[order[bounds[b] : bounds[b + 1]]], resid[which == b])


def test_pdp_panel_densifies_the_frame_once(monkeypatch):
    """20-F18: pdp_panel calls _as_2d once and passes the view to compute_pdp and the support note."""
    from mlframe.reporting.charts import pdp_ice

    class _Model:
        """Linear toy model."""

        def predict(self, X):
            """Return the first column."""
            return np.asarray(X)[:, 0] if not hasattr(X, "iloc") else X.iloc[:, 0].to_numpy()

    calls = []
    real = pdp_ice._as_2d

    def counting(X):
        """Count and delegate."""
        calls.append(1)
        return real(X)

    monkeypatch.setattr(pdp_ice, "_as_2d", counting)
    X = pd.DataFrame(np.random.default_rng(0).normal(size=(500, 3)), columns=list("abc"))
    pdp_ice.pdp_panel(_Model(), X, 0, grid=10, sample=200)
    assert len(calls) == 1


def test_model_card_verdict_uses_the_debiased_ece_when_present():
    """20-F14: a plug-in ECE above the red line does not downgrade a card whose debiased ECE is small."""
    from mlframe.reporting.charts.model_card import ECE_RED, _classification_verdict

    base = {"ROC_AUC": 0.95, "ECE": ECE_RED + 0.05}
    assert _classification_verdict(base).label == "MISCALIBRATED"
    fixed = dict(base, ECE_debiased=0.01)
    verdict = _classification_verdict(fixed)
    assert verdict.color == "green" and "debiased ECE=0.010" in verdict.reason
