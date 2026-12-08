"""The binned-aggregate redundancy gate with per-pair permutation seeds: its keep/reject sequence equals a per-candidate reference that permutes one column at a time."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters import _binned_numeric_agg_redundancy as agg
from mlframe.feature_selection.filters import _mi_greedy_cmi_fe as cmi_mod
from mlframe.feature_selection.filters._binned_numeric_agg_cands import HostCandidates

_NBINS = 6
_N_PERM = 8
_NULL_Z = 2.0
_SEED = 7


def _table() -> "tuple[pd.DataFrame, np.ndarray, dict, dict]":
    """Two (group, agg) pairs over one group column: ``c1`` and ``c2`` aggregate ``v``, ``c3`` aggregates ``w``; ``c1`` carries the target, the others are noise."""
    rng = np.random.default_rng(1)
    n = 600
    y = rng.integers(0, 2, n).astype(np.int64)
    X = pd.DataFrame({"g": rng.integers(0, 3, n), "v": rng.normal(size=n), "w": rng.normal(size=n)})
    feat = pd.DataFrame({"c1": 2.0 * y + rng.normal(size=n), "c2": rng.normal(size=n), "c3": rng.normal(size=n)})
    raw = {
        "c1": {"group_col": "g", "agg_col": "v"},
        "c2": {"group_col": "g", "agg_col": "v"},
        "c3": {"group_col": "g", "agg_col": "w"},
    }
    return X, y, raw, {"feat": feat}


def _src_bins(X: pd.DataFrame):
    """Three equal-count bins of a source column."""

    def bins(col: str) -> np.ndarray:
        """The rank bins of one source column."""
        return (X[col].rank(method="first") * 3 // (len(X) + 1)).astype(np.int64).to_numpy()

    return bins


def _reference_keep(X, y, raw, feat, pair_seeds: "dict") -> "list[str]":
    """The gate one candidate at a time: the CMI of the candidate about y given its sources, and for a candidate above the floor the null built one permuted
    column at a time from the pair's seed, its Gamma tail at the family-wise z."""
    bins = _src_bins(X)
    kept = []
    for nm in feat.columns:
        srcs = [c for c in (raw[nm]["group_col"], raw[nm]["agg_col"]) if c in X.columns]
        z = cmi_mod._renumber_joint(*[bins(c) for c in srcs])[0]
        cands = HostCandidates(feat, cmi_mod._quantile_bin, agg._candidate_codes)
        cand_bin = cands.codes(nm, _NBINS)
        cmi = cmi_mod._cmi_from_binned(cand_bin, y, z)
        if not (np.isfinite(cmi) and cmi >= 0.0):
            continue
        labels = agg._strata_permuted_labels(y, z, _N_PERM, pair_seeds[(raw[nm]["group_col"], raw[nm]["agg_col"])])
        null = np.array([cmi_mod._cmi_from_binned(cand_bin, labels[:, i], z) for i in range(_N_PERM)], dtype=np.float64)
        null = np.where(np.isfinite(null), null, 0.0)
        if cmi > agg._null_tail(null, _NULL_Z):
            kept.append(nm)
    return kept


def test_the_gate_keeps_what_the_per_candidate_reference_keeps(monkeypatch):
    """Candidates in order, the pair seeds drawn in pair order from the outer generator: the kept names match the reference on a small table."""
    monkeypatch.setattr(cmi_mod, "_cmi_gpu_enabled", lambda **kw: False)
    X, y, raw, frames = _table()
    feat = frames["feat"]
    pairs = list(dict.fromkeys((raw[nm]["group_col"], raw[nm]["agg_col"]) for nm in feat.columns))
    draws = np.random.default_rng(_SEED).integers(0, 2**63 - 1, size=len(pairs))
    pair_seeds = {key: int(s) for key, s in zip(pairs, draws)}
    expected = _reference_keep(X, y, raw, feat, pair_seeds)
    kept: list = []
    cands = HostCandidates(feat, cmi_mod._quantile_bin, agg._candidate_codes)
    agg._build_binned_agg_recipes(cands, raw, X, _src_bins(X), _NBINS, y, 0.0, np.random.default_rng(_SEED), _N_PERM, _NULL_Z, kept, None, linear_usability=False)
    assert "c1" in expected and kept == expected


def test_the_gate_is_repeatable_for_the_same_generator(monkeypatch):
    """The same outer generator gives the same kept names on a second run: the seeds are a function of the generator alone."""
    monkeypatch.setattr(cmi_mod, "_cmi_gpu_enabled", lambda **kw: False)
    X, y, raw, frames = _table()
    feat = frames["feat"]
    runs = []
    for _ in range(2):
        kept: list = []
        cands = HostCandidates(feat, cmi_mod._quantile_bin, agg._candidate_codes)
        agg._build_binned_agg_recipes(cands, raw, X, _src_bins(X), _NBINS, y, 0.0, np.random.default_rng(_SEED), _N_PERM, _NULL_Z, kept, None, linear_usability=False)
        runs.append(kept)
    assert runs[0] == runs[1]
