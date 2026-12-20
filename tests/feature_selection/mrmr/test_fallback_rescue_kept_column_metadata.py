"""Metadata of the never-empty fallback describes the kept column, and the rescue permutation null follows ``random_seed``."""

from __future__ import annotations

import numpy as np

from mlframe.feature_selection.filters._mrmr_fit_impl._finalise import _commit_fallback_support, _rescue_seed


class _Est:
    """The few attributes ``_commit_fallback_support`` reads and writes on an estimator."""

    feature_names_in_ = np.array(["a", "b"], dtype=object)
    n_features_in_ = 2
    n_features_ = 0
    support_ = None
    fallback_used_ = False
    fallback_metadata_ = None


def test_top_mi_is_the_kept_columns_not_the_global_best():
    """When the rescue keeps the second candidate, ``top_mi`` reports that column's MI."""
    est = _Est()
    raw_mi = [(0, 0.5, 0), (1, 0.04, 1)]
    _commit_fallback_support(est, [1], raw_mi, 0, 1, p_value=0.0001, top_mi=0.04)
    assert est.fallback_metadata_["top_mi"] == 0.04
    assert est.fallback_metadata_["uninformative"] is False
    assert est.fallback_metadata_["n_scored_candidates"] == 2


def test_empty_candidate_list_with_a_known_kept_mi_is_not_flagged_uninformative():
    """A kept column found outside ``_raw_mi`` (empty list) with a real MI and a passing p-value is informative."""
    est = _Est()
    _commit_fallback_support(est, [0], [], 0, 1, p_value=0.0001, top_mi=0.2)
    assert est.fallback_metadata_["top_mi"] == 0.2
    assert est.fallback_metadata_["uninformative"] is False


def test_rescue_seed_follows_random_seed():
    """The rescue seed is the estimator's integer ``random_seed`` and 0 when it is unset or not an integer."""

    class _S:
        """Estimator stub with a seed."""

        random_seed = 7

    class _N:
        """Estimator stub without one."""

        random_seed = None

    assert _rescue_seed(_S()) == 7
    assert _rescue_seed(_N()) == 0
    assert _rescue_seed(object()) == 0
