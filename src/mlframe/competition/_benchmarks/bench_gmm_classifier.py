"""cProfile benchmark for ``mlframe.competition.gmm_classifier``.

COMPETITION/EXPLORATORY USE ONLY -- see ``mlframe.competition`` package docstring.

Run directly: ``python -m mlframe.competition._benchmarks.bench_gmm_classifier``
"""
from __future__ import annotations

import functools

import numpy as np

from mlframe.competition._benchmarks._cprofile_bench_shared import cprofile_main
from mlframe.competition.gmm_classifier import GaussianMixtureClassifier


def _make_dataset(n: int, n_features: int, seed: int):
    rng = np.random.default_rng(seed)
    n_per_bucket = n // 4
    # The two classes share their centers on purpose: they differ only in covariance (0.5 vs 3.5), a variance-only separation that exercises the
    # per-class covariance path; this script times the code and reports no accuracy (02-F4).
    class0_centers = [np.full(n_features, -0.5), np.full(n_features, 0.5)]
    class1_centers = [np.full(n_features, -0.5), np.full(n_features, 0.5)]
    X_parts, y_parts = [], []
    for center in class0_centers:
        X_parts.append(rng.multivariate_normal(center, np.eye(n_features) * 0.5, size=n_per_bucket))
        y_parts.append(np.zeros(n_per_bucket, dtype=int))
    for center in class1_centers:
        X_parts.append(rng.multivariate_normal(center, np.eye(n_features) * 3.5, size=n_per_bucket))
        y_parts.append(np.ones(n_per_bucket, dtype=int))
    X = np.concatenate(X_parts, axis=0)
    y = np.concatenate(y_parts, axis=0)
    perm = rng.permutation(len(y))
    return X[perm], y[perm]


def _setup():
    """Datasets built once, outside the profiled window."""
    return [(_make_dataset(n, f, seed=0), _make_dataset(n, f, seed=1)[0]) for n, f in [(2_000, 10), (5_000, 20), (10_000, 30)]]


def _run_once(cases) -> None:
    for (X_train, y_train), X_test in cases:
        clf = GaussianMixtureClassifier(n_components_per_class=2, random_state=0)
        clf.fit(X_train, y_train)
        clf.predict_proba(X_test)
        clf.predict(X_test)


main = functools.partial(cprofile_main, _run_once, _setup)


if __name__ == "__main__":
    main()
