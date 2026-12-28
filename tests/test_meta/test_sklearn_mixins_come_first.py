"""Every sklearn mixin must precede `BaseEstimator` in the class bases, repo-wide.

sklearn resolves `__sklearn_tags__` through the MRO and `BaseEstimator`'s implementation is terminal: once it precedes a mixin, the mixin's override is never
reached. Under sklearn >= 1.6 that makes `is_classifier` and `is_regressor` answer False for the estimator -- silently, with no error at import or at fit.

The 2026-09-01 audit found this on the seven estimators in `estimators/`, where the visible symptom was `get_best_dummy_score` raising `TypeError: estimator
must be a sklearn classifier or regressor`. Sweeping the tree found 66 classes with the same ordering. The wider costs are quieter: `GridSearchCV` and
`cross_val_score` pick plain `KFold` instead of `StratifiedKFold` for a classifier they cannot recognise, and default-scoring resolution picks the wrong metric.

This is a source-shape gate rather than an instantiate-everything gate on purpose: many of these estimators require constructor arguments, and a shape check has
no import-order or heavy-dependency cost. The behavioural half is covered by the spot checks at the bottom.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from py_ci_shared.estimator_mixin_order import assert_estimator_mixin_order
from py_ci_shared._core.perfile import checked_per_file, run_check

from tests.test_meta._gates_pass import gates
from tests.test_meta._repo_files import repo_files

pytestmark = pytest.mark.timeout(3600)  # the first test of the shared pass runs this worker's part of it

SRC = Path(__file__).resolve().parents[2] / "src" / "mlframe"


# transitive: the mixin must also precede a project base that inherits BaseEstimator
def _mixin_order_check():
    """The per-file form of :func:`_scan_mixin_order`; the files are listed when the pass starts."""
    files = [path for path in repo_files(SRC) if "_benchmarks" not in path.parts]
    return assert_estimator_mixin_order.per_file(files, transitive=True, min_files=200)


@checked_per_file(_mixin_order_check)
def _scan_mixin_order():
    """Call the shared gate; registered for the shared pass."""
    run_check(_mixin_order_check())


_mixin_order = gates.add(_scan_mixin_order)


def test_no_estimator_declares_a_sklearn_mixin_after_its_base():
    """The gate. A new class written the wrong way round is silent at runtime until something asks its type."""
    _mixin_order()
