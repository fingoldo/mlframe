"""The per-partner designs of the interaction credit built on threads equal the serial build."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters._unary_credit_interaction import _build_designs, design_threads, partner_basis
from mlframe.feature_selection.filters._unary_credit_stats import candidate_forms


def _inputs(seed: int = 0, n: int = 1200, partners: int = 5):
    """A column, a target, the other columns as mains and the partner bases of a small frame."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.5, 3.0, (n, partners + 1))
    y = X[:, 0] ** 2 / X[:, 1] + 0.3 * rng.standard_normal(n)
    mains = [X[:, k] for k in range(1, partners + 1)]
    bases = [partner_basis(X[:, k], X[:, k]) for k in range(1, partners + 1)]
    return X[:, 0], y, mains, bases, candidate_forms(X[:, 0])


@pytest.mark.parametrize("threads", ["0", "1", "4"])
def test_threaded_designs_equal_the_serial_ones(monkeypatch, threads):
    """The residuals and every form's orthonormal block are bit-identical whatever the thread count."""
    x, y, mains, bases, forms = _inputs()
    monkeypatch.setenv("MLFRAME_CREDIT_THREADS", "0")
    serial = _build_designs(x, y, mains, bases, forms)
    monkeypatch.setenv("MLFRAME_CREDIT_THREADS", threads)
    built = _build_designs(x, y, mains, bases, forms)
    assert len(built) == len(serial) == len(bases)
    for a, b in zip(serial, built):
        np.testing.assert_array_equal(a.residual, b.residual)
        assert len(a.blocks) == len(b.blocks)
        from mlframe.feature_selection.filters._unary_credit_design_gpu import host_blocks

        for qa, qb in zip(host_blocks(a.blocks), host_blocks(b.blocks)):
            np.testing.assert_array_equal(qa, qb)


def test_thread_count_is_bounded_by_the_items_and_the_switch(monkeypatch):
    """Never more threads than partners; 0 and 1 mean serial; an unreadable value falls back to half the cores."""
    monkeypatch.setenv("MLFRAME_CREDIT_THREADS", "8")
    assert design_threads(3) == 3
    monkeypatch.setenv("MLFRAME_CREDIT_THREADS", "0")
    assert design_threads(10) == 1
    monkeypatch.setenv("MLFRAME_CREDIT_THREADS", "many")
    monkeypatch.setattr("os.cpu_count", lambda: 8)
    assert design_threads(100) == 4
    assert design_threads(2) == 2
    monkeypatch.setattr("os.cpu_count", lambda: None)
    assert design_threads(100) == 1
