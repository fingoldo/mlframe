"""``orthonormal_block`` (Gram eigen decomposition, two passes) spans the column space the SVD of the block gives and is orthonormal, with collinear and nearly collinear columns too.

The Householder QR it replaced is the reference only for a full-rank block: on an exact duplicate column it keeps a rounding-noise direction as that column's ``q`` and orthogonalises every later column against it, so the basis it kept missed
about one percent of the column space (the SVD reference below differs from it by 1e-2 there)."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters._unary_credit_interaction import orthonormal_block


def _svd_basis(block: np.ndarray) -> np.ndarray:
    """The left singular vectors of the block whose singular value clears 1e-7 of the largest."""
    u, s, _ = np.linalg.svd(block, full_matrices=False)
    return u[:, s > 1e-7 * s[0]]


def _block(kind: str, rng: np.random.Generator, n: int = 6000) -> np.ndarray:
    """A block ``[v, v * hats]`` of a column: full rank, with an exact duplicate (basis column of ones), or with a near duplicate."""
    v = rng.uniform(0.5, 3.0, n)
    hats = np.column_stack([np.maximum(0.0, rng.standard_normal(n) - t) for t in np.linspace(-1, 1, 8)])
    basis = np.column_stack([np.ones(n) if kind == "exact" else rng.standard_normal(n), hats])
    if kind == "near":
        basis[:, 1] = basis[:, 0] * 1.0 + 1e-9 * rng.standard_normal(n)
    out = np.column_stack([v, v[:, None] * basis])
    return out - out.mean(axis=0)


@pytest.mark.parametrize("kind", ["full", "exact", "near"])
def test_same_span_as_the_svd_basis_and_orthonormal(kind):
    """Projection of random vectors on the two bases agrees to 1e-8; the columns are orthonormal to 1e-10."""
    rng = np.random.default_rng(3)
    block = _block(kind, rng)
    q_new, q_old = orthonormal_block(block), _svd_basis(block)
    assert q_new.shape[1] == q_old.shape[1]
    np.testing.assert_allclose(q_new.T @ q_new, np.eye(q_new.shape[1]), atol=1e-10)
    v = rng.standard_normal((block.shape[0], 5))
    np.testing.assert_allclose(q_new @ (q_new.T @ v), q_old @ (q_old.T @ v), atol=1e-8)


def test_a_zero_block_has_no_direction():
    """No column, no direction (the form is not a candidate)."""
    assert orthonormal_block(np.zeros((100, 4))).shape == (100, 0)
