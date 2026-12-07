"""Kernel-tuning entries of the diff-basis construction (``_orthogonal_diff_basis_fe``): the pair difference, the polynomial cells of one fitted domain and the
non-polynomial cells of one column, each host against its device twin, swept in every placement. The keys are the row counts.

The twin helpers ``affine_domain_dev``, ``affine_params`` and ``domain_real`` have no entry: the host ``fit`` of fourier and pade returns the domain ``z`` together with its
parameters, so no host caller maps a column through an affine domain on its own; ``nonpoly_cells_dev`` builds its own domain on the device.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ._ktc_entry import column_entry
from ._numba_utils_fe_kernels import _pair_diff_njit
from ._orthogonal_diff_basis_fe_twin_gpu import BASIS_CODE, NONPOLY_KIND, diff_basis_cells_dev, nonpoly_cells_dev, pair_diff_dev
from .hermite_fe.shared import POLY_BASES as _POLY_BASES
from .hermite_fe.shared import eval_basis_cell

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [100_000, 1_000_000, 4_000_000]
_SWEEP_DEGREES = (1, 2, 3)
_POLY_NAMES = {v: k for k, v in BASIS_CODE.items()}
_NONPOLY_NAMES = {v: k for k, v in NONPOLY_KIND.items()}
_MAX_CENTRE_DEGREE = 9


def _host_ints(v) -> list:
    """The integers of a host or device array as a list."""
    return [int(d) for d in (v.get() if hasattr(v, "get") else np.asarray(v)).ravel()]


def _pair_diff_host(x_a, x_b) -> np.ndarray:
    """Host pair difference (compiled parallel pass)."""
    return _pair_diff_njit(np.ascontiguousarray(x_a, dtype=np.float64), np.ascontiguousarray(x_b, dtype=np.float64))  # type: ignore[no-any-return]  # Intentional float64: the diff feeds the basis fit


def _pair_diff_dev(x_a, x_b):
    """Device pair difference (None without a usable device)."""
    try:
        return pair_diff_dev(x_a, x_b)
    except ImportError:
        return None


def _poly_host(z, degrees, code) -> np.ndarray:
    """Host ``(K, n)`` polynomial cells of the domain ``z``, one row per degree."""
    basis = _POLY_NAMES[int(code)]
    return np.stack([eval_basis_cell(basis, z, d, None) for d in _host_ints(degrees)])


def _poly_dev(z, degrees, code):
    """Device ``(K, n)`` polynomial cells (None without a usable device)."""
    try:
        return diff_basis_cells_dev(z, _host_ints(degrees), _POLY_NAMES[int(code)])
    except ImportError:
        return None


def _nonpoly_host(m, degrees, code) -> np.ndarray:
    """Host ``(n, C)`` non-polynomial cells of the columns of ``m``: one fit per column, degree-major, as the device block."""
    basis = _NONPOLY_NAMES[int(code)]
    m = np.asarray(m, dtype=np.float64)  # Intentional float64: the fit and the cells run in double
    fits = [_POLY_BASES[basis]["fit"](np.ascontiguousarray(m[:, k])) for k in range(m.shape[1])]
    cols = [eval_basis_cell(basis, z, d, p) for d in _host_ints(degrees) for z, p in fits]
    return np.stack(cols, axis=1)


def _nonpoly_dev(m, degrees, code):
    """Device ``(n, C)`` non-polynomial cells (None without a usable device or without a cell)."""
    try:
        r = nonpoly_cells_dev(m, _NONPOLY_NAMES[int(code)], _host_ints(degrees))
    except ImportError:
        return None
    return None if r is None else r[0]


def _sweep_pair(dims: dict) -> tuple:
    """Two correlated columns with non-finite holes (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    a = rng.standard_normal(n)
    b = a + 0.3 * rng.standard_normal(n)
    a[rng.integers(0, n, max(1, n // 100))] = np.nan
    b[rng.integers(0, n, max(1, n // 100))] = np.inf
    return a, b


def _sweep_domain(dims: dict) -> tuple:
    """A standardised domain column, the degrees and the hermite code (fixed seed)."""
    rng = np.random.default_rng(1)
    return rng.standard_normal(int(dims["n_samples"])), np.asarray(_SWEEP_DEGREES, dtype=np.int64), BASIS_CODE["hermite"]


def _sweep_nonpoly(dims: dict) -> tuple:
    """One finite column as an ``(n, 1)`` matrix, the degrees and the fourier code (fixed seed)."""
    rng = np.random.default_rng(2)
    return rng.standard_normal((int(dims["n_samples"]), 1)), np.asarray(_SWEEP_DEGREES, dtype=np.int64), NONPOLY_KIND["fourier"]


_SPEC_DIFF, _auto_diff = column_entry(__name__, "diff_basis_pair_diff_backend", _pair_diff_host, _pair_diff_dev, _sweep_pair, _SWEEP_ROWS, rtol=1e-9, atol=1e-12, salt=1)
_SPEC_POLY, _auto_poly = column_entry(__name__, "diff_basis_cells_backend", _poly_host, _poly_dev, _sweep_domain, _SWEEP_ROWS, rtol=1e-9, atol=1e-12, salt=1)
_SPEC_NONPOLY, _auto_nonpoly = column_entry(__name__, "diff_basis_nonpoly_backend", _nonpoly_host, _nonpoly_dev, _sweep_nonpoly, _SWEEP_ROWS, rtol=1e-7, atol=1e-9, salt=1)


def pair_diff_auto(x_a: np.ndarray, x_b: np.ndarray) -> np.ndarray:
    """The mean-filled pair difference on the side the cache picks for the row count."""
    return np.asarray(_auto_diff(x_a, x_b))


def _has_nonpoly_cell(basis: str, d: int) -> bool:
    """Whether the non-polynomial ``basis`` has a cell of degree ``d`` (the centre bases stop at nine)."""
    if d < 1:
        return False
    return d <= _MAX_CENTRE_DEGREE if basis in ("rbf", "sigmoid") else True


def batched_cells_auto(diff: np.ndarray, z: np.ndarray, basis: str, degrees: tuple) -> Optional[list]:
    """One ``(n,)`` cell per degree of ``basis`` (``z`` is the fitted domain of ``diff``) on the side the cache picks, or None when a degree has no batched cell."""
    degs = np.asarray([int(d) for d in degrees], dtype=np.int64)
    if basis in BASIS_CODE:
        if (degs < 0).any():
            return None
        return list(np.asarray(_auto_poly(np.ascontiguousarray(z), degs, BASIS_CODE[basis])))
    if basis in NONPOLY_KIND and all(_has_nonpoly_cell(basis, int(d)) for d in degs):
        out = np.asarray(_auto_nonpoly(np.asarray(diff).reshape(-1, 1), degs, NONPOLY_KIND[basis]))
        return [np.ascontiguousarray(out[:, i]) for i in range(out.shape[1])]
    return None


__all__ = ["_SPEC_DIFF", "_SPEC_POLY", "_SPEC_NONPOLY", "_SWEEP_ROWS", "batched_cells_auto", "pair_diff_auto"]
