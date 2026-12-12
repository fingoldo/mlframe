"""Reference forms of host kernels that production no longer calls (the kernel-tuning entries run parallel versions); the tests compare against them."""

import dataclasses

import numpy as np
from numba import njit

from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype


@njit(cache=True, nogil=True)
def _composite_residuals_kernel(x: np.ndarray, inverse: np.ndarray, mean_u: np.ndarray, std_u: np.ndarray, denom_u: np.ndarray, z_out: np.ndarray, r_out: np.ndarray) -> None:
    """One pass over the rows: ``z = (x - mean[g]) / std[g]`` with a non-finite result set to 0 and ``ratio = x / denom[g]`` with a non-finite result set to 1, in double precision (what the vectorised chain computed)."""
    for i in range(x.shape[0]):
        g = inverse[i]
        xi = float(x[i])
        z = (xi - mean_u[g]) / std_u[g]
        z_out[i] = z if np.isfinite(z) else 0.0
        q = xi / denom_u[g]
        r_out[i] = q if np.isfinite(q) else 1.0


def _heldout_abs_corr(vals_va, y_va) -> float:
    """Absolute correlation between candidate values ``vals_va`` and the held-out (mean-centered) target ``y_va``, sanitizing non-finite inputs and returning 0.0 for a constant/degenerate candidate."""
    vals_va = np.nan_to_num(np.asarray(vals_va, dtype=_crit_np_dtype()), copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    if float(np.std(vals_va)) < 1e-12:
        return 0.0
    cc = float(np.corrcoef(vals_va, y_va)[0, 1])
    return abs(cc) if np.isfinite(cc) else 0.0


from mlframe.feature_selection.filters._unary_credit_stats import UnaryForm, _column_stats, _fit_unfilled, _raw_form_values


def fit_form(name: str, x: np.ndarray, scale_mult: float = 1.0, stats: "tuple | None" = None) -> "UnaryForm | None":
    """The form ``name`` fitted on the column ``x`` (``None`` when its domain does not hold: log / reciprocal need a positive column, sqrt a non-negative one); ``scale_mult`` multiplies the scale of the forms that have one (``tanh``, ``asinh``).

    ``stats`` is ``_column_stats(x)`` when the caller fits several forms of the same column: the sorts behind the median and the quartiles are then done once, not once per form.
    """
    stats = _column_stats(x) if stats is None else stats
    form = _fit_unfilled(name, x, scale_mult, stats)
    return None if form is None else _with_fill(form, stats[0])


def _with_fill(form: UnaryForm, finite_x: np.ndarray) -> UnaryForm:
    """``form`` with ``fill`` set to the median of its finite output on the discovery rows ``finite_x`` (0.0 when none is finite)."""
    out = _raw_form_values(form, finite_x)
    out = out[np.isfinite(out)]
    return dataclasses.replace(form, fill=float(np.median(out)) if out.size else 0.0)
