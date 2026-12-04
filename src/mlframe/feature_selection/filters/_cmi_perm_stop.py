"""CMI-permutation stopping criterion + UAED elbow detector.

C8 - Yu & Príncipe 2019 (*Entropy* 21(1):99). Stop when ``I(X_cand; Y | S)``
is NOT significantly larger than a permutation null. Fuses CMI estimation
+ permutation into one step, giving an automatic stop without a
``threshold * H(y)`` knob.

C9 - Llorente, Martino et al. 2023 (Signal Processing 2024, arXiv:2308.09102).
Universal Automatic Elbow Detection (UAED) generalises AIC/BIC for arbitrary
error curves; used to auto-pick subset size from a CMI-gain curve when
``n_features=None``.

Implementation notes:
- The original C8 paper uses matrix-based Rényi alpha-entropy; per the user
  decision (no Family-2 in MRMR hot path) we use the existing plug-in CMI
  estimator. The permutation null is unchanged.
- The original C9 UAED uses an analytic AIC-style penalty; we implement the
  spectral-correction variant which is parameter-free.
"""
from __future__ import annotations

import logging
import math

import numpy as np

from numba import njit

from mlframe.utils.log_throttle import log_throttle

from ._cmi_perm_stop_ktc import cmi_plugin_auto

logger = logging.getLogger(__name__)

# Dense (K_x, K_y, K_z) histogram cap - see cmi_permutation_stop's inline comment.
_MAX_K_Z = 10_000


@njit(nogil=True, cache=True)
def _cmi_plugin_njit(x: np.ndarray, y: np.ndarray, z_comp: np.ndarray, K_x: int, K_y: int, K_z: int) -> float:
    """Plug-in I(X; Y | Z) where Z is a composite integer code."""
    n = x.shape[0]
    if n <= 0:
        return 0.0
    # Intentional float64: plug-in CMI count accumulator (joint table), exact in f64.
    joint = np.zeros((K_x, K_y, K_z), dtype=np.float64)
    for i in range(n):
        joint[x[i], y[i], z_comp[i]] += 1.0
    n_f = float(n)
    # Intentional float64: plug-in CMI probability accumulator, same scale as the joint table.
    Pz = np.zeros(K_z, dtype=np.float64)
    # Intentional float64: plug-in CMI probability accumulator, same scale as the joint table.
    Pxz = np.zeros((K_x, K_z), dtype=np.float64)
    # Intentional float64: plug-in CMI probability accumulator, same scale as the joint table.
    Pyz = np.zeros((K_y, K_z), dtype=np.float64)
    for i in range(K_x):
        for j in range(K_y):
            for k in range(K_z):
                v = joint[i, j, k]
                Pz[k] += v
                Pxz[i, k] += v
                Pyz[j, k] += v
    cmi = 0.0
    for i in range(K_x):
        for j in range(K_y):
            for k in range(K_z):
                v = joint[i, j, k]
                if v <= 0.0 or Pxz[i, k] <= 0.0 or Pyz[j, k] <= 0.0 or Pz[k] <= 0.0:
                    continue
                p_xyz = v / n_f
                p_z = Pz[k] / n_f
                p_xz = Pxz[i, k] / n_f
                p_yz = Pyz[j, k] / n_f
                cmi += p_xyz * math.log((p_xyz * p_z) / (p_xz * p_yz))
    return max(0.0, cmi)


def cmi_permutation_stop(x_cand: np.ndarray, y: np.ndarray,
                          selected_cols: list[np.ndarray],
                          nbins_x: int, nbins_y: int,
                          nbins_selected: list[int],
                          n_permutations: int = 100,
                          alpha: float = 0.05,
                          seed: int = 0) -> tuple[bool, float, float]:
    """CMI-permutation test for the relevance of ``X_cand`` given selected set.

    Permutes ``X_cand`` (preserving its marginal) and recomputes the CMI
    against the unchanged ``Y`` and selected set ``Z``. The observed CMI is
    significant iff it exceeds the ``(1 - alpha)`` quantile of the
    permutation distribution.

    Args:
        x_cand: integer-coded candidate column.
        y: integer-coded target.
        selected_cols: integer-coded columns of the already-selected set Z; empty reduces the test to a plain MI test.
        nbins_x: number of bins of ``x_cand``.
        nbins_y: number of bins of ``y``.
        nbins_selected: number of bins of each column in ``selected_cols``.
        n_permutations: number of permutations of ``x_cand`` forming the null.
        alpha: significance level; the candidate passes when its CMI exceeds the ``(1 - alpha)`` null quantile.
        seed: seed of the permutation generator.

    Returns:
        is_significant: True if the candidate is significantly relevant.
        observed_cmi: I(X_cand; Y | Z) plug-in estimate.
        p_value: permutation p-value.
    """
    rng = np.random.default_rng(int(seed))
    x_int = x_cand.astype(np.int64)
    y_int = y.astype(np.int64)
    K_x = int(nbins_x)
    K_y = int(nbins_y)
    n = x_int.size
    # Composite Z; degenerate when no selected features (then test is just MI test).
    if selected_cols:
        K_z = 1
        z_comp = np.zeros(n, dtype=np.int64)
        for j, col_j in enumerate(selected_cols):
            K_j = int(nbins_selected[j])
            z_comp = z_comp * K_j + col_j.astype(np.int64)
            K_z = K_z * K_j
            if K_z > _MAX_K_Z:
                # This cap used to be 1_000_000 -
                # _cmi_plugin_njit allocates a DENSE (K_x, K_y, K_z) float64 histogram, so even a modest
                # K_x=K_y=10 at the old cap was 10*10*1_000_000*8 bytes = ~800 MB, rebuilt from scratch for
                # the observed call AND every one of n_permutations (default 100) null draws - a
                # near-certain OOM/multi-minute hang once ~6+ ten-bin features are selected (K_z reaches
                # ~1e6 fast: 10**6). Lowered by 100x to _MAX_K_Z=10_000 - still generous for a
                # conditional-independence test (worst case K_x=K_y=10: 10*10*10_000*8 bytes = 8 MB) while
                # removing the realistic OOM/hang risk. Conditioning cardinality overflowed the modulus:
                # distinct conditioning states now collide under ``z_comp % _MAX_K_Z``, so the CMI is
                # measured against a COARSENED Z. This can make a genuinely relevant feature look
                # insignificant (its conditional dependence is masked by collided states) and trigger a
                # premature stop - warn so the caller can raise nbins / reduce |selected| rather than
                # silently trust a coarse test.
                log_throttle(
                    logger,
                    "cmi_perm_stop_cardinality_truncated",
                    logging.WARNING,
                    "CMI permutation-stop: conditioning cardinality K_z exceeded %d after %d/%d "
                    "selected features; truncating z_comp via modulo -- distinct conditioning states "
                    "may collide and mask relevance (risk of premature stop).",
                    _MAX_K_Z, j + 1, len(selected_cols),
                )
                z_comp = z_comp % _MAX_K_Z
                K_z = _MAX_K_Z
                break
    else:
        K_z = 1
        z_comp = np.zeros(n, dtype=np.int64)
    observed = cmi_plugin_auto(x_int, y_int, z_comp, K_x, K_y, K_z)
    if n_permutations <= 0:
        return True, float(observed), 1.0
    # Conditional permutation null: to test H_0: X ⊥ Y | Z we must permute X *within each Z-stratum*, preserving
    # the X|Z distribution (Berrett et al. 2020). An UNCONDITIONAL ``rng.permutation(n)`` tests the wrong (marginal)
    # null H_0: X ⊥ Y, which over-selects candidates that are merely redundant with the already-selected Z (exactly
    # the regime this stop is meant to catch). Group indices by stratum once, then shuffle X within each stratum.
    strata: dict[int, np.ndarray] = {}
    for zv in np.unique(z_comp):
        strata[int(zv)] = np.flatnonzero(z_comp == zv)
    # Intentional float64: permutation-null accumulator compared against the f64 observed CMI.
    null_dist = np.empty(int(n_permutations), dtype=np.float64)
    for p in range(int(n_permutations)):
        x_perm = x_int.copy()
        for idx_arr in strata.values():
            if idx_arr.size <= 1:
                continue
            x_perm[idx_arr] = x_int[rng.permutation(idx_arr)]
        null_dist[p] = cmi_plugin_auto(x_perm, y_int, z_comp, K_x, K_y, K_z)
    # (1 + #{null >= observed}) / (B + 1) continuity correction (Phipson & Smyth 2010): the observed statistic is
    # itself one draw under the null, so a Monte-Carlo permutation p-value can never be exactly 0. Naive
    # ``mean(null >= observed)`` can return 0 and overstate significance.
    n_exceed = int(np.count_nonzero(null_dist >= observed))
    # Through the canonical helper so `MLFRAME_MRMR_ADDONE_PVALUE` reaches this site too.
    from .permutation import _perm_pvalue

    p_value = _perm_pvalue(n_exceed, int(n_permutations))
    return p_value < alpha, float(observed), p_value


def uaed_elbow(curve: np.ndarray, sensitivity: float = 1.0) -> int:
    """Universal Automatic Elbow Detection on a monotone or unimodal curve.

    Implementation: spectral-correction variant. Computes the per-point
    discrete second derivative; the elbow is at the argmax of the negative
    second derivative weighted by inverse position. This corresponds to the
    point of MAXIMUM CURVATURE (knee) on a typical "marginal gain" curve.

    Args:
        curve: 1-D array of values (CMI gain per added feature, or CV score).
        sensitivity: ``< 1.0`` favours earlier elbows (steeper position decay ``(i+1)**(-1/sensitivity)``); ``> 1.0`` later. Default
            1.0 picks the canonical knee.

    Returns:
        integer index of the elbow.

    Reference: Llorente, F., Martino, L., Read, J., Delgado, D. (2023),
    "A novel approach to feature selection: Spectral Information Criterion
    via UAED elbow detection", arXiv:2308.09102 / Signal Processing 2024.
    """
    # Intentional float64: second differences of the curve cancel catastrophically at f32; kept f64.
    curve = np.asarray(curve, dtype=np.float64).ravel()
    n = curve.size
    if n < 3:
        return n - 1 if n > 0 else 0
    # Second derivative.
    # Intentional float64: second-difference buffer, paired with the f64 curve above.
    second_deriv = np.zeros(n, dtype=np.float64)
    for i in range(1, n - 1):
        second_deriv[i] = curve[i + 1] - 2.0 * curve[i] + curve[i - 1]
    # Knee is where the curve flattens => second derivative most negative.
    # Intentional float64: weights multiply the f64 second differences; f32 weights flip near-tied elbows
    weights = (np.arange(n, dtype=np.float64) + 1.0) ** (-1.0 / max(sensitivity, 1e-6))
    score = -second_deriv * weights
    elbow = int(np.argmax(score[1:-1])) + 1  # exclude endpoints from search
    return elbow


__all__ = ["cmi_permutation_stop", "uaed_elbow"]
