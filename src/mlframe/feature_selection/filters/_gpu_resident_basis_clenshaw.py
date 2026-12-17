"""The prewarp Clenshaw recurrences of the device basis builders (carved from ``_gpu_resident_basis``, which re-exports them)."""

from __future__ import annotations

# --- GPU port of the per-operand PRE-WARP apply (phase R1) ---------------------------------------------- Mirrors hermite_fe.apply_operand_prewarp so the
# operand-table mirror can BUILD a prewarp operand column on the device (from the resident raw input + the tiny stored spec) instead of COPYING the host-computed
# column (the 1.68 MB non-plain H2D floor). The preprocess (z-score / min-max / shift, all elementwise + a clip) and the Clenshaw polynomial recurrences below
# replicate NUMPY's chebval/legval/hermeval(He)/lagval to fp round-off (same Clenshaw algorithm + double precision op order). SELECTION-EQUIVALENCE NOTE (P2-2):
# the production HOST path (polyeval_dispatch -> njit) evaluates these three (cheb/leg/herme) by a FORWARD recurrence, which differs from numpy/GPU-Clenshaw by
# ~1e-12 at degree>=3 (laguerre is forward on both, so it is bit-consistent across device+host). So a candidate MI-RANKED on GPU-Clenshaw values and later
# REPLAYED via host-forward differs by ~1e-12 - far below any selection threshold (selection is decided on the consistent GPU values within the resident path;
# test_gpu_basis_column_parity pins the host<->GPU bound). Unifying both onto one recurrence is a FUTURE kernel change, unneeded at the default max_degree. Any
# unsupported basis / failure RAISES so the caller falls back to the host copy (never a correctness regression). fourier_adaptive (escalation only - not in the
# main operand table) is ported too for completeness.


def _cheb_clenshaw_gpu(cp, x, c):
    """Clenshaw-recurrence evaluation of a Chebyshev series with coefficients ``c`` at cupy array ``x``, matching the host ``_chebval_njit``."""
    if len(c) == 1:
        c0 = c[0]
        c1 = 0.0
    elif len(c) == 2:
        c0 = c[0]
        c1 = c[1]
    else:
        x2 = 2.0 * x
        c0 = c[-2]
        c1 = c[-1]
        for i in range(3, len(c) + 1):
            tmp = c0
            c0 = c[-i] - c1
            c1 = tmp + c1 * x2
    return c0 + c1 * x


def _leg_clenshaw_gpu(cp, x, c):
    """Clenshaw-recurrence evaluation of a Legendre series with coefficients ``c`` at cupy array ``x``, matching the host ``_legval_njit``."""
    if len(c) == 1:
        return c[0] + 0.0 * x
    if len(c) == 2:
        c0 = c[0]
        c1 = c[1]
    else:
        nd = len(c)
        c0 = c[-2]
        c1 = c[-1]
        for i in range(3, len(c) + 1):
            tmp = c0
            nd = nd - 1
            c0 = c[-i] - (c1 * (nd - 1)) / nd
            c1 = tmp + (c1 * x * (2 * nd - 1)) / nd
    return c0 + c1 * x


def _herme_clenshaw_gpu(cp, x, c):
    """Clenshaw-recurrence evaluation of a (probabilists') Hermite series with coefficients ``c`` at cupy array ``x``, matching the host ``_hermeval_njit``."""
    if len(c) == 1:
        return c[0] + 0.0 * x
    if len(c) == 2:
        c0 = c[0]
        c1 = c[1]
    else:
        nd = len(c)
        c0 = c[-2]
        c1 = c[-1]
        for i in range(3, len(c) + 1):
            tmp = c0
            nd = nd - 1
            c0 = c[-i] - c1 * (nd - 1)
            c1 = tmp + c1 * x
    return c0 + c1 * x


def _lag_clenshaw_gpu(cp, x, c):
    """Forward-recurrence evaluation of a Laguerre series with coefficients ``c`` at cupy array ``x``. Uses the forward form (not Clenshaw) since Laguerre's Clenshaw variant was found wrong here - see the comment below."""
    # FORWARD recurrence ``out = sum_k c[k] L_k`` matching the host _lagval_njit EXACTLY (L_0=1, L_1=1-x, L_k = ((2k-1-x)L_{k-1} - (k-1)L_{k-2})/k). The prior
    # Clenshaw-style recurrence here was WRONG for Laguerre (verified: L_2(0) gave -0.5 vs the correct 1) - it was never exercised because the canonical prewarp uses
    # the chebyshev basis, so no pin caught it; the matrix-native basis parity test (test_gpu_basis_column_parity) surfaced it.
    nc = len(c)
    if nc == 0:
        return cp.zeros_like(x)
    out = cp.full(x.shape, c[0], dtype=x.dtype)
    if nc == 1:
        return out
    p_prev = cp.ones_like(x)  # L_0
    p_curr = 1.0 - x  # L_1
    out = out + c[1] * p_curr
    for k in range(2, nc):
        p_next = ((2 * k - 1 - x) * p_curr - (k - 1) * p_prev) / k
        out = out + c[k] * p_next
        p_prev = p_curr
        p_curr = p_next
    return out


_PREWARP_CLENSHAW_GPU = {
    "chebyshev": _cheb_clenshaw_gpu,
    "legendre": _leg_clenshaw_gpu,
    "hermite": _herme_clenshaw_gpu,
    "laguerre": _lag_clenshaw_gpu,
}
