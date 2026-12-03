"""DEVICE-BORN orthogonal CROSS-BASIS FE candidate builder + resident MI uplift scorer.

The orthogonal cross-basis FE families (pair / triplet / quadruplet / adaptive-arity) each build their
engineered candidate matrix ENTIRELY ON THE HOST - ``h_a * h_b [* h_c [* h_d]]`` products of per-leg
orthogonal-polynomial basis columns ``h = T_deg(z)`` - and then score the matrix by ``MI(col; y)`` via
``mi_classif_batch_chunked``. Under ``MLFRAME_FE_GPU_STRICT`` that MI routes through the resident plug-in,
so the WHOLE host product matrix is ``cp.asarray``-uploaded at ``_orth_mi_backends.py's `_mi_classif_batch` host-input `cp.asarray` upload site (dropped the exact line number, which had already gone stale)`` (H2D
instrumentation of a 300k STRICT F2 fit: the cross-basis families are the dominant remaining Group-1
single-site H2D - pair-cross ~112 MB, triplet ~32 MB, quadruplet ~20 MB, attributed to the
``score_*_cross_basis_by_mi_uplift`` callers + the adaptive internal MI batch).

This module rebuilds the product matrix ON the device from the SMALL raw operand columns (uploaded once per
fit via the resident-operand cache) and scores it with the SAME percentile-edge resident plug-in MI
``_plugin_mi_classif_batch_cuda_resident`` the host STRICT path already uses (NO estimator switch), so the
host (n, K) product matrix is never materialised/uploaded. It mirrors the committed device-born pattern of
``_extra_fe_families_dispersion_resident`` / ``_resident_candidate_mi.gate_grid_mi_resident`` /
``_binned_numeric_agg_resident``.

DEVICE BASIS LEGS (reuse the shipped kernels)
---------------------------------------------
Each leg ``h = basis(x)_deg`` is evaluated on the device by the EXISTING batched basis evaluator
``_gpu_resident_basis._gpu_evaluate_basis_matrix`` (the fused Clenshaw RawKernel + the per-basis preprocess),
fed the resident raw operand column. The products are plain cupy elementwise (``h_a * h_b``), the leg-1 / lower
-arity baselines and the raw operands route through the SAME resident plug-in MI - so the uplift RATIO
``engineered_mi / baseline_mi`` is internally consistent (both numerator and baseline on the SAME estimator;
no EDGE/RANK switch, no host/device estimator mismatch that could flip selection).

PARITY (selection-equivalence hard gate)
----------------------------------------
The host evaluates cheb/leg/herme by a FORWARD recurrence (``polyeval_dispatch`` -> njit) while the device
uses BACKWARD Clenshaw; the two agree to ~1e-12 at the default low degrees (laguerre is forward on both ->
bit-consistent). That ~1e-12 leg drift propagates through the products to ~1e-12 (relative) in the candidate
columns - far below any selection threshold. The per-family parity test asserts BOTH legs of the contract:
the device product matrix == the host product matrix within ~1e-12 AND the resident-scored selection (top
winner / ranking) == the host selection. Per the residency mandate a wall-loss on this card is ACCEPTED.

GATE: engages ONLY under ``fe_gpu_device_born_crossbasis_enabled`` (DEFAULT ON under
``fe_gpu_strict_resident_enabled``, opt-out ``MLFRAME_FE_GPU_DEVICE_BORN_CROSSBASIS=0``). On ANY cupy error /
no cupy / non-strict it returns ``None`` and the caller takes the EXACT host scorer (byte-identical default
path untouched). NEVER ``free_all_blocks`` (mempool teardown owns that).
"""
from __future__ import annotations

import threading

from .._basis_name_codes import BASIS_NAME_CODES

import logging
from typing import Any, Optional, Sequence

import numpy as np

from .._ktc_fallback import selection_view
import pandas as pd

from mlframe.utils.log_throttle import log_throttle

logger = logging.getLogger(__name__)

__all__ = [
    "build_leg_product_matrix_gpu",
    "raw_and_product_mi_resident",
    "_parse_code_deg",
]


def _parse_code_deg(token: str):
    """Parse a ``"{code}{degree}"`` leg token (e.g. ``"He2"``) -> ``degree`` (int) or ``None``. The basis code is
    IGNORED for the device leg spec - the device builder re-routes each leg via ``basis_route_by_moments`` EXACTLY
    as the host generator did (the name carries only leg-1's code, the same convention the recipe builders unwind)."""
    for code in BASIS_NAME_CODES:
        if token.startswith(code):
            rest = token[len(code) :]
            if rest.isdigit():
                return int(rest)
    return None


def _route_basis_host(x: np.ndarray, basis: str) -> str:
    """Resolve the leg basis EXACTLY as the host generators do: ``basis_route_by_moments`` when ``auto``,
    else the explicit basis. Cheap host-side moment probe on the (already NaN-filled) operand column."""
    from ..hermite_fe import basis_route_by_moments

    return basis_route_by_moments(x) if basis == "auto" else basis


def _operand_filled(X: pd.DataFrame, col: str) -> np.ndarray:
    """The host generators copy the column, then mean-fill non-finite rows BEFORE the basis preprocess. Reproduce
    that EXACT host pre-fill so the device leg sees the same operand values (otherwise NaN handling could diverge
    a row). ``np.array(copy=True)`` to never alias / mutate the caller's frame (the host path's no-mutation note)."""
    from .._fe_usability_signal import _crit_np_dtype
    x = np.array(X[col].to_numpy(), dtype=_crit_np_dtype())  # f32 under MLFRAME_CRIT_DTYPE_RELAXED (default);
    # matches the host's _orth_pair_cross_fe.py operand dtype - see build_leg_product_matrix_gpu's docstring
    # for why the leg cache below must upload at this SAME dtype rather than upcasting to float64.
    finite_mask = np.isfinite(x)
    if not finite_mask.all():
        fill = float(np.nanmean(x[finite_mask])) if finite_mask.any() else 0.0
        np.copyto(x, np.where(finite_mask, x, fill))
    return x


def build_leg_product_matrix_gpu(cp: Any, X: pd.DataFrame, col_specs: Sequence[dict], *, basis: str = "auto", column_major: bool = False) -> Any:
    """Build the cross-basis product matrix ON the device, one column per ``col_specs`` entry, in the GIVEN
    order. Reproduces the host generators' per-cell body (``prod_i basis(x_i)_deg_i``) on device from resident
    operand columns.

    ``col_specs`` is a list of per-output dicts ``{"legs": [(col, degree), ...]}`` - the legs of each emitted
    product column, in name order. The per-leg basis is routed EXACTLY as the host (``basis_route_by_moments``
    under ``auto``) on the SAME mean-filled operand. A leg may instead be a 3-tuple ``(col, degree, basis)`` to
    pin an EXPLICIT basis name (e.g. ``"laguerre"``) - used when the engineered column NAME already carries the
    exact basis code the host generator chose (the univariate uplift scorer), so the device must reproduce THAT
    basis rather than re-deriving it from moments (which can route differently). Returns an (n, K) cupy double
    matrix whose columns are the device reconstructions; ``column_major=True`` returns the (K, n) block (the columns are its rows: what the edge select and the MI kernel read, written by the fused
    launch with consecutive threads on consecutive rows of one output column, so no transpose follows).

    The per-leg operand and its polynomial recurrence run at ``_crit_np_dtype()`` - f32 under the default
    ``MLFRAME_CRIT_DTYPE_RELAXED=1``, matching the host generators (_orth_pair_cross_fe.py /
    _orthogonal_{triplet,quadruplet}_fe.py use the SAME dtype for their operand) - only the returned matrix's
    CONTAINER is double; no extra precision is recovered by that final cast. Under relaxed mode this makes the
    device/host match within ~5e-6 (measured worst case across families/bases/degrees: 2.52e-6, quadruplet
    degree 2 - see test_device_born_cross_basis_parity.py), not the ~1e-12 that pure double arithmetic on
    both sides would give (device backward-Clenshaw vs host forward recurrence delta) - set
    MLFRAME_CRIT_DTYPE_RELAXED=0 to recover that tighter bound at the cost of the memory/bandwidth win relaxed
    mode gives the wide candidate-generation loop on the host side.

    Each distinct ``(col, basis, degree)`` basis leg is evaluated ONCE on the device (cache) and reused across
    every product that references it (the host generators cache identically). The raw operand columns ride the
    resident-operand cache so each distinct column uploads ONCE per fit. The candidate matrix itself is
    device-born + transient (NOT cached)."""
    from .._fe_resident_operands import resident_operand
    from .._gpu_resident_basis import _gpu_evaluate_basis_matrix

    # robust_axis decision mirrors the host _evaluate_basis_column path (its preprocess fit runs the robust
    # heavy-tail detection iff the robust-axis env is on). Read it once for the whole matrix.
    try:
        from mlframe.feature_selection.filters.hermite_fe.shared import robust_axis_enabled as _robust_axis_enabled
        robust_axis = bool(_robust_axis_enabled())
    except Exception as e:
        logger.warning("_robust_axis_enabled() check failed, defaulting to False: %s", e)
        robust_axis = False

    n = len(X)
    leg_cache: dict = {}  # (col, basis, degree) -> (n,) cupy double leg values
    basis_of_col: dict = {}  # col -> routed basis (host moment route, computed once)

    def _leg(col: str, degree: int, explicit_basis: str | None = None):
        """Cached GPU-resident basis-eval column for ``col`` at ``degree``, routing to the explicit or auto-detected basis and reusing prior evals via ``leg_cache``."""
        # Ensure the mean-filled operand is materialised + cached for this col (needed by both routes).
        if ("_x", col) not in basis_of_col:
            basis_of_col[("_x", col)] = _operand_filled(X, col)
        b: Any
        if explicit_basis is not None:
            # The engineered name already pins the host's chosen basis -> reproduce THAT basis exactly (do NOT
            # re-derive from moments, which can route a column to a different basis than the host generator did).
            b = explicit_basis
        else:
            b = basis_of_col.get(col)
            if b is None:
                b = _route_basis_host(basis_of_col[("_x", col)], basis)
                basis_of_col[col] = b
        key = (col, b, int(degree))
        h = _known_leg(cp, leg_cache, basis_of_col, key, robust_axis)
        if h is None:
            xf = basis_of_col[("_x", col)]
            # dtype=None (not cp.float64): upload at xf's own dtype so the on-device polynomial
            # recurrence runs at the SAME precision as the host's, matching under relaxed mode
            # instead of silently upcasting past what the host ever computes with.
            xg = resident_operand(np.ascontiguousarray(xf), ("xbasis_op", col), dtype=None)
            # _gpu_evaluate_basis_matrix is BATCHED over (n, K) columns x degrees; here one column, one degree.
            cand, _meta = _gpu_evaluate_basis_matrix(
                cp, xg[:, None], [b], [int(degree)], robust_axis=robust_axis,
            )
            if cand is None or cand.shape[1] != 1:
                # basis not GPU-ported for this leg -> signal a host fallback for the WHOLE matrix.
                raise ValueError(f"cross-basis device leg unsupported: col={col!r} basis={b!r} deg={degree}")
            h = cand[:, 0]
            leg_cache[key] = h
            _store_shared_leg(cp, basis_of_col, col, b, int(degree), robust_axis, h)
        return h

    _prefetch_legs(cp, X, col_specs, basis, basis_of_col, leg_cache, robust_axis)
    fused = _fused_leg_products(cp, col_specs, leg_cache, basis_of_col, _leg, n, column_major)
    if fused is not None:
        return fused
    out_cols = []
    for spec in col_specs:
        legs = spec["legs"]
        prod = None
        for leg in legs:
            if len(leg) == 3:
                col, degree, explicit_basis = leg
            else:
                col, degree = leg
                explicit_basis = None
            h = _leg(col, int(degree), explicit_basis)
            prod = h if prod is None else (prod * h)
        if prod is None:
            prod = cp.ones(n, dtype=cp.float64)  # Intentional float64: GPU cross-basis accumulator; kernel contract is float64
        out_cols.append(prod)

    if not out_cols:
        return cp.empty((0, n) if column_major else (n, 0), dtype=cp.float64)  # Intentional float64: accumulator or output buffer; statistic at float64
    if column_major:
        return cp.ascontiguousarray(cp.stack(out_cols, axis=0).astype(cp.float64, copy=False))  # Intentional float64: GPU cross-basis output; kernel contract is float64
    return cp.ascontiguousarray(cp.stack(out_cols, axis=1).astype(cp.float64, copy=False))  # Intentional float64: GPU cross-basis output; kernel contract is float64


def _known_leg(cp: Any, leg_cache: dict, basis_of_col: dict, key: tuple, robust_axis: bool) -> Any:
    """The leg of ``key = (col, basis, degree)`` from this call's cache or, failing that, from the fit-wide cache (remembered in the call's cache), else ``None``."""
    h = leg_cache.get(key)
    if h is None:
        h = _shared_leg(cp, basis_of_col, key[0], key[1], key[2], robust_axis)
        if h is not None:
            leg_cache[key] = h
    return h


def _shared_leg_key(basis_of_col: dict, col: str, b: str, degree: int, robust_axis: bool) -> tuple:
    """Key of a leg in the fit-wide cache: the filled operand's content signature, the routed basis, the degree and the robust-axis switch decide the values."""
    from .._fe_resident_operands import operand_signature

    sig = basis_of_col.get(("_sig", col))
    if sig is None:
        sig = basis_of_col[("_sig", col)] = operand_signature(np.ascontiguousarray(basis_of_col[("_x", col)]))
    return (sig, b, int(degree), bool(robust_axis))


def _shared_leg(cp: Any, basis_of_col: dict, col: str, b: str, degree: int, robust_axis: bool) -> Any:
    """The leg an earlier cross-basis call of this fit already evaluated for the same operand values, or ``None``."""
    from .._fe_resident_operands import shared_leg_get

    return shared_leg_get((int(cp.cuda.Device().id), *_shared_leg_key(basis_of_col, col, b, degree, robust_axis)))


def _store_shared_leg(cp: Any, basis_of_col: dict, col: str, b: str, degree: int, robust_axis: bool, leg: Any) -> None:
    """Keep a contiguous copy of a freshly evaluated leg for the later cross-basis calls (a view would pin the whole batch matrix it came from)."""
    from .._fe_resident_operands import shared_leg_put

    shared_leg_put((int(cp.cuda.Device().id), *_shared_leg_key(basis_of_col, col, b, degree, robust_axis)), cp.ascontiguousarray(leg))


def _prefetch_legs(cp: Any, X: Any, col_specs: Sequence[dict], basis: str, basis_of_col: dict, leg_cache: dict, robust_axis: bool) -> None:
    """Evaluate every distinct ``(col, basis, degree)`` leg of ``col_specs`` before the products are formed, one batched ``_gpu_evaluate_basis_matrix`` call per degree.

    The per-leg path below made one call (about ten cupy operations) per leg, 4534 operations in a 30000 x 60 fit; the columns of a batch are independent (own preprocess, own recurrence),
    so a leg's values do not depend on what else is in the call. A leg the batch cannot build is left for the per-leg path, which raises the same error as before."""
    from .._fe_resident_operands import resident_operand
    from .._gpu_resident_basis import _gpu_evaluate_basis_matrix

    wanted: dict = {}  # degree -> {col: basis}
    for spec in col_specs:
        for leg in spec["legs"]:
            col, degree = leg[0], int(leg[1])
            explicit = leg[2] if len(leg) == 3 else None
            if ("_x", col) not in basis_of_col:
                basis_of_col[("_x", col)] = _operand_filled(X, col)
            if explicit is not None:
                b = explicit
            else:
                b = basis_of_col.get(col)
                if b is None:
                    b = basis_of_col[col] = _route_basis_host(basis_of_col[("_x", col)], basis)
            if (col, b, degree) not in leg_cache:
                shared = _shared_leg(cp, basis_of_col, col, b, degree, robust_axis)
                if shared is not None:
                    leg_cache[(col, b, degree)] = shared
                else:
                    wanted.setdefault(degree, {})[(col, b)] = None
    for degree, pairs in wanted.items():
        keys = list(pairs)
        if len(keys) < 2:
            continue
        mat = cp.stack([resident_operand(np.ascontiguousarray(basis_of_col[("_x", col)]), ("xbasis_op", col), dtype=None) for col, _b in keys], axis=1)
        cand, meta = _gpu_evaluate_basis_matrix(cp, mat, [b for _c, b in keys], [degree], robust_axis=robust_axis)
        if cand is None:
            continue
        for j, (ci, _basis, d) in enumerate(meta):
            if int(d) == degree:
                leg_cache[(keys[ci][0], keys[ci][1], degree)] = cand[:, j]
                _store_shared_leg(cp, basis_of_col, keys[ci][0], keys[ci][1], degree, robust_axis, cand[:, j])


_LEG_PRODUCT_KERNELS: dict = {}
_LEG_PRODUCT_KERNELS_LOCK = threading.RLock()  # serialises the get-or-build of the cache above (one build per key even with concurrent fits)


def _fused_leg_products(cp: Any, col_specs: Sequence[dict], leg_cache: dict, basis_of_col: dict, leg_fn: Any, n: int, column_major: bool = False) -> Any:
    """The ``(n, K)`` (``(K, n)`` when ``column_major``) double product matrix in ONE launch, or ``None`` when the legs do not share a float dtype (the caller multiplies them one at a time).

    Every product of the per-leg loop was a ``prod * h`` cupy operation (about four thousand in a 30000 x 60 fit). Here the distinct legs are stacked once into a ``(legs, n)`` block and each
    output cell multiplies its legs in the spec's order at the legs' own dtype (``acc = acc * v``, as the loop does), then widens to double: the same values bit for bit."""
    with _LEG_PRODUCT_KERNELS_LOCK:
        index_of: dict = {}
        leg_cols: list = []
        rows: list = []
        for spec in col_specs:
            row = []
            for leg in spec["legs"]:
                col, degree = leg[0], int(leg[1])
                explicit = leg[2] if len(leg) == 3 else None
                h = leg_fn(col, degree, explicit)
                key = id(h)
                if key not in index_of:
                    index_of[key] = len(leg_cols)
                    leg_cols.append(h)
                row.append(index_of[key])
            rows.append(row)
        if not rows or not leg_cols:
            return None
        dtypes = {str(h.dtype) for h in leg_cols}
        if len(dtypes) != 1 or next(iter(dtypes)) not in ("float32", "float64"):  # Intentional float64: dtype check: float64 is a supported column type here, nothing is computed in it
            return None
        dt = next(iter(dtypes))
        width = max(len(r) for r in rows)
        idx = np.full((len(rows), width), -1, dtype=np.int32)
        for s_, r_ in enumerate(rows):
            idx[s_, : len(r_)] = r_
        ctype = {"float32": "float", "float64": "double"}[dt]  # Intentional float64: dtype-name table of the kernel source rendering: float64 data maps to the C type double
        kernel = _LEG_PRODUCT_KERNELS.get(dt)
        if kernel is None:
            kernel = _LEG_PRODUCT_KERNELS[dt] = cp.ElementwiseKernel(
                "raw %s L, raw int32 idx, int32 width, int32 nrows, int32 ncols" % dt,
                "float64 out",  # Intentional float64: CUDA signature text: the parameter is a double in the kernel source
                "int s = i / nrows; int r = i - s * nrows; %s acc = (%s)1; bool first = true;"
                " for (int p = 0; p < width; ++p) { int k = idx[s * width + p]; if (k < 0) break; %s v = L[(size_t)k * nrows + r]; acc = first ? v : acc * v; first = false; }"
                " out = (double)acc;" % (ctype, ctype, ctype),
                "mlframe_leg_products_cm_" + dt,
            )
        block = cp.ascontiguousarray(cp.stack(leg_cols))
        # the kernel walks the (K, n) output with the rows fastest: a warp reads consecutive rows of one leg (coalesced) and writes consecutive words of one output column
        out = cp.empty((len(rows), n), dtype=cp.float64)  # Intentional float64: GPU cross-basis output; kernel contract is float64
        kernel(block, cp.asarray(idx), np.int32(width), np.int32(n), np.int32(len(rows)), out)
        return out if column_major else cp.ascontiguousarray(out.T)


def _resident_mi(cp, mat_gpu, y, nbins: int, column_major: bool = False) -> np.ndarray:
    """Score per-column MI of an ALREADY-RESIDENT (n, K) cupy matrix through the SAME percentile-edge resident
    plug-in MI the host STRICT ``_mi_classif_batch`` routes to (no estimator switch). Returns a host (K,) f64
    array. The y label vector rides the resident-operand cache (uploaded once per fit) keyed identically to the
    host STRICT path's ``y_mi_classif`` role, so the baseline + engineered scoring share the SAME y device buffer."""
    from .._hermite_fe_mi import _plugin_mi_classif_batch_cuda_resident
    from .._fe_resident_operands import resident_operand

    if mat_gpu.shape[0 if column_major else 1] == 0:
        return np.empty((0,), dtype=np.float64)  # Intentional float64: accumulator or output buffer; statistic at float64
    _yi = np.ascontiguousarray(np.asarray(y)).astype(np.int64).ravel()
    y_gpu = resident_operand(_yi, "y_mi_classif", dtype=np.int64)
    _ymin = int(_yi.min()) if _yi.size else 0
    _ncls = (int(_yi.max()) - _ymin + 1) if _yi.size else 1
    return np.asarray(
        _plugin_mi_classif_batch_cuda_resident(mat_gpu, y_gpu, int(nbins), y_min=_ymin, n_classes=_ncls, x_is_cm=column_major),
        dtype=np.float64,  # Intentional float64: host cross-basis output contract
    )


def _raw_baseline_mi(cp: Any, raw_np: np.ndarray, raw_cols: list, y: Any, nbins: int, dt: Any) -> dict:
    """``{raw column: plug-in MI}``; the families that score a cross-basis uplift share their raw columns, and a column's MI depends on its values, the labels and ``nbins`` only, so
    the columns an earlier call of this fit already scored are not scored again (the rest go to the resident plug-in as one block)."""
    from .._fe_resident_operands import assemble_resident_matrix, column_mi_lookup, column_mi_store, operand_signature

    dev = int(cp.cuda.Device().id)
    y_sig = operand_signature(np.ascontiguousarray(np.asarray(y)).ravel())
    keys = [(dev, operand_signature(np.ascontiguousarray(raw_np[:, j])), y_sig, int(nbins)) for j in range(len(raw_cols))]
    found = column_mi_lookup(keys)
    missing = [j for j, v in enumerate(found) if v is None]
    if missing:
        sub_cols = [raw_cols[j] for j in missing]
        raw_gpu = assemble_resident_matrix(np.ascontiguousarray(raw_np[:, missing]), sub_cols, ("xbasis_raw_baseline", tuple(sub_cols)), dtype=dt)
        fresh = _resident_mi(cp, raw_gpu, y, nbins).tolist()
        column_mi_store([keys[j] for j in missing], fresh)
        for j, v in zip(missing, fresh):
            found[j] = float(v)
    return dict(zip(raw_cols, found))


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Host or device for the cross-basis MI scoring: the kernel-tuning entry ``crossbasis_gate_backend``
DEVICE_FALLBACK_ROWS = 20_000  # rows from which the device-born build is taken before a sweep has run
_SWEEP_ROWS = [5_000, 30_000, 100_000]
_SALT = 1
_SWEEP_COLS = 5


def _sweep_inputs(dims: dict) -> tuple:
    """``dims["n_samples"]`` rows of ``_SWEEP_COLS`` numeric columns, the host-built pair cross-basis matrix of every unordered pair (degrees 1 and 2) with the specs that rebuild it, a binary target."""
    from ._orth_pair_cross_fe import _pair_device_col_specs, generate_pair_cross_basis_features

    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    X = pd.DataFrame(rng.standard_normal((n, _SWEEP_COLS)).astype(np.float32), columns=[f"x{i}" for i in range(_SWEEP_COLS)], copy=False)
    y = ((X["x0"] * X["x1"] + 0.5 * rng.standard_normal(n)) > 0).astype(np.int64).to_numpy()
    pairs = [(a, b) for i, a in enumerate(X.columns) for b in X.columns[i + 1 :]]
    eng = generate_pair_cross_basis_features(X, pairs, max_degree=2, basis="auto", min_degree=1)
    specs = _pair_device_col_specs(list(eng.columns), list(X.columns), nbins=10)
    return (X, eng, specs, y, 10)


def _sweep_host(X: pd.DataFrame, eng: pd.DataFrame, specs: list, y: np.ndarray, nbins: int) -> np.ndarray:
    """The host scorer: MI of the host-built product matrix."""
    from ._orth_mi_backends import mi_classif_batch_chunked

    return selection_view(mi_classif_batch_chunked(eng, y, nbins=nbins))


def _sweep_device(X: pd.DataFrame, eng: pd.DataFrame, specs: list, y: np.ndarray, nbins: int) -> np.ndarray:
    """The device-born scoring from the specs; a failed launch raises, so the sweep never records a host fallback as a device time."""
    import cupy as cp

    if specs is None:
        raise RuntimeError("the sweep specs did not parse")
    return selection_view(_product_mi_blocked(cp, X, specs, y, nbins, "auto"))


from .._ktc_fallback import host_device_sweep as _host_device_sweep

_run_sweep = _host_device_sweep(__name__, _sweep_host, _sweep_device, rtol=1e-6, atol=1e-6)


try:
    from pyutilz.performance.kernel_tuning.registry import kernel_tuner

    from .._ktc_fallback import rows_fallback

    _SPEC: Any = kernel_tuner(
        kernel_name="crossbasis_gate_backend",
        variant_fns=(),  # the two backends are timed by the sweep callable
        tuner=_run_sweep,
        axes={"n_samples": list(_SWEEP_ROWS)},
        fallback=rows_fallback(__name__),
        gpu_capable=True,
        salt=_SALT,
        cli_label="crossbasis_gate_backend",
    )
except Exception as e:  # best-effort: without a tuner entry the floor decides
    logger.warning("kernel_tuner spec build for crossbasis_gate_backend failed: %s", e)
    _SPEC = None


def _product_mi_blocked_many(cp: Any, raw_X: pd.DataFrame, specs: Sequence[dict], ys: Sequence[Any], nbins: int, basis: str) -> np.ndarray:
    """``(len(ys), K)`` plug-in MI of every product column of ``specs`` (built by :func:`build_leg_product_matrix_gpu`) against each target of ``ys``, a column block at a time.

    The product matrix is ``n x K`` double; a block of specs is built ONCE, scored against every target by the resident plug-in MI and released, so the working set is a block (a quarter of the room
    under this thread pool limit over three copies of its columns) however many candidates there are. A column MI depends on that column and the target alone, so the blocks give the single-matrix
    values and a target scored here equals the same target scored alone."""
    from .._device_sort_safe import device_room

    n = len(raw_X)
    block_cols = int(max(1, min(len(specs), (device_room(cp) // 4) // max(1, 3 * n * 8))))
    parts: list = [[] for _ in ys]
    for c0 in range(0, len(specs), block_cols):
        mat_gpu = build_leg_product_matrix_gpu(cp, raw_X, list(specs[c0 : c0 + block_cols]), basis=basis, column_major=True)
        for slot, y in zip(parts, ys):
            slot.append(_resident_mi(cp, mat_gpu, y, nbins, column_major=True))
        del mat_gpu
    return np.stack([np.concatenate(p) if p else np.empty((0,), dtype=np.float64) for p in parts])  # Intentional float64: host cross-basis output contract


def _product_mi_blocked(cp: Any, raw_X: pd.DataFrame, specs: Sequence[dict], y: Any, nbins: int, basis: str) -> np.ndarray:
    """Plug-in MI of every product column of ``specs`` against the one target ``y`` (see :func:`_product_mi_blocked_many`)."""
    row: np.ndarray = np.asarray(_product_mi_blocked_many(cp, raw_X, specs, [y], nbins, basis)[0])
    return row


def product_mi_many_targets_resident(
    raw_X: pd.DataFrame, engineered_X: pd.DataFrame, ys: Sequence[Any], col_specs: Sequence[dict], *, nbins: int, basis: str = "auto"
) -> Optional[np.ndarray]:
    """``(len(ys), K)`` engineered product-matrix MI of the columns of ``engineered_X`` against each target of ``ys`` with the product matrix built once, or ``None`` when the device-born path does not apply.

    The permutation-null floors score the same candidates against a handful of shuffled targets and need no raw baseline; every row equals the engineered MI of :func:`raw_and_product_mi_resident` for that
    target. ``col_specs`` aligns 1:1 with the columns of ``engineered_X``."""
    try:
        import cupy as cp
    except ImportError as e:
        logger.debug("cupy import failed: %s", e)
        return None
    if engineered_X is None or engineered_X.shape[1] == 0 or len(ys) == 0 or len(col_specs) != engineered_X.shape[1]:
        return None
    try:
        if not crossbasis_device_chosen(len(raw_X), operands=(raw_X,)):
            return None
        return _product_mi_blocked_many(cp, raw_X, list(col_specs), list(ys), nbins, basis)
    except Exception as _exc:
        logger.debug("product_mi_many_targets_resident: GPU path failed (%s); host fallback", _exc)
        return None


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Host or device for the cross-basis MI scoring: the kernel-tuning entry ``crossbasis_gate_backend``
DEVICE_FALLBACK_ROWS = 20_000  # rows from which the device-born build is taken before a sweep has run
_SWEEP_ROWS = [5_000, 30_000, 100_000]
_SALT = 1
_SWEEP_COLS = 5
_SWEEP_TOP = 10


def _sweep_inputs(dims: dict) -> tuple:
    """``dims["n_samples"]`` rows of ``_SWEEP_COLS`` numeric columns, the host-built pair cross-basis matrix of every unordered pair (degrees 1 and 2) with the specs that rebuild it, a binary target."""
    from ._orth_pair_cross_fe import _pair_device_col_specs, generate_pair_cross_basis_features

    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    X = pd.DataFrame(rng.standard_normal((n, _SWEEP_COLS)).astype(np.float32), columns=[f"x{i}" for i in range(_SWEEP_COLS)])
    y = ((X["x0"] * X["x1"] + 0.5 * rng.standard_normal(n)) > 0).astype(np.int64).to_numpy()
    pairs = [(a, b) for i, a in enumerate(X.columns) for b in X.columns[i + 1 :]]
    eng = generate_pair_cross_basis_features(X, pairs, max_degree=2, basis="auto", min_degree=1)
    specs = _pair_device_col_specs(list(eng.columns), list(X.columns), nbins=10)
    return (X, eng, specs, y, 10)


def _view(mi: np.ndarray) -> np.ndarray:
    """The selection view of a scoring pass: how many candidates, and which are among the best ``_SWEEP_TOP`` (``_ktc_fallback.selection_view``)."""
    from .._ktc_fallback import selection_view

    return selection_view(np.asarray(mi, dtype=np.float64), top=_SWEEP_TOP, tie_band=1e-4)  # Intentional float64: MI statistic


def _sweep_host(X: pd.DataFrame, eng: pd.DataFrame, specs: list, y: np.ndarray, nbins: int) -> np.ndarray:
    """The host scorer: MI of the host-built product matrix."""
    from ._orth_mi_backends import mi_classif_batch_chunked

    return _view(mi_classif_batch_chunked(eng, y, nbins=nbins))


def _sweep_device(X: pd.DataFrame, eng: pd.DataFrame, specs: list, y: np.ndarray, nbins: int) -> np.ndarray:
    """The device-born scoring from the specs; a failed launch raises, so the sweep never records a host fallback as a device time."""
    import cupy as cp

    if specs is None:
        raise RuntimeError("the sweep specs did not parse")
    return _view(_product_mi_blocked(cp, X, specs, y, nbins, "auto"))


def _run_sweep() -> list:
    """Time the host and the device scoring per row count; both must put the same candidates at the top."""
    from pyutilz.dev.benchmarking import sweep_backend_grid

    return list(sweep_backend_grid({"host": _sweep_host, "device": _sweep_device}, {"n_samples": _SWEEP_ROWS}, _sweep_inputs, reference="host", repeats=3, equiv_rtol=1e-6, equiv_atol=1e-6))


try:
    from pyutilz.performance.kernel_tuning.registry import kernel_tuner

    from .._ktc_fallback import rows_fallback

    _SPEC: Any = kernel_tuner(
        kernel_name="crossbasis_gate_backend",
        variant_fns=(),  # the two backends are timed by the sweep callable
        tuner=_run_sweep,
        axes={"n_samples": list(_SWEEP_ROWS)},
        fallback=rows_fallback(__name__),
        gpu_capable=True,
        salt=_SALT,
        cli_label="crossbasis_gate_backend",
    )
except Exception as e:  # best-effort: without a tuner entry the floor decides
    logger.warning("kernel_tuner spec build for crossbasis_gate_backend failed: %s", e)
    _SPEC = None


def crossbasis_device_chosen(n_rows: int, *, operands: object = None) -> bool:
    """Whether the cross-basis scoring of ``n_rows`` rows is made on the device: the per-host cache by the row count, else the ``DEVICE_FALLBACK_ROWS`` floor (``operands``: the live arrays, the placement the tuner is asked for)."""
    if _SPEC is None:
        return int(n_rows) >= DEVICE_FALLBACK_ROWS
    try:
        return str(_SPEC.choose(n_samples=int(n_rows), **({"operands": operands} if operands is not None else {}))) == "device"
    except Exception as exc:
        logger.debug("crossbasis_gate_backend: KTC choose() failed, using the floor: %s", exc)
        return int(n_rows) >= DEVICE_FALLBACK_ROWS


def _product_mi_blocked(cp: Any, raw_X: pd.DataFrame, specs: Sequence[dict], y: Any, nbins: int, basis: str) -> np.ndarray:
    """Plug-in MI of every product column of ``specs`` (built by :func:`build_leg_product_matrix_gpu`) against ``y``, a column block at a time.

    The product matrix is ``n x K`` double; a block of specs is built, scored by the resident plug-in MI and released, so the working set is a block (a quarter of the room under this thread's pool
    limit over three copies of its columns) however many candidates there are. A column's MI depends on that column alone, so the blocks give the single-matrix values."""
    from .._device_sort_safe import device_room

    n = len(raw_X)
    block_cols = int(max(1, min(len(specs), (device_room(cp) // 4) // max(1, 3 * n * 8))))
    parts = []
    for c0 in range(0, len(specs), block_cols):
        mat_gpu = build_leg_product_matrix_gpu(cp, raw_X, list(specs[c0 : c0 + block_cols]), basis=basis)
        parts.append(_resident_mi(cp, mat_gpu, y, nbins))
        del mat_gpu
    return np.concatenate(parts) if parts else np.empty((0,), dtype=np.float64)  # Intentional float64: host cross-basis output contract


def raw_and_product_mi_resident(
    raw_X: pd.DataFrame,
    engineered_X: pd.DataFrame,
    y: Any,
    col_specs: Sequence[dict],
    *,
    nbins: int,
    basis: str = "auto",
) -> Optional[tuple]:
    """DEVICE-BORN twin of the two MI calls inside every ``score_*_cross_basis_by_mi_uplift``: the RAW baseline
    MI (``_mi_classif_batch(raw_X)``) and the ENGINEERED product-matrix MI (``mi_classif_batch_chunked``).

    Rebuilds the engineered product matrix ON the device from the small resident operand columns (collapsing the
    Host product-matrix upload at ``_orth_mi_backends.py's `_mi_classif_batch` host-input `cp.asarray` upload site (dropped the exact line number, which had already gone stale)``) and scores BOTH raw and engineered through the
    SAME percentile-edge resident plug-in MI - so the uplift RATIO is internally consistent (no estimator
    switch / no host-vs-device mismatch that could flip selection). Returns ``(raw_mi_map, eng_mi)`` where
    ``raw_mi_map`` is ``{raw_col: mi}`` and ``eng_mi`` is the (K,) host double array in ``engineered_X.columns``
    order, OR ``None`` on any cupy failure / no-cupy / unsupported basis so the caller falls back to the EXACT
    host scorer (byte-identical default path untouched).

    ``col_specs`` aligns 1:1 with ``engineered_X.columns``: each entry is ``{"legs": [(col, degree), ...]}``."""
    from .._fe_usability_signal import _crit_np_dtype
    _dt = _crit_np_dtype()  # f32 under MLFRAME_CRIT_DTYPE_RELAXED (default); hoisted so _dt is bound on every branch
    try:
        import cupy as cp
    except ImportError as e:
        logger.debug("cupy import failed: %s", e)
        return None
    if engineered_X is None or engineered_X.shape[1] == 0:
        return None
    try:
        if len(col_specs) != engineered_X.shape[1]:
            # Spec / column-count mismatch -> bail to the host scorer (never emit a misaligned ratio).
            return None
        if not crossbasis_device_chosen(len(raw_X), operands=(raw_X,)):
            return None  # the kernel-tuning entry says the host scorer is faster at this row count: the caller runs it
        eng_mi = _product_mi_blocked(cp, raw_X, list(col_specs), y, nbins, basis)
        # RAW baseline through the SAME resident plug-in (uploaded once via the operand cache). The host scorer's
        # _mi_classif_batch(raw_X) under STRICT already routes here; reproducing it keeps the baseline - and thus
        # the uplift ratio + the abs-MI floor - selection-equivalent.
        raw_cols = list(raw_X.columns)
        from .._fe_usability_signal import _crit_np_dtype
        _dt = _crit_np_dtype()  # f32 under MLFRAME_CRIT_DTYPE_RELAXED (default); MI binning is scale-robust; baseline matrix + resident cache share one dtype
        raw_np = np.ascontiguousarray(raw_X.to_numpy(dtype=_dt))
        # DEVICE-ASSEMBLE the raw baseline from its per-column resident operands: each raw column is already
        # uploaded once by the basis builders, so stacking the resident columns content-hits the cache and the
        # whole (n, k) matrix never crosses H2D (vs the prior single whole-matrix upload, a distinct blob that
        # never deduped). Column j is raw_X[raw_cols[j]] verbatim -> same bytes -> selection-identical.
        raw_mi_map = _raw_baseline_mi(cp, raw_np, raw_cols, y, nbins, _dt)
        return raw_mi_map, eng_mi
    except Exception as _exc:
        log_throttle(logger, "_gpu_resident_cross_basis.raw_and_product_mi_resident", logging.WARNING, "raw_and_product_mi_resident: GPU path failed (%s); host fallback", _exc)
        return None
