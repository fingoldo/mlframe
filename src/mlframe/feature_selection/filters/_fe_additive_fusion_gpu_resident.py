"""GPU-RESIDENT twin of :func:`_fe_additive_fusion.propose_additive_fusions`.

RESIDENCY CONTRACT (not a wall win). Gated on the resident flag (``MLFRAME_FE_GPU_STRICT`` + ``MLFRAME_FE_GPU_STRICT_RESIDENT``); default OFF. On this GTX 1050
Ti the half/candidate operands are small (an F2 train slice) and the fusion loop is a sequential disjoint-pair scan, so the GPU twin is EXPECTED to be SLOWER
than the fused njit/numpy CPU path - and that is a PASS by the residency contract. This twin exists for RESIDENCY COMPLETENESS so that, under the resident flag,
the candidate-half columns + the target stay RESIDENT on the device and the per-candidate numeric work (equi-frequency binning, the marginal relevance MIs, each
fused-pair ``a + b`` sum + its binning + its joint MI, and the OLS multiple-R linear-usability separability) runs on cupy with NO per-candidate bulk (n-scaled)
H2D/D2H.

What is resident vs host control-flow (allowed by the contract):
  * RESIDENT (one bulk H2D at entry): the (n, H) matrix of all candidate-half continuous values + the dense y codes. From it the device computes the (n, H)
    equi-frequency bin-code matrix RESIDENT via the distinct-edge-dedup binner ``_usability_njit_pool._gpu_quantile_bin_codes`` (cp.unique adjacent dedup +
    searchsorted side='right' - documented BIT-IDENTICAL to the njit ``_qbin_into`` / host ``_quantile_bin`` per row, and crucially it does NOT interpolate across
    edges the way ``cp.percentile`` does, so the partition is selection-equivalent), every half's marginal relevance MI (``batched_cmi_gpu`` over the resident
    codes), and - in the disjoint-pair loop - the fused ``vals_a + vals_b`` sum, its bin codes (same resident dedup binner), its joint MI, and the three OLS
    multiple-R fits, ALL on resident device arrays. Binning is fully on the device with NO binning D2H.
  * HOST scalar / bounded D2H (allowed; NOT binning - the binning above stays resident): the relevance-MI vector (H floats, a per-FAMILY result), and the
    PROBE-INPUT code pulls - each relevant half's resident code row pulled ONCE for the permutation-null floor and, per ADMITTED pair, the fused code row + the
    required fused-values return array. The floor / ``_cmi_from_binned`` / raw-subsumption probes are CPU-interface helpers (host int codes; themselves GPU-routed
    internally via ``_cmi_gpu_enabled``), so feeding them needs a host code array - but that D2H is for the PROBE, not the binning, and is bounded O(H + n_fusions),
    never per-candidate. ``fused_vals`` is a REQUIRED return (the same single array the CPU path holds). Audited: NO binning D2H; only these bounded
    probe-input/return pulls.

Selection-equivalence: the proposed ``add(half_a, half_b)`` fusions (names + order
+ subsumed fragments/raws) MATCH the CPU :func:`propose_additive_fusions` - the
same equi-frequency partition (``_gpu_quantile_bin_codes`` is bit-identical to the host ``_quantile_bin`` value-edge binning), the same Miller-Madow plug-in MI
(``batched_cmi_gpu`` / ``_cmi_from_binned`` per pair), the same relevance floor, the same binned-MI / OLS-R separability gates, and the same raw-subsumption
probe. Only float reduction order differs (~1e-15 for the MI/entropy, the OLS solve), to which the partition + the chance-margin gates are tolerant.

Any cupy / device / import error raises so the caller falls back to the CPU path,
keeping the default (flag-off) path byte-identical and a GPU fault never breaking a fit.


Backends and memory (2026-11-16): the host or device choice is the ``fe_additive_fusion_backend`` entry of ``_fe_additive_fusion_ktc`` (STRICT-resident forces the device). The pass scores on a row block (subsample)
(``MLFRAME_FE_FUSION_MAX_ROWS``) of at most the candidate halves' columns, so the device working set is bounded by that cap times the half count, not by the frame; the OLS separability test is one float32
Gram matrix of ``[a, b, fused, y]`` per pair (``_pair_multiple_r_gpu``). ``audits/2026-10-22/profiles/_fe_additive_fusion_gpu_resident.md`` has the measured figures.
"""
from __future__ import annotations

from mlframe.utils.log_throttle import log_throttle

import logging
from mlframe.utils.env_flags import env_int
from typing import Any, Optional

import numpy as np
from mlframe._finite import all_finite

from ._lazy_host_codes import LazyHostCodes, size_of

logger = logging.getLogger("mlframe.feature_selection.filters.mrmr")


def _pair_multiple_r_gpu(cp, ca, cb, fused, yv_dev, y_std: float) -> tuple:
    """``(R_a, R_b, R_pair, R_fused)``: multiple correlations of ``y`` on ``ca``, on ``cb``, on both, and on the fused column, from ONE centred float32 Gram matrix of ``[ca, cb, fused, y]``.

    The four OLS fits of the separability test need only the 4 x 4 covariance, so the (n, k) double design, normal equations and the double ``gemm`` / ``gemv`` of ``_multiple_r_gpu`` (half the device time of
    a pair evaluation on a consumer card with 1/32 double rate) are replaced by one float32 ``matmul`` and a host solve of the 4 x 4 block. Selection-equivalent: the margins compared against are of order 2/sqrt(n).
    Degenerate columns (zero spread, singular pair block) give 0.0 as on the host (``multiple_r_from_gram``)."""
    n = int(ca.shape[0])
    if n < 3 or y_std <= 1e-12:
        return 0.0, 0.0, 0.0, 0.0
    m = cp.stack([ca, cb, fused, yv_dev], axis=1).astype(cp.float32, copy=False)
    m = m - m.mean(axis=0, keepdims=True)
    from ._fe_additive_fusion import multiple_r_from_gram

    return multiple_r_from_gram(cp.asnumpy(cp.matmul(m.T, m)))


def _raw_half_scales(cp: Any, vals_cols: list) -> np.ndarray:
    """Per-half scale for the weighted sum, from the halves' values BEFORE non-finite entries are zeroed: ``nanstd`` ignores a NaN row and falls back to 1.0 for a non-finite or zero spread, as the host ``_half_scale`` does."""
    out = np.ones(len(vals_cols), dtype=np.float64)  # Intentional float64: scale statistics
    sds = np.full(len(vals_cols), np.nan, dtype=np.float64)  # Intentional float64: scale statistics
    on_device = [j for j, c in enumerate(vals_cols) if hasattr(c, "dev")]
    if on_device:
        # the reductions are queued one after another and read back with ONE copy (a blocking read per column drained the queue H times)
        sds[on_device] = cp.asnumpy(cp.stack([cp.nanstd(vals_cols[j].dev.astype(cp.float64, copy=False).ravel()) for j in on_device]))  # Intentional float64: the column scales are computed at double, the sds > 0 test depends on them
    for j, c in enumerate(vals_cols):
        if not hasattr(c, "dev"):
            sds[j] = float(np.nanstd(np.asarray(c, dtype=np.float64)))  # Intentional float64: the column scales are computed at double, the sds > 0 test depends on them
    ok = np.isfinite(sds) & (sds > 0.0)
    out[ok] = sds[ok]
    return out


def _collect_gpu_candidate_halves(newly_engineered_names: list, engineered_recipes: dict, engineered_continuous: dict, n_rows: int, raw_name_set: set) -> tuple:
    """Host filters for the candidate halves (recipe + continuous values of the right length + a raw token); returns ``(names, recipes, tokens, values)``."""
    from ._fe_additive_fusion import _bare_tokens

    # Candidate halves (cheap host filters identical to the CPU pre-pass): a replayable recipe + continuous values of the right length + at least one raw token.
    # Collect the names/recipes/tokens on host; the n-scaled VALUES go up to the device ONCE as a single (n, H) matrix (the only bulk H2D in this stage).
    _names: list = []
    _recs: list = []
    _toks: list = []
    _vals_cols: list = []
    for nm in newly_engineered_names:
        rec = engineered_recipes.get(nm)
        vals = engineered_continuous.get(nm)
        if rec is None or vals is None:
            continue
        # A device-backed engineered column stays a device array: it is stacked into the (n, H) matrix below without a host round trip.
        # Intentional float64: fused column values stay float64 so the fit and replay paths match exactly
        vals = vals if hasattr(vals, "dev") else np.asarray(vals, dtype=np.float64).ravel()
        if vals.shape[0] != n_rows:
            continue
        toks = _bare_tokens(nm, raw_name_set)
        if not toks:
            continue
        _names.append(nm)
        _recs.append(rec)
        _toks.append(toks)
        _vals_cols.append(vals)
    return _names, _recs, _toks, _vals_cols


def _upload_and_subsample(cp: Any, _vals_cols: list, n_rows: int, y_dense: np.ndarray, H: int, y_linear: "np.ndarray | None" = None) -> tuple:
    """Bulk H2D of the (n, H) half-values matrix and y codes plus the strided scoring subsample; returns ``(vals_dev, y_dev, vals_sc, y_dense_sc, y_dev_sc, stride)``.

    ``y_linear`` (the continuous target, when the fit has one) replaces the class codes in the two device targets the linear-usability tests read (``y_dev``, ``y_dev_sc``): the host path reads its separability R against the
    continuous target (the Pearson correlation with a rank code says little about a heavy-tailed value's linear usability); the MI primitives keep the host codes ``y_dense_sc``.
    """
    # Admission before the full (n, H) values and the (n,) target cross to the card: a refusal raises the device out-of-memory error the
    # caller's handler already treats as a device fault, so the CPU fusion runs.
    from ._fe_gpu_vram import fe_gpu_has_vram_cushion

    _need = 2 * int(n_rows) * int(H) * 8 + int(n_rows) * 8
    if not fe_gpu_has_vram_cushion(_need):
        raise cp.cuda.memory.OutOfMemoryError(_need, 0)
    # ---- ONE bulk H2D: the (n, H) half-values matrix + the y codes. Everything below stays resident. ----
    if all(hasattr(c, "dev") for c in _vals_cols):
        # Intentional float64: fused column values stay float64 so the fit and replay paths match exactly
        _stk = cp.stack([c.dev.astype(cp.float64, copy=False).ravel() for c in _vals_cols], axis=1)
        vals_dev = cp.where(cp.isfinite(_stk), _stk, cp.asarray(0.0, dtype=_stk.dtype))  # (n, H) built on the device - FULL n (output values)
    else:
        # Intentional float64: fused column values stay float64 so the fit and replay paths match exactly
        vals_host = np.empty((n_rows, H), dtype=np.float64)
        for j in range(H):
            vals_host[:, j] = _vals_cols[j] if not hasattr(_vals_cols[j], "dev") else np.asarray(_vals_cols[j]).ravel()
        vals_host = np.nan_to_num(vals_host, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        vals_dev = cp.asarray(vals_host)  # (n, H) resident - FULL n (output values)
    y_dev = cp.asarray(y_linear if y_linear is not None else y_dense)  # (n,) resident: the continuous target for the linear tests when the fit has one, else the class codes

    # SCORING SUBSAMPLE. The fusion stage only DECIDES which disjoint half-pairs to fuse (per-half relevance MI + floor, then the O(H^2) per-pair add/sub MI + OLS-R
    # separability razor). Every such decision is a wide-margin MI/floor comparison that is selection-equivalent under a large strided subsample, while binning the
    # (n, H) matrix + scoring O(H^2) fused pairs on full 1M rows dominates this stage. Score halves AND fused pairs on the SAME strided subsample (consistent scale ->
    # the fused-vs-strong-half razor cannot drift), above MLFRAME_FE_FUSION_MAX_ROWS (default 250k, 0=full-n). ``vals_dev`` stays FULL n so an ADMITTED compound's
    # ``fused_vals`` (materialised downstream) is built at full resolution.
    _fus_max = env_int("MLFRAME_FE_FUSION_MAX_ROWS", 250000)
    # Floor division gave stride==1 (no thinning) for any n_rows strictly between _fus_max and 2*_fus_max, so "caps at <=_fus_max rows" was only true once n_rows
    # reached ~2*_fus_max. Ceiling division actually caps at n_rows (matches _hinge_detect's fix).
    _stride = -(-n_rows // _fus_max) if _fus_max > 0 and n_rows > _fus_max else 1
    if _stride > 1:
        vals_sc = cp.ascontiguousarray(vals_dev[::_stride])  # (n_sc, H) resident - scoring only
        y_dense_sc = np.ascontiguousarray(y_dense[::_stride])
        y_dev_sc = cp.ascontiguousarray(y_dev[::_stride])
    else:
        vals_sc, y_dense_sc, y_dev_sc = vals_dev, y_dense, y_dev
    return vals_dev, y_dev, vals_sc, y_dense_sc, y_dev_sc, _stride


def _gpu_relevant_halves(cp: Any, vals_sc: Any, nbins: int, y_dense_sc: np.ndarray, _names: list, _recs: list, _toks: list, seed: int) -> tuple:
    """Bin every half on the device, score its relevance MI and keep those above their permutation floor; returns ``(halves, quantile_grid)``."""
    from ._fe_batched_mi import batched_cmi_gpu
    from ._fe_cmi_redundancy_gate import _conditional_perm_null
    from ._usability_njit_pool import _gpu_quantile_bin_codes

    H = len(_names)
    # Per-half bin codes ON THE DEVICE via the distinct-edge-dedup resident binner ``_gpu_quantile_bin_codes`` (cp.unique adjacent dedup + searchsorted side='right',
    # the SAME np.quantile linear-interp edges as the host ``_quantile_bin`` / njit ``_qbin_into`` - it is documented BIT-IDENTICAL to ``_qbin_into`` per row, so the
    # partition is SELECTION-EQUIVALENT to the CPU pre-pass). Unlike ``cp.percentile`` it does NOT shift values across edges. The binner is row-oriented ((m, n)), so
    # the (n, H) operand is binned as its transpose (H, n); codes come back resident (H, n) - no code H2D/D2H for the binning itself.
    qs = cp.linspace(0.0, 1.0, int(nbins) + 1)
    codes_T_dev, _kx = _gpu_quantile_bin_codes(cp.ascontiguousarray(vals_sc.T), qs)  # (H, n_sc) resident codes
    codes_dev = cp.ascontiguousarray(codes_T_dev.T)  # (n_sc, H) resident

    # Every half's marginal relevance MI(half; y) in ONE batched device workload over the RESIDENT codes (no
    # code H2D). Same Miller-Madow plug-in MI as the CPU pre-pass's batched_cmi_gpu.
    # Intentional float64: statistic vector (MI), exact ties decide the selection
    mis = np.asarray(batched_cmi_gpu(codes_dev, y_dense_sc, None), dtype=np.float64)

    halves: list[dict] = []
    for j in range(H):
        mi = float(mis[j])
        # _conditional_perm_null accepts an ALREADY-RESIDENT cupy candidate (its resident-input branch consumes it without a re-upload), so the floor probe runs on the
        # resident column directly. The host copy of the codes is only needed by the downstream fusion probe for halves that actually SURVIVE the floor gate - pulling it
        # before the gate paid a per-half D2H for every irrelevant half too (most of the pool, by design).
        col_dev = cp.ascontiguousarray(codes_dev[:, j])
        floor, _ = _conditional_perm_null(col_dev, y_dense_sc, None, seed=seed)
        if mi <= floor:
            continue  # not relevant - never a fusion half
        halves.append({
            "name": _names[j], "recipe": _recs[j], "tokens": _toks[j],
            "mi": mi, "floor": float(floor), "col": j,
        })
    return halves, qs


def _gpu_least_squares_weights(cp: Any, vals_dev: Any, ha: dict, hb: dict, y_lin_dev: Any) -> "tuple[float, float] | None":
    """The device twin of :func:`_fe_additive_fusion.least_squares_half_weights`: the 3 x 3 normal equations of ``y ~ w_a * a + w_b * b + c`` over the full-n halves, solved on the host; ``None`` for an unusable target or a zero weight."""
    # Intentional float64: a two-column least-squares fit read once per pair
    a = vals_dev[:, ha["col"]].astype(cp.float64, copy=False)
    b = vals_dev[:, hb["col"]].astype(cp.float64, copy=False)  # Intentional float64: same two-column fit
    y = y_lin_dev.astype(cp.float64, copy=False)  # Intentional float64: same two-column fit
    design = cp.stack([a, b, cp.ones_like(a)], axis=1)
    gram, rhs = cp.asnumpy(design.T @ design), cp.asnumpy(design.T @ y)
    if not (all_finite(gram) and all_finite(rhs)):
        return None
    w = np.linalg.lstsq(gram, rhs, rcond=None)[0][:2]
    if not all_finite(w) or np.any(np.abs(w) < 1e-12):
        return None
    return float(1.0 / abs(w[0])), float(1.0 / abs(w[1]))


def _gpu_evaluate_pair(
    self: Any, cp: Any, ha: dict, hb: dict, vals_sc: Any, y_dense_sc: np.ndarray, qs: Any, yc_dev: Any, y_std: float, n_rows: int, _floor_margin: float,
    vals_dev: Any = None, y_lin_dev: Any = None,
) -> Optional[tuple]:
    """``(binary, binned_codes, mi, weights)`` of an admitted pair, or ``None``: the plain sum first, the scale-normalised sum only when
    the plain sum is refused and the halves sit on different scales (the CPU path's :func:`_evaluate_fusion_pair`)."""
    plain = _gpu_evaluate_pair_weighted(self, cp, ha, hb, vals_sc, y_dense_sc, qs, yc_dev, y_std, n_rows, _floor_margin, (1.0, 1.0))
    if plain is not None:
        return (*plain, (1.0, 1.0))
    fitted = _gpu_least_squares_weights(cp, vals_dev, ha, hb, y_lin_dev) if vals_dev is not None and y_lin_dev is not None else None
    weights = fitted if fitted is not None else (ha["scale"], hb["scale"])
    if weights == (1.0, 1.0):
        return None
    scaled = _gpu_evaluate_pair_weighted(self, cp, ha, hb, vals_sc, y_dense_sc, qs, yc_dev, y_std, n_rows, _floor_margin, weights)
    return None if scaled is None else (*scaled, weights)


def _gpu_evaluate_pair_weighted(
    self: Any, cp: Any, ha: dict, hb: dict, vals_sc: Any, y_dense_sc: np.ndarray, qs: Any, yc_dev: Any, y_std: float, n_rows: int, _floor_margin: float, weights: tuple
) -> Optional[tuple]:
    """Pick the ``add`` / ``sub`` alignment of two halves on the device and test additive separability; ``(binary, binned_codes, mi)`` or ``None``.
    ``weights`` divides each half before the sum: ``(1.0, 1.0)`` is the plain sum."""
    from ._fe_mi_contract import quantize_mi_tiebreak
    from ._mi_greedy_cmi_fe import _cmi_from_binned
    from ._usability_njit_pool import _gpu_quantile_bin_codes

    # FUSED SUM + its bin codes RESIDENT: vals_a + vals_b on the device, then the distinct-edge-dedup resident binner ``_gpu_quantile_bin_codes``
    # (selection-equivalent to the host ``_quantile_bin``; no interpolation drift). The sum + binning both stay resident - no binning D2H.
    ca = vals_sc[:, ha["col"]] / weights[0]  # SCORING operands (subsampled); output built full-n on admit
    cb = vals_sc[:, hb["col"]] / weights[1]
    # SIGN-AWARE ALIGNMENT (mirrors the CPU path in _fe_additive_fusion.py). Each half is picked by SIGN-INVARIANT MI, so ``ca + cb`` can be DESTRUCTIVE toward y (a
    # garbage compound that still clears the gate and forces retention re-attachment -> fragmentation). Build BOTH ``ca + cb`` and ``ca - cb`` resident, bin each with
    # the same distinct-edge-dedup binner, and keep the one whose binned MI with y is higher; prefer ``add`` unless ``sub`` beats it by more than the stronger half's
    # marginal-perm floor. Selection-equivalent to the CPU add/sub decision: the choice is by a floor-scaled MI margin, so the cupy-vs-numpy reduction delta (~1e-12)
    # cannot flip the alignment.
    _strong = ha if ha["mi"] >= hb["mi"] else hb
    # cp.where(cp.isfinite) not cp.nan_to_num(nan=0,...): cupy's nan_to_num runs cupy.isnan() on each
    # scalar fill arg (a blocking D2H sync per call); the where form is elementwise + identical.
    _t_add = ca + cb
    _fadd = cp.where(cp.isfinite(_t_add), _t_add, cp.asarray(0.0, dtype=_t_add.dtype))
    _t_sub = ca - cb
    _fsub = cp.where(cp.isfinite(_t_sub), _t_sub, cp.asarray(0.0, dtype=_t_sub.dtype))
    _bcodes, _kxf = _gpu_quantile_bin_codes(cp.stack([_fadd, _fsub], axis=0), qs)  # (2, n) resident codes
    # Snapped to the shared MI grid exactly as the host proposal does, so a comparison inside the CPU/GPU last-bit noise decides the same way on both backends.
    _mi_add = quantize_mi_tiebreak(float(_cmi_from_binned(_bcodes[0], y_dense_sc, None)))  # resident codes -> no re-upload
    _mi_sub = quantize_mi_tiebreak(float(_cmi_from_binned(_bcodes[1], y_dense_sc, None)))
    if _mi_sub > _mi_add + _floor_margin * _strong["floor"]:
        _binary, fused_dev, fvb_dev, fused_mi = "sub", _fsub, _bcodes[1], _mi_sub
    else:
        _binary, fused_dev, fvb_dev, fused_mi = "add", _fadd, _bcodes[0], _mi_add
    _binned_mi_passes = quantize_mi_tiebreak(fused_mi) > quantize_mi_tiebreak(_strong["mi"] + _floor_margin * _strong["floor"])
    # OLS multiple-R separability, fully resident (the n-scaled lstsq runs on the device columns).
    _r_a, _r_b, _r_fused, _r_fused_single = _pair_multiple_r_gpu(cp, ca, cb, fused_dev, yc_dev, y_std)
    _r_best_single = max(_r_a, _r_b)
    # Was `/ max(np.sqrt(float(n_sc)), 1.0)` - the SCORING-SUBSAMPLE row count - while the CPU sibling (_fe_additive_fusion.py) computes the identical margin against
    # the TRUE, full fit row count. Above the subsample threshold this made the GPU threshold systematically stricter than the CPU one (2/sqrt(250k)=0.004 vs
    # 2/sqrt(1M)=0.002 at n=1M), not merely the same decision scored on fewer rows (the separate, already-known B-20 sampling-noise divergence). Use n_rows (the true
    # fit row count) to match.
    _r_margin = float(getattr(self, "fe_additive_fusion_ols_r_margin_sd", 2.0)) / max(np.sqrt(float(n_rows)), 1.0)
    _ols_passes = (not _binned_mi_passes) and _r_fused > _r_best_single + _r_margin
    # As on the host: the compound is the UNWEIGHTED sum, so it must keep the linear usability of the two-half fit the scale-free tests approved.
    # When the second half adds real linear signal to the pair, the compound must show that gain itself: it has to beat the stronger half alone by the same chance margin.
    _keeps_both_halves = not (_r_fused > _r_best_single + _r_margin) or _r_fused_single > _r_best_single + _r_margin
    if not ((_binned_mi_passes or _ols_passes) and _keeps_both_halves):
        from ._fe_rejection_ledger import record_fe_rejection

        record_fe_rejection(
            self, gate="additive_fusion", candidate=f"{ha['name']}+{hb['name']}", operands=(ha["name"], hb["name"]), operator=_binary,
            observed=float(fused_mi), threshold=float(_strong["mi"] + _floor_margin * _strong["floor"]),
            reason=("binned MI and OLS multiple-R separability both below their bars" if not (_binned_mi_passes or _ols_passes)
                    else "the unweighted sum loses one half's linear signal (scale imbalance between the halves)"),
        )
        return None
    return _binary, fvb_dev, fused_mi


def _gpu_build_fusion(self: Any, cp: Any, ha: dict, hb: dict, _binary: str, vals_dev: Any, existing_names: set, weights: tuple = (1.0, 1.0)) -> tuple:
    """Full-n fused values (kept lazily on the device) plus the unique name and ``unary_binary`` recipe of an admitted pair; returns ``(fused_vals, name, recipe)``."""
    from .engineered_recipes import build_unary_binary_recipe

    # Build the fused recipe via the EXISTING unary_binary + nested-parent machinery (host; replays byte-exactly). The fused VALUES are a REQUIRED return (recipe
    # fit_values_for_edges + the admitted "values" the caller materialises) - the SAME single array the CPU path holds - so build the chosen (add/sub) fused sum at
    # FULL n from the full-resolution operands (the add/sub CHOICE was decided on the scoring subsample; the materialised values must be full-n), clean it identically
    # to the scored sum, and pull it back ONCE here, only on an ADMITTED pair (bounded by the fusions).
    _fa = vals_dev[:, ha["col"]] / weights[0]
    _fb = vals_dev[:, hb["col"]] / weights[1]
    _tfull = (_fa - _fb) if _binary == "sub" else (_fa + _fb)
    _fused_full = cp.where(cp.isfinite(_tfull), _tfull, cp.asarray(0.0, dtype=_tfull.dtype))
    # Stays on the device: the recipe edges are fitted there and the consumer bins / stores it from there; a host reader copies it back (once) on demand.
    # Intentional float64: fused column values stay float64 so the fit and replay paths match exactly
    fused_vals = LazyHostCodes(_fused_full.astype(cp.float64, copy=False), np.float64)
    name = f"{_binary}({ha['name']},{hb['name']})"
    base = name
    k = 2
    while name in existing_names:
        name = f"{base}_{k}"
        k += 1
    recipe = build_unary_binary_recipe(
        name=name,
        src_a_name=ha["name"], src_b_name=hb["name"],
        unary_a_name="identity", unary_b_name="identity",
        binary_name=_binary,
        unary_preset=str(getattr(self, "fe_unary_preset", "medium")),
        binary_preset=str(getattr(self, "fe_binary_preset", "minimal")),
        quantization_nbins=self.quantization_nbins,
        quantization_method=self.quantization_method,
        quantization_dtype=self.quantization_dtype,
        fit_values_for_edges=fused_vals,
        nested_parent_a=ha["recipe"],
        nested_parent_b=hb["recipe"],
        fuse_scales=None if tuple(weights) == (1.0, 1.0) else (float(weights[0]), float(weights[1])),
    )
    return fused_vals, name, recipe


def propose_additive_fusions_gpu(
    self,
    *,
    engineered_recipes: dict,
    engineered_continuous: dict,
    newly_engineered_names: list,
    raw_name_set: set,
    cols: list,
    classes_y: np.ndarray,
    X: Any,
    nbins: int,
    seed: int = 0,
    verbose: int = 0,
) -> tuple:
    """GPU-resident twin of :func:`_fe_additive_fusion.propose_additive_fusions`.

    Returns the SAME ``(admitted, subsumed, subsumed_raws)`` triple (selection-
    equivalent: same fused names/order + same subsumed fragments/raws) as the CPU
    path. Raises on any cupy/device error so the caller falls back to the CPU body.

    The candidate-half continuous values + the dense y codes are uploaded ONCE (bulk H2D) into resident device arrays; the per-half binning, relevance MIs, and
    every fused-pair sum/bin/MI/OLS-R run resident. Bounded host control-flow (the relevance-MI vector, the per-half/per-pair bin-code rows the floor +
    raw-subsumption probes consume, the scalar gate compares) mirrors the CPU pre-pass's OWN host code arrays.

    A raw token can recur as an operand of multiple accepted fusions; ``resident_operand`` already dedupes its H2D upload by content, but the downstream
    quantile-binning of that SAME resident array was still recomputed per recurrence - ``_raw_bin_cache`` below dedupes that too (keyed by raw column name,
    mirroring the CPU twin's ``_raw_bin_cache``)."""
    import cupy as cp

    if not engineered_recipes or not newly_engineered_names:
        return [], set(), set()

    _floor_margin = float(getattr(self, "fe_additive_fusion_floor_margin", 1.0))
    _max_fusions = int(getattr(self, "fe_additive_fusion_max", 4))
    _raw_bin_cache: dict[str, Any] = {}

    # y codes (dense int) the MI primitives score against - host preamble identical to the CPU path
    # (continuous y is quantile-binned, not int-truncated; see _y_encoding.encode_y_for_classif_mi).
    from ._y_encoding import encode_y_for_classif_mi

    y_dense = encode_y_for_classif_mi(classes_y)
    n_rows = y_dense.shape[0]

    _names, _recs, _toks, _vals_cols = _collect_gpu_candidate_halves(newly_engineered_names, engineered_recipes, engineered_continuous, n_rows, raw_name_set)

    if len(_names) < 2:
        return [], set(), set()

    H = len(_names)
    _y_linear = getattr(self, "_fe_prewarp_y_continuous_", None)
    _y_linear = np.asarray(_y_linear, dtype=np.float64).ravel() if _y_linear is not None and size_of(_y_linear) == n_rows else None  # Intentional float64: the continuous target of the linear tests
    vals_dev, _y_dev, vals_sc, y_dense_sc, y_dev_sc, _stride = _upload_and_subsample(cp, _vals_cols, n_rows, y_dense, H, _y_linear)

    halves, qs = _gpu_relevant_halves(cp, vals_sc, nbins, y_dense_sc, _names, _recs, _toks, seed)

    if len(halves) < 2:
        return [], set(), set()

    # Each half is divided by its own full-n standard deviation in the compound (the CPU path's _half_scale), one host read for all halves.
    _scales = _raw_half_scales(cp, _vals_cols)
    for _h in halves:
        _h["scale"] = float(_scales[_h["col"]])

    # Strongest half first so the most-informative disjoint pair is fused before the cap.
    halves.sort(key=lambda h: h["mi"], reverse=True)

    # Resident float target for the OLS multiple-R fits (cleaned once) - on the SCORING subsample (the OLS-R
    # separability razor is a decision, scored on the same sample as the MI razor).
    # Intentional float64: regression design and target in double, the fit solve they feed needs that precision
    yc_dev = y_dev_sc.astype(cp.float64)
    y_std = float(cp.std(yc_dev))

    admitted: list[dict] = []
    subsumed: set = set()
    subsumed_raws: set = set()
    used: set = set()
    existing_names = set(engineered_recipes) | {cols[i] for i in range(len(cols))}

    for ia in range(len(halves)):
        if len(admitted) >= _max_fusions:
            break
        ha = halves[ia]
        if ha["name"] in used:
            continue
        for ib in range(ia + 1, len(halves)):
            hb = halves[ib]
            if hb["name"] in used:
                continue
            if ha["tokens"] & hb["tokens"]:
                continue
            _fusion = _gpu_evaluate_pair(self, cp, ha, hb, vals_sc, y_dense_sc, qs, yc_dev, y_std, n_rows, _floor_margin, vals_dev, _y_dev if _y_linear is not None else None)
            if _fusion is None:
                continue
            _binary, fvb_dev, fused_mi, _weights = _fusion
            fused_vals, name, recipe = _gpu_build_fusion(self, cp, ha, hb, _binary, vals_dev, existing_names, _weights)
            admitted.append({"name": name, "values": fused_vals, "recipe": recipe, "mi": fused_mi})
            existing_names.add(name)
            subsumed.add(ha["name"])
            subsumed.add(hb["name"])
            used.add(ha["name"])
            used.add(hb["name"])
            # RAW-OPERAND SUBSUMPTION - identical verdict to the CPU path. The raw operand originates on host (a column of X), so it is uploaded with a BOUNDED H2D (one
            # column, per ACCEPTED fusion - bounded, NOT per-candidate) and binned RESIDENT via the same distinct-edge-dedup binner, keeping ALL binning on the device. The
            # keep-probe (``raw_retains_signal_given_genuine_children``) takes the raw and the fused (genuine child) codes as resident arrays and only fetches host copies on
            # its rare host fallbacks.
            _subsumed_raw_operand_check_gpu(ha, hb, subsumed_raws, X, n_rows, _raw_bin_cache, _stride, qs, y_dense_sc, seed, fvb_dev, self, fused_vals)
            if verbose:
                logger.info(
                    "MRMR FE additive-fusion [GPU-resident]: fused %r (mi=%.4f) + %r (mi=%.4f) -> %r "
                    "(mi=%.4f, margin x%.2f); dropping the two subsumed fragments.",
                    ha["name"], ha["mi"], hb["name"], hb["mi"], name, fused_mi, _floor_margin,
                )
            break  # ha consumed; move to the next un-used half

    return admitted, subsumed, subsumed_raws


def _subsumed_raw_operand_check_gpu(ha, hb, subsumed_raws, X, n_rows, _raw_bin_cache, _stride, qs, y_dense_sc, seed, fvb_dev, fit=None, fused_vals=None):
    """Check each candidate fusion operand against the raw columns the selection already subsumes; ``fit`` and ``fused_vals`` feed the host's tail-concentration override."""
    from mlframe.feature_selection.filters._usability_njit_pool import _gpu_quantile_bin_codes
    from mlframe.feature_selection.filters._fe_raw_redundancy_drop import raw_retains_signal_given_genuine_children
    from mlframe.feature_selection.filters._fe_raw_redundancy_anchors import _is_numeric_column
    from mlframe.feature_selection.filters._fe_raw_redundancy_helpers import raw_is_tail_concentrated_subsumed

    _y_cont_for_tail = getattr(fit, "_fe_prewarp_y_continuous_", None)
    _fused_host = None

    for _rn in ha["tokens"] | hb["tokens"]:
        if _rn in subsumed_raws:
            continue
        _rv = None
        try:
            if hasattr(X, "columns") and _rn in getattr(X, "columns", []) and _is_numeric_column(X[_rn]):  # a categorical operand is skipped, as on the host
                # Intentional float64: fused column values stay float64 so the fit and replay paths match exactly
                _rv = np.asarray(X[_rn], dtype=np.float64).ravel()
        except Exception as e:
            log_throttle(logger, "fe_additive_fusion_gpu_resident.hot_loop_warning", logging.WARNING, "reading raw column %r failed: %s", _rn, e)
            _rv = None
        if _rv is None or _rv.shape[0] != n_rows:
            continue
        _cached = _raw_bin_cache.get(_rn)
        if _cached is not None:
            _rvb_dev = _cached
        else:
            # Subsample the raw operand onto the SAME scoring rows as the fused child codes (the fused
            # child codes are the subsampled fused sum) so the keep-probe's raw / child / y all share the strided sample
            # - the subsumption verdict is a wide-margin decision, selection-equivalent to the full-n probe.
            _rv_sc = _rv[::_stride] if _stride > 1 else _rv
            # The same raw token column recurs across accepted fusions -> content-keyed resident cache so it
            # uploads once (H2D audit: 4x re-uploads). Read-only (binned below) -> selection-equivalent.
            from mlframe.feature_selection.filters._fe_resident_operands import resident_operand

            _rv_dev = resident_operand(np.nan_to_num(_rv_sc, nan=0.0, posinf=0.0, neginf=0.0), ("addfusion_rawprobe", _rn))  # 1 col, cached once
            _rvb_dev_full, _kxr = _gpu_quantile_bin_codes(_rv_dev[None, :], qs)  # resident bin codes
            _rvb_dev = _rvb_dev_full[0]
            _raw_bin_cache[_rn] = _rvb_dev
        # Hand the probe the RESIDENT raw candidate + fused-child codes so its conditioning support is
        # built DEVICE-BORN (no cmi_z / order/z_rank H2D); the host copies stay the fallback.
        _retains = raw_retains_signal_given_genuine_children(
            raw_bin=None, y_bin=y_dense_sc, genuine_child_bins=None, seed=seed,
            raw_bin_dev=_rvb_dev, genuine_child_bins_dev=[fvb_dev],
        )
        # TAIL-CONCENTRATION OVERRIDE, the host proposal's second verdict: the binned keep-probe sees phantom private residual in a heavy-tailed raw that the fused compound subsumes continuously.
        if _retains and _y_cont_for_tail is not None and fused_vals is not None:
            if _fused_host is None:
                _fused_host = np.asarray(fused_vals, dtype=np.float64)  # Intentional float64: one bounded read of the admitted fused values  # loop-invariant-ok: read once, guarded by `_fused_host is None`
            if raw_is_tail_concentrated_subsumed(
                _rv,
                _y_cont_for_tail,
                [_fused_host],
                min_corr=float(getattr(fit, "fe_raw_tail_subsume_min_corr", 0.85)),
                rank_frac=float(getattr(fit, "fe_pair_usability_admission_rank_frac", 0.7)),
            ):
                _retains = False
        if not _retains:
            subsumed_raws.add(_rn)
