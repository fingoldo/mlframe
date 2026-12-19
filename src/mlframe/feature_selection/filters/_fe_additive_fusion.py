"""C2 ADDITIVE-FUSION of two unfused, additively-separable engineered halves.

When the FE pair search constructs the two additively-separable halves of a compound target ``y = f(group_1) + g(group_2) + noise`` - e.g. ``y = a**2/b +
log(c)*sin(d)`` materialised as the SEPARATE engineered features ``div(neg(b),a__p2sin1)`` (the {a,b} half) and ``mul(log(c),sin(d))`` (the {c,d} half) - but
does NOT fuse them into the single ``add(...)`` compound, the two fragments survive side by side. The conditional-MI redundancy gates cannot collapse them (each
fragment carries a PRIVATE additive term the OTHER does not span, so both keep a large CMI) and the downstream model never sees the fused feature. This is the
FUSION-blocked failure mode of the distribution-robustness goal (``test_f2_single_compound_across_distributions`` heavy_tailed / mixed).

The fix reuses the EXISTING ``unary_binary`` recipe machinery - NO new recipe kind. A fused candidate ``add(half_a, half_b)`` (or ``sub`` - see SIGN-AWARE
ALIGNMENT below) is built with ``binary_name in {'add','sub'}``, ``unary_names=('identity','identity')`` and ``nested_parent_a/b`` set to the two halves' own
``EngineeredRecipe`` objects, so it replays byte-exactly by recursively replaying the parents (``_recipe_unary_binary.py``). SIGN-AWARE ALIGNMENT: since each
half is chosen by SIGN-INVARIANT MI, a half may arrive sign-flipped; the builder scores BOTH ``ha+hb`` and ``ha-hb`` against y and keeps the better-aligned one
(``binary_name`` records which), so a destructive sum is never materialised. The candidate is proposed ONLY when two surviving engineered features (or one
engineered + one raw operand) have:
  * DISJOINT raw-token sets (no shared raw operand - they cover different signal groups);
  * each half RELEVANT (its binned MI clears a marginal-permutation null floor);
  * GENUINE additive separability: the fused ``add`` MI strictly exceeds BOTH halves'
    MI by a margin (so an unrelated pair whose sum carries no joint uplift is never fused).
When admitted, the fused compound is materialised exactly like an escalation survivor and the two now-subsumed fragment columns are dropped from
``selected_vars`` / the recipe dict (the fused compound carries both their additive terms, so each fragment's conditional excess given the fused feature
collapses - the redundancy logic the S5 gate would apply, realised structurally here because the fragments pre-date the fusion candidate).

Default-ON (``fe_additive_fusion_enable``); self-gates to a no-op when fewer than two relevant disjoint engineered halves are present (the common case), so it
is byte-identical on every target that does not exhibit the unfused-additive-halves pattern.
"""
from __future__ import annotations

from mlframe.feature_selection.filters._fast_host_ops import stack_columns

from mlframe.utils.log_throttle import log_throttle

import logging
import re
from typing import Any, Optional

import numpy as np
from mlframe._finite import all_finite
from mlframe.utils.array_shape import size_of
from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype

logger = logging.getLogger("mlframe.feature_selection.filters.mrmr")

# Split an engineered name into identifier tokens (``div(neg(b),a__p2sin1)`` -> {div, neg, b, a__p2sin1}); the raw operands are the tokens that are raw columns OR
# whose ``base__warp`` prefix is a raw column (the warped-token form the orth-FE / prewarp passes emit, e.g. ``a__p2sin1`` -> base ``a``). Mirrors the token
# recovery in ``_fe_raw_redundancy_drop._TOKEN_SPLIT`` so the fusion's raw-coverage agrees with the downstream raw-redundancy verdict.
_TOKEN_SPLIT = re.compile(r"[^A-Za-z0-9_]+")


def multiple_r_from_gram(g: np.ndarray) -> tuple:
    """``(R_a, R_b, R_pair, R_fused)`` from the centred 4 x 4 Gram matrix of ``[a, b, fused, y]``: the multiple correlations of ``y`` on ``a``, on ``b``, on both and on the fused column.
    The OLS fits with an intercept need only the covariance block; a degenerate column (zero spread) or a non-finite Gram gives 0.0, a singular pair block the best single R.
    """
    g = np.asarray(g, dtype=np.float64)  # Intentional float64: 4 x 4 block solve
    d = np.sqrt(np.maximum(np.diag(g), 0.0))
    if not all_finite(g) or d[3] <= 1e-12:
        return 0.0, 0.0, 0.0, 0.0

    def single(i: int) -> float:
        """Correlation of column ``i`` with ``y`` (0.0 for a constant column)."""
        return abs(g[i, 3]) / (d[i] * d[3]) if d[i] > 1e-12 else 0.0

    r_pair = 0.0
    if d[0] > 1e-12 and d[1] > 1e-12:
        try:
            beta = np.linalg.solve(g[:2, :2], g[:2, 3])
            r_pair = float(np.sqrt(min(max(float(beta @ g[:2, 3]) / (d[3] ** 2), 0.0), 1.0)))
        except np.linalg.LinAlgError:
            r_pair = max(single(0), single(1))
    return single(0), single(1), r_pair, single(2)


def _pair_multiple_r(a: np.ndarray, b: np.ndarray, fused: np.ndarray, y: np.ndarray) -> tuple:
    """Host form of the four separability fits at once (``multiple_r_from_gram`` of one centred Gram matrix); non-finite values are zeroed as in ``_multiple_r``."""
    m = stack_columns([np.ravel(a), np.ravel(b), np.ravel(fused), np.ravel(y)]).astype(_crit_np_dtype(), copy=False)
    m = np.nan_to_num(m, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    if m.shape[0] < 3:
        return 0.0, 0.0, 0.0, 0.0
    m = m - m.mean(axis=0, keepdims=True)
    return multiple_r_from_gram(m.T @ m)


def _bare_tokens(name: str, raw_name_set: set) -> set:
    """Raw-column operands referenced by an engineered (or raw) name - including warped ``base__suffix`` tokens mapped back to their raw base."""
    out: set = set()
    if name in raw_name_set:
        out.add(name)
    for t in _TOKEN_SPLIT.split(name or ""):
        if not t:
            continue
        if t in raw_name_set:
            out.add(t)
        elif "__" in t and t.split("__", 1)[0] in raw_name_set:
            out.add(t.split("__", 1)[0])
    return out


def _fusion_auto_device(n_rows: int) -> bool:
    """AUTO / STRICT fit engaged the GPU strategies and the tuned host-or-device choice (``fe_additive_fusion_backend``) picks the device for ``n_rows`` rows."""
    try:
        from ._fe_gpu_strict import fe_gpu_strict_enabled, fe_gpu_strict_forced
        from ._fe_additive_fusion_ktc import fusion_use_device

        if not fe_gpu_strict_enabled():
            return False
        return True if fe_gpu_strict_forced() else bool(fusion_use_device(n_rows))
    except Exception as e:  # nosec B110 - optional dependency import guard
        log_throttle(logger, "fe_additive_fusion.auto_device_probe", logging.WARNING, "additive-fusion auto device probe failed (%s: %s); the host proposal runs", type(e).__name__, e)
        return False


def _try_gpu_resident_fusions(
    self: Any, engineered_recipes: dict, engineered_continuous: dict, newly_engineered_names: list, raw_name_set: set, cols: list,
    classes_y: np.ndarray, X: Any, nbins: int, seed: int, verbose: int,
) -> Optional[tuple]:
    """Run the GPU-resident twin when the strict-resident flag is on; ``None`` when it is off, unavailable or hit a genuine device fault (CPU path then runs)."""
    # GPU-RESIDENT dispatch (residency contract, not a wall win): under the resident flag (MLFRAME_FE_GPU_STRICT + MLFRAME_FE_GPU_STRICT_RESIDENT) keep the
    # candidate-half values + the target resident on the device and run the per-candidate binning, relevance MIs, and each fused-pair sum/bin/MI/ OLS-R resident.
    # Selection-equivalent to (NOT byte-identical) this CPU path. Any cupy/device/import error falls through to the CPU body below, so the default (flag-off) path is
    # byte-identical and a GPU fault never breaks a fit. This twin is EXPECTED slower on the small-n / sequential-pair-scan HW - a PASS by the contract.
    try:
        from ._gpu_strict_fe._entry import fe_gpu_strict_resident_enabled as _fusion_resident_flag_on
    except ImportError:
        _fusion_resident_flag_on = None  # type: ignore[assignment]
    if _fusion_resident_flag_on is not None and (_fusion_resident_flag_on() or _fusion_auto_device(len(classes_y))):
        # Import stays broad-guarded (cupy/twin may be absent); the CALL is narrowed to genuine device/linalg faults so a real twin logic/shape bug
        # (ValueError/KeyError/IndexError) propagates to tests instead of silently degrading to CPU as a "device fallback".
        try:
            from ._fe_additive_fusion_gpu_resident import propose_additive_fusions_gpu
            _twin_ready = True
        except ImportError:
            _twin_ready = False
        if _twin_ready:
            _dev_errs: list = []
            try:
                _dev_errs.append(np.linalg.LinAlgError)
                import cupy as _cp
                _dev_errs.append(_cp.cuda.runtime.CUDARuntimeError)
                _dev_errs.append(_cp.cuda.memory.OutOfMemoryError)
                # FIX4: cuSOLVER/cuBLAS faults from cp.linalg.solve/lstsq subclass plain RuntimeError, NOT CUDARuntimeError -> omitting them would crash instead of falling back.
                # getattr so an absent symbol can't break the tuple builder.
                from cupy_backends.cuda.libs import cusolver as _cusolver
                _dev_errs.append(getattr(_cusolver, "CUSOLVERError", None))
                from cupy_backends.cuda.libs import cublas as _cublas
                _dev_errs.append(getattr(_cublas, "CUBLASError", None))
            except Exception as e:  # nosec B110 - optional dependency import guard
                logger.debug("cusolver/cublas error-type import probe failed: %s", e)
            _dev_errs = [e for e in _dev_errs if isinstance(e, type) and issubclass(e, BaseException)]
            try:
                return propose_additive_fusions_gpu(
                    self,
                    engineered_recipes=engineered_recipes,
                    engineered_continuous=engineered_continuous,
                    newly_engineered_names=newly_engineered_names,
                    raw_name_set=raw_name_set,
                    cols=cols,
                    classes_y=classes_y,
                    X=X,
                    nbins=nbins,
                    seed=seed,
                    verbose=verbose,
                )
            except tuple(_dev_errs) as exc:  # genuine cupy/device/linalg fault -> CPU path (byte-identical default); logic bugs propagate
                log_throttle(
                    logger, "fe_additive_fusion.gpu_resident_fault", logging.WARNING, "additive-fusion GPU-resident proposal failed (%s: %s); the host proposal runs", type(exc).__name__, exc
                )
    return None


def _collect_relevant_halves(
    newly_engineered_names: list, engineered_recipes: dict, engineered_continuous: dict, n_rows: int, raw_name_set: set, nbins: int,
    y_dense: np.ndarray, seed: int,
) -> list:
    """Candidate additive halves: engineered features with a recipe and continuous values whose relevance MI clears their permutation floor."""
    from ._mi_greedy_cmi_fe import _cmi_from_binned
    from ._mi_greedy_cmi_fe_steps import _cmi_candidates_on_device
    from ._fe_cmi_redundancy_gate import _conditional_perm_null

    # Candidate halves: engineered features just admitted that have BOTH a replayable recipe AND continuous values on hand (the fused operand is built on continuous
    # values, exactly as the nested-parent replay reconstructs them at transform time).
    halves: list[dict] = []
    # Pre-pass: collect the candidate halves (cheap host filters + binning), then score their RELEVANCE MI in ONE batched_cmi_gpu workload (y_dense fixed, marginal)
    # instead of a per-half _cmi_from_binned. Same MM plug-in marginal MI -> selection-equivalent; the per-half permutation floor is unchanged.
    _pre: list[tuple] = []
    _collect_engineered_candidates(newly_engineered_names, engineered_recipes, engineered_continuous, n_rows, raw_name_set, nbins, _pre)
    _mis = None
    try:
        if _cmi_candidates_on_device(n=int(n_rows), p=len(_pre)) and len(_pre) > 1:
            from ._binned_numeric_agg_batches import _free_device_bytes, _free_host_bytes, rows_per_batch
            from ._fe_batched_mi import batched_cmi_gpu

            # The MI of a half does not depend on the others, so the (n, H) code matrix is scored in column blocks that fit the free memory (one block when it all fits).
            _width = rows_per_batch(int(n_rows), 8, _free_host_bytes(), _free_device_bytes(int(n_rows)))
            _parts = []
            for _start in range(0, len(_pre), _width):
                _chunk = _pre[_start : _start + _width]
                _Xh = np.empty((int(n_rows), len(_chunk)), dtype=np.int64)
                for _j, _t in enumerate(_chunk):
                    _Xh[:, _j] = _t[4]
                _parts.append(np.asarray(batched_cmi_gpu(_Xh, y_dense, None), dtype=np.float64))  # Intentional float64: MI statistic output compared at full precision
            _mis = np.concatenate(_parts)
    except Exception as e:
        logger.warning("batched_cmi_gpu failed, falling back to the per-candidate CPU path: %s", e)
        _mis = None
    for _j, (nm, rec, vals, toks, vb) in enumerate(_pre):
        mi = float(_mis[_j]) if _mis is not None else float(_cmi_from_binned(vb, y_dense, None))
        floor, _ = _conditional_perm_null(vb, y_dense, None, seed=seed)
        if mi <= floor:
            continue  # not relevant - never a fusion half
        halves.append({"name": nm, "recipe": rec, "vals": vals, "tokens": toks, "mi": mi, "floor": float(floor), "binned": vb})
    return halves


def _half_scale(half: dict) -> float:
    """The standard deviation of a half's continuous values: the divisor that puts it on the unit scale of the compound (1.0 for a constant or non-finite half)."""
    sd = float(np.nanstd(np.asarray(half["vals"], dtype=np.float64)))  # Intentional float64: a scale statistic, read once per half
    return sd if np.isfinite(sd) and sd > 0.0 else 1.0


def least_squares_half_weights(va: np.ndarray, vb: np.ndarray, y: "np.ndarray | None") -> "tuple[float, float] | None":
    """Divisors ``(1 / |w_a|, 1 / |w_b|)`` that put two halves on the scale of their least-squares fit to the continuous target ``y`` (``y ~ w_a * a + w_b * b + c``), so the weighted sum of the halves is the linear prediction of ``y``
    up to its sign alignment; ``None`` when the target is not usable or a weight is zero or not finite.

    The halves of a compound sit on very different scales when one has heavy tails (``a**2 / b`` against ``log(c) * sin(d)``); a sum in units of each half's standard deviation then gives the heavy half a tiny
    share and the compound is a poor linear predictor of ``y`` (correlation 0.72 against 0.99993 for the true sum on the heavy-tailed F2 profile)."""
    n = int(va.shape[0])
    if y is None:
        return None
    y = np.asarray(y).ravel()
    if y.shape[0] != n or n < 8:
        return None
    # Intentional float64: a two-column least-squares fit read once per pair
    design = np.column_stack([np.asarray(va, dtype=np.float64), np.asarray(vb, dtype=np.float64), np.ones(n)])
    target = np.asarray(y, dtype=np.float64)  # Intentional float64: the least-squares target
    if not (all_finite(design) and all_finite(target)):
        return None
    w = np.linalg.lstsq(design, target, rcond=None)[0][:2]
    if not all_finite(w) or np.any(np.abs(w) < 1e-12):
        return None
    return float(1.0 / abs(w[0])), float(1.0 / abs(w[1]))


def _evaluate_fusion_pair(self: Any, ha: dict, hb: dict, y_dense: np.ndarray, nbins: int, n_rows: int, _floor_margin: float) -> Optional[tuple]:
    """``(binary, values, binned, mi, weights)`` of an admitted pair, or ``None``.

    The compound is first tested as the plain sum of the halves, the form every fusion has always used. Only when that sum is
    refused and the halves sit on different scales is the sum of the halves divided by their scales tried (see
    :func:`_half_scale`); ``weights`` records which of the two was admitted, ``(1.0, 1.0)`` for the plain sum."""
    plain = _evaluate_fusion_pair_weighted(self, ha, hb, y_dense, nbins, n_rows, _floor_margin, (1.0, 1.0))
    if plain is not None:
        return (*plain, (1.0, 1.0))
    fitted = least_squares_half_weights(ha["vals"], hb["vals"], getattr(self, "_fe_prewarp_y_continuous_", None))
    weights = fitted if fitted is not None else (_half_scale(ha), _half_scale(hb))
    if weights == (1.0, 1.0):
        return None
    scaled = _evaluate_fusion_pair_weighted(self, ha, hb, y_dense, nbins, n_rows, _floor_margin, weights)
    return None if scaled is None else (*scaled, weights)


def _evaluate_fusion_pair_weighted(self: Any, ha: dict, hb: dict, y_dense: np.ndarray, nbins: int, n_rows: int, _floor_margin: float, weights: tuple) -> Optional[tuple]:
    """Pick the sign alignment (``add`` / ``sub``) of two disjoint halves and test additive separability; ``(binary, values, binned, mi)`` or ``None``.

    ``weights`` divides each half before the sum: ``(1.0, 1.0)`` is the plain sum."""
    from ._fe_mi_contract import quantize_mi_tiebreak
    from ._mi_greedy_cmi_fe import _cmi_from_binned, _quantile_bin

    # SIGN-AWARE ALIGNMENT. The a/b (and c/d) pair search picks each half by SIGN-INVARIANT MI, so a half can arrive sign-flipped - e.g. ``div(sqr(a),neg(b))`` =
    # -a**2/b won the a/b pair although the target carries +a**2/b. A blind ``ha + hb`` is then DESTRUCTIVE toward y: on F2
    # ``add(-a**2/b, log(c)sin(d))`` measures |corr(.,y)|=0.03 (garbage) while ``sub`` = -(a**2/b +
    # log(c)sin(d)) = -y measures 0.998. The destructive sum still clears the binned-MI/OLS gate and gets selected, then the retention pass correctly re-attaches the
    # real halves to fix the sign -> the single-step fragmentation regression. Build BOTH the ``add`` and ``sub`` alignment, bin each, and keep the one whose binned
    # MI with y is higher - the SUM's alignment is NOT sign-invariant even though each half's marginal MI is. Prefer ``add`` unless ``sub`` beats it by more than the
    # stronger half's marginal-permutation floor (the SAME chance-fluctuation scale the admission razor uses below), so a pair already best-aligned as ``add`` stays
    # byte-identical (no spurious binned-MI-noise flips). OLS multiple-R is NOT usable to pick the sign - it fits FREE per-column coefficients, so ``R(ha,hb) ==
    # R(ha,-hb)`` exactly (same column space); it gates admission only, never the sign.
    _strong = ha if ha["mi"] >= hb["mi"] else hb
    _sa, _sb = weights
    _fv_add = np.nan_to_num(ha["vals"] / _sa + hb["vals"] / _sb, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    _fv_sub = np.nan_to_num(ha["vals"] / _sa - hb["vals"] / _sb, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    _fvb_add = _quantile_bin(_fv_add, nbins=int(nbins))
    _fvb_sub = _quantile_bin(_fv_sub, nbins=int(nbins))
    # kx=nbins: codes are nbins-binned -> [0, nbins-1], a safe upper bound that skips int(dx.max()).
    # Snapped to the shared MI grid: the CPU and GPU MIs differ in the last bits, and a comparison that sits within that noise must not decide the sign differently per backend.
    _mi_add = quantize_mi_tiebreak(float(_cmi_from_binned(_fvb_add, y_dense, None, kx=int(nbins))))
    _mi_sub = quantize_mi_tiebreak(float(_cmi_from_binned(_fvb_sub, y_dense, None, kx=int(nbins))))
    if _mi_sub > _mi_add + _floor_margin * _strong["floor"]:
        _binary, fused_vals, fvb, fused_mi = "sub", _fv_sub, _fvb_sub, _mi_sub
    else:
        _binary, fused_vals, fvb, fused_mi = "add", _fv_add, _fvb_add, _mi_add
    # GENUINE ADDITIVE SEPARABILITY: the chosen-alignment fused feature must carry strictly MORE target information than the STRONGER half by more than that half's
    # marginal-perm floor (a chance-fluctuation scale). Two unrelated features whose combination has no genuine joint uplift (fused_mi ~= the stronger half +/- noise)
    # are NOT fused.
    _binned_mi_passes = quantize_mi_tiebreak(fused_mi) > quantize_mi_tiebreak(_strong["mi"] + _floor_margin * _strong["floor"])
    # OLS LINEAR-USABILITY SEPARABILITY (default-ON, ALONGSIDE the binned-MI gate). Under variance imbalance the coarse binned-MI WRONGLY rejects a genuine fusion:
    # the dominant half saturates most bins, so the fused binned-MI barely exceeds the strong half's even though the second additive term materially improves the
    # compound's LINEAR usability for the downstream model (measured on F2 scaled_1_5:
    # fused binned-MI 0.67 < strong-half 1.06, yet 2-half OLS multiple-R 0.998 > strong half's 0.976). Admit the fusion if EITHER the binned-MI margin OR the OLS-R
    # separability passes. The OLS-R path fits ``y ~ [half_a, half_b] + intercept`` and compares its multiple-R to the best SINGLE-half R (y ~ one half alone); the
    # second half must lift R by a small but real margin (chance-fluctuation scale ~ 1/sqrt(n)), so two unrelated halves whose join adds no linear usability are NOT
    # fused. OLS is scale/sign-invariant, so it is robust to the operand-distribution imbalance the binned-MI path is not. The separability R is the linear usability
    # of the compound, so it is read against the CONTINUOUS target when the fit has one (the class codes are ranks: the Pearson correlation of a heavy-tailed value
    # with a rank code says little about what a linear head gets from it, and the exact sum of the halves of ``a**2/b + log(c)*sin(d)`` was refused as "losing a
    # half's signal" on the heavy-tailed F2 profile).
    _y_linear = getattr(self, "_fe_prewarp_y_continuous_", None)
    _yc = np.asarray(_y_linear).ravel().astype(_crit_np_dtype()) if _y_linear is not None and size_of(_y_linear) == y_dense.size else y_dense.astype(_crit_np_dtype())
    _r_a, _r_b, _r_fused, _r_fused_single = _pair_multiple_r(ha["vals"], hb["vals"], fused_vals, _yc)
    _r_best_single = max(_r_a, _r_b)
    # The 2-half fit must beat the best single half by more than a chance-fluctuation margin (~ 1/sqrt(n), the SE scale of a correlation). A genuine second additive
    # term clears it; a noise half does not move multiple-R.
    _r_margin = float(getattr(self, "fe_additive_fusion_ols_r_margin_sd", 2.0)) / max(np.sqrt(float(n_rows)), 1.0)
    _ols_passes = (not _binned_mi_passes) and _r_fused > _r_best_single + _r_margin
    # The separability tests above are scale-free (OLS fits a coefficient per half, the binned MI ranks), but the compound is the UNWEIGHTED sum of the halves. When one half is on a much
    # smaller scale than the other the sum is the large half alone, and the second term the tests credited is lost to a linear model (F2: ``add(mul(c, d), esc(a,b))`` correlated 0.999 with
    # the c,d term and 0.004 with the a**2/b term, held-out linear R^2 0.949 instead of 0.996). The compound must keep the linear usability of the pair it replaces.
    # When the second half adds real linear signal to the pair (the OLS test above), the compound must show that gain itself: it has to beat the stronger half alone by the same chance margin.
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
    return _binary, fused_vals, fvb, fused_mi


def _build_fusion_recipe(self: Any, ha: dict, hb: dict, _binary: str, fused_vals: np.ndarray, existing_names: set, weights: tuple = (1.0, 1.0)) -> tuple:
    """Unique name and ``unary_binary`` recipe (with nested parents) of the fused ``add`` / ``sub`` compound; returns ``(name, recipe)``."""
    from .engineered_recipes import build_unary_binary_recipe

    # Build the fused recipe via the EXISTING unary_binary + nested-parent machinery. The display name and the recipe ``binary_name`` both record the CHOSEN alignment
    # (``add``/``sub``); ``sub`` replays byte-exactly through the identical field-driven machinery (binary_funcs[binary_name]).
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
        # The replay divides each half by the scale it had at fit time, so the compound keeps the normalisation it was tested with.
        fuse_scales=None if tuple(weights) == (1.0, 1.0) else (float(weights[0]), float(weights[1])),
    )
    return name, recipe


def is_escalation_name(name: Any) -> bool:
    """Whether ``name`` is a column of the auto-escalation (its names start with ``esc_`` or carry one of its basis tags)."""
    text = str(name)
    return text.startswith("esc_") or "esc_poly_" in text or "esc_fourier_" in text or "esc_chirp_" in text


def _propose_additive_fusions_unchecked(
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
    """Propose ``add(half_a, half_b)`` fusions of disjoint, additively-separable engineered halves.

    Returns ``(admitted, subsumed_names)`` where ``admitted`` is a list of ``{"name", "values", "recipe"}`` dicts (each a fused compound to materialise exactly like
    an escalation survivor) and ``subsumed_names`` is the set of fragment engineered names the caller must drop from ``selected_vars`` / ``engineered_recipes``
    (they are now carried by the fused compound). Pure / no live state captured (picklable fit).
    """
    if not bool(getattr(self, "fe_escalation_feedforward_enable", False)):
        # the escalation's columns are terminal (fused into a sum they would drop the clean columns beside them: the pair stage keeps them out of its pool the same way)
        newly_engineered_names = [nm for nm in newly_engineered_names if not is_escalation_name(nm)]
    _gpu_result = _try_gpu_resident_fusions(
        self, engineered_recipes, engineered_continuous, newly_engineered_names, raw_name_set, cols, classes_y, X, nbins, seed, verbose,
    )
    if _gpu_result is not None:
        return _gpu_result

    if not engineered_recipes or not newly_engineered_names:
        return [], set(), set()

    # Additive-separability margin multiple (getattr keeps the signature stable). The fused ``add`` MI must exceed the STRONGER half by MORE than this multiple of
    # that half's marginal-permutation floor - a chance-fluctuation scale, so an unrelated pair whose sum carries no genuine joint uplift (fused MI ~= the stronger
    # half +/- noise) is NOT fused, while a genuine second additive term (the weak half DOES lift the joint MI above the chance scale) is. This separates real
    # additive separability from a spurious sum far more robustly than a flat MI-ratio bar - the weak half's contribution to the COARSELY-BINNED joint MI is small in
    # absolute terms (the dominant half saturates most bins) yet still well above the per-half chance floor.
    _floor_margin = float(getattr(self, "fe_additive_fusion_floor_margin", 1.0))
    _max_fusions = int(getattr(self, "fe_additive_fusion_max", 4))

    # y codes (dense int) the MI primitives score against. A continuous float target is quantile-binned, never int-truncated (astype(int64) would collapse 0.7->0 and
    # densifying continuous y explodes it to ~n singleton classes) - see _y_encoding.encode_y_for_classif_mi.
    from ._y_encoding import encode_y_for_classif_mi

    y_dense = encode_y_for_classif_mi(classes_y)
    n_rows = y_dense.shape[0]

    halves = _collect_relevant_halves(newly_engineered_names, engineered_recipes, engineered_continuous, n_rows, raw_name_set, nbins, y_dense, seed)

    if len(halves) < 2:
        return [], set(), set()

    # Strongest half first so the most-informative disjoint pair is fused before the cap.
    halves.sort(key=lambda h: h["mi"], reverse=True)

    admitted: list[dict] = []
    subsumed: set = set()
    subsumed_raws: set = set()
    # A recurring raw operand (shared across multiple admitted fusions) would otherwise be
    # re-extracted and re-quantile-binned once per fusion below; cache by raw column name.
    _raw_bin_cache: dict[str, np.ndarray] = {}
    used: set = set()  # half names already consumed by an admitted fusion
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
            # DISJOINT raw-token sets - the two halves cover DIFFERENT signal groups.
            if ha["tokens"] & hb["tokens"]:
                continue
            _fusion = _evaluate_fusion_pair(self, ha, hb, y_dense, nbins, n_rows, _floor_margin)
            if _fusion is None:
                continue
            _binary, fused_vals, fvb, fused_mi, _weights = _fusion
            name, recipe = _build_fusion_recipe(self, ha, hb, _binary, fused_vals, existing_names, _weights)
            admitted.append({"name": name, "values": fused_vals, "recipe": recipe, "mi": fused_mi})
            existing_names.add(name)
            # The two fragments are now subsumed by the fused compound (it carries BOTH additive terms): drop them from selection / the recipe dict.
            subsumed.add(ha["name"])
            subsumed.add(hb["name"])
            used.add(ha["name"])
            used.add(hb["name"])
            # RAW-OPERAND SUBSUMPTION. A raw operand of either half that the fused compound now FULLY captures must drop too - otherwise it lingers as a redundant
            # single-group fragment (raw ``a`` beside ``add(a**2/b, log(c)sin(d))``).
            # Reuse the production keep-probe (``raw_retains_signal_given_genuine_children``):
            # condition the raw on the fused compound's bin; if it retains NO significant independent residual, it is subsumed -> drop. A raw that carries a genuine PRIVATE
            # term the compound does not span keeps its residual and is KEPT. This is the same n-invariant verdict the post-fit raw-redundancy sweep applies, realised here
            # (the sweep is gated on ``redundancy_policy='drop'``, but a fused-compound's operand is unconditionally redundant once the compound replaces the fragments).
            _y_cont_for_tail = getattr(self, "_fe_prewarp_y_continuous_", None)
            _subsumed_raw_operand_check(self, ha, hb, subsumed_raws, X, _raw_bin_cache, n_rows, nbins, y_dense, fvb, seed, _y_cont_for_tail, fused_vals)
            if verbose:
                logger.info(
                    "MRMR FE additive-fusion: fused %r (mi=%.4f) + %r (mi=%.4f) -> %r "
                    "(mi=%.4f, margin x%.2f); dropping the two subsumed fragments.",
                    ha["name"], ha["mi"], hb["name"], hb["mi"], name, fused_mi, _floor_margin,
                )
            break  # ha consumed; move to the next un-used half

    return admitted, subsumed, subsumed_raws


#: Relative slack of the out-of-fold check: the fused sum is kept unless its summed MAE exceeds the separate halves' by more than this share.
FUSION_OOF_TOLERANCE = 0.01
_FUSION_OOF_MAX_ROWS = 30_000


def fusion_oof_gate_enabled() -> bool:
    """Whether a fused sum must not worsen the out-of-fold error against its two halves (default on, owner decision 2026-12-02; ``MLFRAME_FE_FUSION_OOF_GATE=0`` turns it off)."""
    import os

    return os.environ.get("MLFRAME_FE_FUSION_OOF_GATE", "1").strip().lower() not in ("0", "false", "off", "no")


def oof_mae_sum(features: np.ndarray, y: np.ndarray, seed: int = 0) -> float:
    """Five-fold out-of-fold MAE of a ridge regression plus that of a 15-nearest-neighbour regression on standardised ``features`` (n, k): a linear and a local judge, the
    pair the owner chose the NT_F2 contract with."""
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold
    from sklearn.neighbors import KNeighborsRegressor

    X = np.asarray(features, dtype=np.float64)  # Intentional float64: regression design of the out-of-fold check
    X = (X - X.mean(axis=0)) / np.where(X.std(axis=0) > 0, X.std(axis=0), 1.0)
    y = np.asarray(y, dtype=np.float64).ravel()  # Intentional float64: regression target
    total = 0.0
    for model in (Ridge(alpha=1.0), KNeighborsRegressor(n_neighbors=15)):
        err = 0.0
        for train, test in KFold(5, shuffle=True, random_state=int(seed)).split(X):
            model.fit(X[train], y[train])
            err += float(np.abs(model.predict(X[test]) - y[test]).sum())
        total += err / y.size
    return total


def _fusion_keeps(fused: np.ndarray, half_a: np.ndarray, half_b: np.ndarray, y: np.ndarray, seed: int) -> bool:
    """Whether the fused column is not worse out of fold than its two halves as separate columns (within ``FUSION_OOF_TOLERANCE``)."""
    n = int(np.shape(y)[0])
    if not (int(np.prod(np.shape(fused))) == int(np.prod(np.shape(half_a))) == int(np.prod(np.shape(half_b))) == n):  # shapes only: no copy of a lazy column
        return True  # columns of another row set (a subsample decision): no check
    rows = np.arange(n) if n <= _FUSION_OOF_MAX_ROWS else np.sort(np.random.default_rng(seed).choice(n, _FUSION_OOF_MAX_ROWS, replace=False))
    f, a, b, t = (np.asarray(v, dtype=np.float64).ravel()[rows] for v in (fused, half_a, half_b, y))  # Intentional float64: regression check
    finite = np.isfinite(f) & np.isfinite(a) & np.isfinite(b) & np.isfinite(t)
    if finite.sum() < 50:
        return True
    fused_err = oof_mae_sum(f[finite, None], t[finite], seed)
    split_err = oof_mae_sum(np.column_stack([a[finite], b[finite]]), t[finite], seed)
    return fused_err <= split_err * (1.0 + FUSION_OOF_TOLERANCE)


def propose_additive_fusions(self, **kwargs) -> tuple:
    """:func:`_propose_additive_fusions_unchecked`, and with ``MLFRAME_FE_FUSION_OOF_GATE=1`` on a continuous target each fused sum is kept only when it does not worsen the
    out-of-fold error of a ridge plus a nearest-neighbour regression against its two halves as separate columns; a refused fusion leaves its halves selected."""
    admitted, subsumed, subsumed_raws = _propose_additive_fusions_unchecked(self, **kwargs)
    y_cont = getattr(self, "_fe_prewarp_y_continuous_", None)
    if not admitted or not fusion_oof_gate_enabled() or y_cont is None:
        return admitted, subsumed, subsumed_raws
    continuous = kwargs.get("engineered_continuous") or {}
    kept, released = [], set()
    for fusion in admitted:
        recipe = fusion.get("recipe")
        pa, pb = getattr(recipe, "nested_parent_a", None), getattr(recipe, "nested_parent_b", None)
        va = continuous.get(getattr(pa, "name", None))
        vb = continuous.get(getattr(pb, "name", None))
        try:
            keep = True if (va is None or vb is None) else _fusion_keeps(fusion["values"], va, vb, y_cont, int(kwargs.get("seed", 0)))
        except Exception as exc:  # the check is advisory: a failure keeps the fusion as before
            log_throttle(logger, "fusion_oof_gate_failed", logging.WARNING, "additive fusion: the out-of-fold check failed (%s: %s); the fusion is kept", type(exc).__name__, exc)
            keep = True
        if keep:
            kept.append(fusion)
        else:
            released |= {getattr(pa, "name", None), getattr(pb, "name", None)}
            if kwargs.get("verbose"):
                logger.info("MRMR FE additive-fusion: %r refused by the out-of-fold check (the separate halves predict better)", fusion.get("name"))
    if not released:
        return admitted, subsumed, subsumed_raws
    released.discard(None)
    if not kept:
        return [], set(), set()  # every fusion refused: no half and no raw operand is subsumed
    # the raw operands a refused fusion would have subsumed are not attributed per fusion: none is dropped when any fusion is refused (they stay selectable)
    return kept, subsumed - released, set()


def _collect_engineered_candidates(newly_engineered_names, engineered_recipes, engineered_continuous, n_rows, raw_name_set, nbins, _pre):
    """Collect the newly engineered columns with their recipes and values."""
    from mlframe.feature_selection.filters._mi_greedy_cmi_fe import _quantile_bin

    from mlframe.feature_selection.filters._lazy_host_codes import prefetch_host

    prefetch_host([engineered_continuous.get(nm) for nm in newly_engineered_names], _crit_np_dtype())  # the lazy candidate columns the loop reads, in one transfer
    for nm in newly_engineered_names:
        rec = engineered_recipes.get(nm)
        vals = engineered_continuous.get(nm)
        if rec is None or vals is None:
            continue
        vals = np.asarray(vals, dtype=_crit_np_dtype()).ravel()
        if vals.shape[0] != n_rows:
            continue
        toks = _bare_tokens(nm, raw_name_set)
        if not toks:
            continue
        vb = _quantile_bin(vals, nbins=int(nbins))
        _pre.append((nm, rec, vals, toks, vb))


def _subsumed_raw_operand_check(self, ha, hb, subsumed_raws, X, _raw_bin_cache, n_rows, nbins, y_dense, fvb, seed, _y_cont_for_tail, fused_vals):
    """Check each candidate fusion operand against the raw columns the selection already subsumes."""
    from mlframe.feature_selection.filters._mi_greedy_cmi_fe import _quantile_bin
    from mlframe.feature_selection.filters._fe_raw_redundancy_drop import raw_retains_signal_given_genuine_children
    from mlframe.feature_selection.filters._fe_raw_redundancy_anchors import _is_numeric_column
    from mlframe.feature_selection.filters._fe_raw_redundancy_helpers import raw_is_tail_concentrated_subsumed

    for _rn in ha["tokens"] | hb["tokens"]:
        if _rn in subsumed_raws:
            continue
        _rv = None
        try:
            if hasattr(X, "columns") and _rn in getattr(X, "columns", []):
                # a categorical operand has no values to fuse or bin by quantile: it is skipped, as the failed float cast skipped it (with a warning per fit)
                if _is_numeric_column(X[_rn]):
                    _rv = np.asarray(X[_rn], dtype=_crit_np_dtype()).ravel()
        except Exception as e:
            log_throttle(logger, "fe_additive_fusion.hot_loop_warning", logging.WARNING, "reading raw column %r for the fusion residual failed: %s", _rn, e)
            _rv = None
        _rvb = _raw_bin_cache.get(_rn)
        if _rvb is None:
            if _rv is None or _rv.shape[0] != n_rows:
                continue
            _rvb = _quantile_bin(np.nan_to_num(_rv, nan=0.0, posinf=0.0, neginf=0.0), nbins=int(nbins))
            _raw_bin_cache[_rn] = _rvb
        _retains = raw_retains_signal_given_genuine_children(
            raw_bin=_rvb, y_bin=y_dense, genuine_child_bins=[fvb], seed=seed,
        )
        # TAIL-CONCENTRATION OVERRIDE. Same signature as the post-fit ``drop_redundant_raw_operands`` sweep (``_fe_raw_redundancy_drop.py``): under heavy outliers a
        # fused-away operand's RANK association with y can collapse in the bulk while its
        # LINEAR |corr| stays high, so the binned-CMI keep-probe above sees phantom private residual
        # and wrongly KEEPS it even though the fused compound continuously subsumes it. This is the ONLY site that decides subsumption for a raw fused away AT FE-step
        # time (the raw is re-attached as an operand of the surviving compound before the post-fit sweep ever runs, so that sweep's own tail-concentration leg never gets
        # a chance to see it) - so the override must live here too, not just downstream.
        if _retains and _y_cont_for_tail is not None and _rv is not None and _rv.shape[0] == n_rows:
            _tail_min_corr = float(getattr(self, "fe_raw_tail_subsume_min_corr", 0.85))
            _tail_rank_frac = float(getattr(self, "fe_pair_usability_admission_rank_frac", 0.7))
            if raw_is_tail_concentrated_subsumed(
                _rv, _y_cont_for_tail, [fused_vals], min_corr=_tail_min_corr, rank_frac=_tail_rank_frac,
            ):
                _retains = False
        if not _retains:
            subsumed_raws.add(_rn)
