"""GPU-resident replay for ``unary_binary`` engineered recipes (sibling of
``_recipe_unary_binary``).

The CPU ``_apply_unary_binary`` materialises the final engineered column by
applying ``binary(unary_a(X[a]), unary_b(X[b]))`` ELEMENTWISE on the FULL-n host
columns. On the F2 STRICT 300k-1M path this is the dominant FE-replay cost
(~3.4s), and unlike the small sequential FE stages it is embarrassingly parallel
(one large operand, not launch-bound), so a cupy port wins on this card.

``apply_unary_binary_gpu`` uploads the two source columns ONCE, applies the
operator chain with cupy elementwise ops on device, and returns the materialised
column to host (one legitimate bulk D2H - the engineered output). Each operator
is mapped to its EXACT cupy equivalent so the values match the numpy path within
the f32/f64 discipline of the resident path (selection-equivalent on F2).

GATING + FALLBACK: the caller takes this path only when
``fe_gpu_strict_resident_enabled()`` is True. Operands that are nested-engineered
parents, the ``prewarp`` / ``gate_med`` closed-form pseudo-unaries, or any unary
not in the closed-form cupy map are NOT handled here - the function returns
``None`` so the caller falls back to the numpy ``_apply_unary_binary`` (which
also recurses for nested parents). Any cupy failure raises and the caller's
try/except logs debug + falls back. NEVER calls
``cp.get_default_memory_pool().free_all_blocks()``.
"""

from __future__ import annotations

from .._device_power import nan_sign, small_power
from .._twin_launch import threads_for
import logging
from typing import Any, Optional

import numpy as np

from mlframe.utils.log_throttle import log_throttle

from ._recipe_core import EngineeredRecipe
from ._recipe_extract import _extract_column
import threading

logger = logging.getLogger(__name__)

# Closed-form unary names whose cupy form is byte-faithful to the numpy registry
# (``create_unary_transformations``). EXCLUDES the pseudo-unaries (prewarp /
# gate_med, handled closed-form on CPU from fit-time state) and the scipy.special
# / sinc / arc* / hyperbolic-without-cupy families that the resident batch path
# also leaves on host. ``log`` is handled separately (data-dependent shift).
_GPU_UNARY = frozenset(
    {
        "identity",
        "neg",
        "abs",
        "sign",
        "rint",
        "sqr",
        "qubed",
        "reciproc",
        "invsquared",
        "invqubed",
        "cbrt",
        "sqrt",
        "invcbrt",
        "invsqrt",
        "exp",
        "sin",
        "cos",
        "tan",
        "sinh",
        "cosh",
        "tanh",
        "log",
    }
)

# Binary names with an exact cupy elementwise equivalent (mirrors
# ``create_binary_transformations``). ``div`` mirrors ``_safe_div`` exactly.
_GPU_BINARY = frozenset(
    {
        "mul",
        "add",
        "sub",
        "div",
        "max",
        "min",
        "abs_diff",
        "hypot",
        "signed",
        "ratio_abs",
        "pow",
        "logaddexp",
        "heaviside",
        "greater",
        "less",
        "equal",
    }
)

_PREWARP = "prewarp"
_GATE_MED = "gate_med"
_PSEUDO = (_PREWARP, _GATE_MED)


def _vram_f32() -> bool:
    """Match the rest of the resident FE path's dtype discipline (f32 under
    ``MLFRAME_FE_VRAM_F32``, else f64)."""
    try:
        from .._fe_gpu_batch._devices import fe_gpu_f32_enabled

        return bool(fe_gpu_f32_enabled())
    except Exception as e:
        # fallback: a failing flag check keeps the f64 dtype discipline, the default path.
        log_throttle(
            logger, "recipe_vram_f32_check_failed", logging.WARNING, "_vram_f32: fe_gpu_f32_enabled() check failed, staying on the f64 dtype discipline: %s", e
        )
        return False


_GPU_UNARY_CUPY_FN = {
    "abs": "abs",
    "rint": "rint",
    "cbrt": "cbrt",
    "exp": "exp",
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "sinh": "sinh",
    "cosh": "cosh",
    "tanh": "tanh",
}
_GPU_SAFE_POW_EXPONENT = {"reciproc": -1, "invsquared": -2, "invqubed": -3, "invcbrt": -1.0 / 3.0, "invsqrt": -1.0 / 2.0}


def _gpu_unary(cp, name: str, x, recipe: EngineeredRecipe, side: str):
    """Apply one unary operator on device, byte-faithful to the numpy registry.

    Returns the cupy array. ``log`` reproduces the registry ``smart_log`` shift
    (data-dependent ``1e-5 - nanmin``) OR the FROZEN ``log_shift_<side>`` anchor
    when the recipe stored one (BUG2 fit-time freeze), matching the CPU replay."""
    if name == "identity":
        return x
    if name == "neg":
        return -x
    if name == "sqr":
        return small_power(cp, x, 2)
    if name == "qubed":
        return small_power(cp, x, 3)
    if name == "sqrt":
        return cp.sqrt(cp.abs(x))
    if name == "sign":
        return nan_sign(cp, x)
    if name in _GPU_UNARY_CUPY_FN:
        return getattr(cp, _GPU_UNARY_CUPY_FN[name])(x)
    if name in _GPU_SAFE_POW_EXPONENT:
        return _gpu_safe_pow(cp, name, x)
    if name == "log":
        return _gpu_smart_log(cp, x, recipe, side)
    raise ValueError(f"GPU unary missing for {name!r}")


def _gpu_safe_pow(cp, name: str, x):
    """Negative-power unary mirroring the numpy registry's ``_safe_pow`` exactly."""
    # Fixed-ceiling (not fixed-eps) substitution: a fixed eps=1e-9 floor would give eps**-1=1e9 for reciproc but
    # eps**-2=1e18 / eps**-3=1e27 for invsquared/invqubed, well outside the codebase's normal ~1e9 zero-substitution
    # scale and able to dominate a downstream model by many orders of magnitude (see _safe_pow's docstring for the
    # traced regression). The substituted x==0 output is the SAME 1e9 ceiling regardless of exponent; every nonzero
    # x is untouched.
    is_zero = x == 0.0
    safe_x = cp.where(is_zero, cp.asarray(1.0, dtype=x.dtype), x)
    # integer powers by division, the form of the fused batch kernel (and of ``small_power``); fractional ones by ``power``
    if name == "reciproc":
        result = 1.0 / safe_x
    elif name == "invsquared":
        result = 1.0 / (safe_x * safe_x)
    elif name == "invqubed":
        result = 1.0 / (safe_x * safe_x * safe_x)
    else:
        result = cp.power(safe_x, _GPU_SAFE_POW_EXPONENT[name])
    return cp.where(is_zero, cp.asarray(1e9, dtype=x.dtype), result)


def _gpu_smart_log(cp, x, recipe: EngineeredRecipe, side: str):
    """Log replay: the FROZEN fit-time ``log_shift_<side>`` anchor when stored, else ``smart_log`` on the batch."""
    _skey = f"log_shift_{side}"
    if _skey in recipe.extra:
        # FROZEN fit-time anchor (BUG2 FIX): replay log from that exact shift,
        # mirroring ``_apply_unary_binary``'s frozen-anchor branch.
        _shift = float(recipe.extra[_skey])
        return cp.log(x + _shift) if _shift != 0.0 else cp.log(x)
    # ``smart_log``: shift non-positive inputs by ``(1e-5 - nanmin(x))``. Branchless + resident: keep the
    # shift as a device 0-dim scalar (cp.where picks 0 when min>0) instead of a float(x_min) sync - x+0.0
    # is identity, so this is bit-identical to the min>0 -> log(x) branch.
    x_min = cp.nanmin(x)
    # Intentional float64: the replay domain shift must equal the fit-time shift, computed in double
    shift = cp.where(x_min > 0.0, cp.float64(0.0), 1e-5 - x_min)
    return cp.log(x + shift)


_GPU_BINARY_OPS = {
    "mul": lambda cp, a, b: a * b,
    "add": lambda cp, a, b: a + b,
    "sub": lambda cp, a, b: a - b,
    "div": lambda cp, a, b: a / cp.where(b == 0.0, cp.asarray(1e-9, dtype=b.dtype), b),
    "max": lambda cp, a, b: cp.maximum(a, b),
    "min": lambda cp, a, b: cp.minimum(a, b),
    "abs_diff": lambda cp, a, b: cp.abs(a - b),
    "hypot": lambda cp, a, b: cp.hypot(a, b),
    "signed": lambda cp, a, b: nan_sign(cp, a) * cp.abs(b),
    "ratio_abs": lambda cp, a, b: a / (cp.abs(b) + 1.0),
    "pow": lambda cp, a, b: cp.power(a, b),
    "logaddexp": lambda cp, a, b: cp.logaddexp(a, b),
    "heaviside": lambda cp, a, b: cp.heaviside(a, b),
    "greater": lambda cp, a, b: cp.greater(a, b).astype(cp.int64),
    "less": lambda cp, a, b: cp.less(a, b).astype(cp.int64),
    "equal": lambda cp, a, b: cp.equal(a, b).astype(cp.int64),
}


def _gpu_binary(cp, name: str, a, b):
    """Apply one binary operator on device, byte-faithful to the numpy registry."""
    op = _GPU_BINARY_OPS.get(name)
    if op is None:
        raise ValueError(f"GPU binary missing for {name!r}")
    return op(cp, a, b)


def _materialise_recipe_gpu(recipe: EngineeredRecipe, X: Any, cp, dt, col_cache: "dict[str, np.ndarray] | None" = None):
    """RECURSIVELY materialise a ``unary_binary`` recipe ON device, returning a RESIDENT cupy ``(n,)`` array, or
    ``None`` when the recipe (or any nested parent) is not GPU-eligible.

    This is the device twin of the host ``_apply_unary_binary`` recursion (``_nested_continuous`` -> replay the
    parent WITHOUT quantization -> continuous operand). A NESTED-engineered operand is materialised device-born
    by recursing here instead of bailing to CPU - so a compound like ``add(div(sqr(a),b), mul(log(c),d))`` is
    built entirely on device from the resident raw base columns, its intermediate product/ratio operands never
    crossing H2D. A raw operand rides the content-keyed resident-operand cache (uploaded once, shared). The
    pseudo-unaries (prewarp / gate_med) + unmapped unary/binary names still bail (``None``) so the caller keeps
    the exact CPU replay; a nested parent that bails propagates the ``None`` up. Selection-equivalent: the
    device unary/binary kernels mirror the numpy registry op-for-op (see ``_gpu_unary`` / ``_gpu_binary``).

    ``col_cache``: optional dict shared across every recipe replayed in ONE ``transform()`` call (see
    ``apply_recipe``); forwarded to the host-side ``_extract_column`` pull so a hub raw operand referenced by
    several sibling recipes is read from ``X`` at most once, before it rides the (separate) resident-operand
    device cache."""
    if len(recipe.src_names) != 2 or len(recipe.unary_names) != 2:
        return None
    u_a, u_b = recipe.unary_names
    if u_a in _PSEUDO or u_b in _PSEUDO:
        return None
    if u_a not in _GPU_UNARY or u_b not in _GPU_UNARY:
        return None
    if recipe.binary_name not in _GPU_BINARY:
        return None

    from .._fe_resident_operands import resident_operand

    def _operand_gpu(side_name, nested_parent):
        """Resolve one operand of the recipe to a device array: recurse into ``_materialise_recipe_gpu`` (unquantized) for a nested-engineered parent, or pull the raw column from the fit-resident device cache."""
        # Nested-engineered operand: replay the parent WITHOUT quantization ON device (recurse). Raw operand:
        # ride the resident cache (uploaded once per fit, shared across every recipe reusing the column).
        if nested_parent is not None:
            _parent = nested_parent
            if getattr(_parent, "quantization", None) is not None:
                import dataclasses as _dc

                _parent = _dc.replace(_parent, quantization=None)
            return _materialise_recipe_gpu(_parent, X, cp, dt, col_cache=col_cache)
        vals = _extract_column(X, side_name, col_cache=col_cache)
        try:
            return resident_operand(vals, ("recipe_src", side_name), dtype=dt)
        except Exception as e:
            logger.debug("_operand_gpu: resident-operand cache lookup failed for %r, uploading the column directly: %s", side_name, e)
            return cp.asarray(np.ascontiguousarray(vals), dtype=dt)

    name_a, name_b = recipe.src_names
    a_gpu = _operand_gpu(name_a, recipe.extra.get("nested_parent_a"))
    if a_gpu is None:
        return None
    b_gpu = _operand_gpu(name_b, recipe.extra.get("nested_parent_b"))
    if b_gpu is None:
        return None

    ta = _gpu_unary(cp, u_a, a_gpu, recipe, "a")
    tb = _gpu_unary(cp, u_b, b_gpu, recipe, "b")
    out_gpu = _gpu_binary(cp, recipe.binary_name, ta, tb)
    # Match fit-time NaN/Inf scrubbing in check_prospective_fe_pairs + the CPU replay's nan_to_num.
    # cp.where(cp.isfinite(...)) not cp.nan_to_num(nan=0,posinf=0,neginf=0): cupy's nan_to_num runs
    # cupy.isnan() on each scalar fill arg internally, a blocking D2H sync on every call - the where form is
    # elementwise and identical (nan / +-inf -> 0.0, finite unchanged).
    return cp.where(cp.isfinite(out_gpu), out_gpu, cp.asarray(0.0, dtype=out_gpu.dtype))


# unwired-ok: col_cache is a caller-supplied memo shared across calls; only tests inject one
def apply_unary_binary_gpu_resident(recipe: EngineeredRecipe, X: Any, col_cache: "dict[str, np.ndarray] | None" = None) -> Any:
    """GPU-resident replay of a ``unary_binary`` recipe that STAYS on the device: the scrubbed engineered column as a cupy 1-D array, or ``None`` when
    the recipe is not GPU-eligible (same eligibility as :func:`apply_unary_binary_gpu`). For consumers that bin or score the column on the device, so the
    values never take the host round trip."""
    if len(recipe.src_names) != 2 or len(recipe.unary_names) != 2:
        return None

    import cupy as cp

    # Intentional float64: dtype choice, float32 under VRAM pressure and float64 otherwise, as at fit
    dt = cp.float32 if _vram_f32() else cp.float64
    return _materialise_recipe_gpu(recipe, X, cp, dt, col_cache=col_cache)


def _flat_batchable(recipe: EngineeredRecipe) -> bool:
    """Whether a recipe can join the batched replay: two raw operands (no nested-engineered parent), both unaries and the binary in the closed-form device maps."""
    if len(recipe.src_names) != 2 or len(recipe.unary_names) != 2:
        return False
    u_a, u_b = recipe.unary_names
    if u_a in _PSEUDO or u_b in _PSEUDO:
        return False
    if u_a not in _GPU_UNARY or u_b not in _GPU_UNARY or recipe.binary_name not in _GPU_BINARY:
        return False
    return recipe.extra.get("nested_parent_a") is None and recipe.extra.get("nested_parent_b") is None


# literal-set-ok: numbers quoted in this kernel's source: its own measurement note, or a hash constant that must equal the host's
_BATCH_SRC = r"""
typedef {REAL} rb_t;

__device__ __forceinline__ rb_t rb_safe_pow(rb_t x, rb_t e) { return (x == (rb_t)0) ? (rb_t)1e9 : pow(x, e); }

__device__ __forceinline__ rb_t rb_unary(int c, rb_t x, rb_t sh)
{
    const rb_t zero = (rb_t)0, one = (rb_t)1;
    switch (c) {
        case 0: return x;
        case 1: return -x;
        case 2: return fabs(x);
        case 3: return (x > zero) ? one : ((x < zero) ? -one : x);
        case 4: return rint(x);
        case 5: return x * x;
        case 6: return x * x * x;
        case 7: return (x == zero) ? (rb_t)1e9 : one / x;
        case 8: return (x == zero) ? (rb_t)1e9 : one / (x * x);
        case 9: return (x == zero) ? (rb_t)1e9 : one / (x * x * x);
        case 10: return cbrt(x);
        case 11: return sqrt(fabs(x));
        case 12: return rb_safe_pow(x, (rb_t)(-1.0 / 3.0));
        case 13: return rb_safe_pow(x, (rb_t)(-0.5));
        case 14: return exp(x);
        case 15: return sin(x);
        case 16: return cos(x);
        case 17: return tan(x);
        case 18: return sinh(x);
        case 19: return cosh(x);
        case 20: return tanh(x);
        case 21: return log(x + sh);
        default: return (rb_t)nan("");
    }
}

__device__ __forceinline__ rb_t rb_binary(int c, rb_t a, rb_t b)
{
    const rb_t zero = (rb_t)0, one = (rb_t)1;
    switch (c) {
        case 0: return a * b;
        case 1: return a + b;
        case 2: return a - b;
        case 3: return a / ((b == zero) ? (rb_t)1e-9 : b);
        case 4: return (isnan(a) || isnan(b)) ? (rb_t)nan("") : (a > b ? a : b);
        case 5: return (isnan(a) || isnan(b)) ? (rb_t)nan("") : (a < b ? a : b);
        case 6: return fabs(a - b);
        case 7: return hypot(a, b);
        case 8: return ((a > zero) ? one : ((a < zero) ? -one : a)) * fabs(b);
        case 9: return a / (fabs(b) + one);
        case 10: return pow(a, b);
        case 11:
            if (isnan(a) || isnan(b)) return (rb_t)nan("");
            if (a == b) return a + log((rb_t)2);
            return fmax(a, b) + log1p(exp(-fabs(a - b)));
        case 12: return isnan(a) ? a : ((a < zero) ? zero : ((a == zero) ? b : one));
        case 13: return (a > b) ? one : zero;
        case 14: return (a < b) ? one : zero;
        case 15: return (a == b) ? one : zero;
        default: return (rb_t)nan("");
    }
}

// Pass 1: one unary transform per distinct (source column, unary code, log shift): T[u, i] = unary_code_u(ops[usrc_u, i], ushift_u).
extern "C" __global__ void recipe_unary_transform_{REAL}(
        const rb_t* __restrict__ ops, const long long n, const int* __restrict__ usrc, const int* __restrict__ ucode,
        const rb_t* __restrict__ ushift, const long long U, rb_t* __restrict__ T)
{
    const long long u = blockIdx.x;
    const long long i = (long long)blockIdx.y * blockDim.x + threadIdx.x;
    if (u >= U || i >= n) return;
    T[u * n + i] = rb_unary(ucode[u], ops[(long long)usrc[u] * n + i], ushift[u]);
}

// Pass 2: one recipe row per block row: out[r, i] = binary(T[ta[r], i], T[tb[r], i]), non-finite results set to 0.
extern "C" __global__ void recipe_binary_batch_{REAL}(
        const rb_t* __restrict__ T, const long long n, const int* __restrict__ ta, const int* __restrict__ tb,
        const int* __restrict__ bcode, const long long R, rb_t* __restrict__ out)
{
    const long long r = blockIdx.x;
    const long long i = (long long)blockIdx.y * blockDim.x + threadIdx.x;
    if (r >= R || i >= n) return;
    const rb_t v = rb_binary(bcode[r], T[(long long)ta[r] * n + i], T[(long long)tb[r] * n + i]);
    out[r * n + i] = isfinite(v) ? v : (rb_t)0;
}
"""

_UNARY_CODE = {
    name: k
    for k, name in enumerate(
        [
            "identity",
            "neg",
            "abs",
            "sign",
            "rint",
            "sqr",
            "qubed",
            "reciproc",
            "invsquared",
            "invqubed",
            "cbrt",
            "sqrt",
            "invcbrt",
            "invsqrt",
            "exp",
            "sin",
            "cos",
            "tan",
            "sinh",
            "cosh",
            "tanh",
            "log",
        ]
    )
}
_BINARY_CODE = {
    name: k
    for k, name in enumerate(
        ["mul", "add", "sub", "div", "max", "min", "abs_diff", "hypot", "signed", "ratio_abs", "pow", "logaddexp", "heaviside", "greater", "less", "equal"]
    )
}
_LOG_CODE = _UNARY_CODE["log"]
_BATCH_KERNELS: dict = {}
_CACHE_LOCK = threading.RLock()


def _batch_kernels(cp: Any, dt: Any) -> "tuple[Any, Any]":
    """The two fused batch kernels (unary transform, binary combine) for the crit dtype ``dt``, compiled once per type."""
    with _CACHE_LOCK:
        real = "float" if dt == cp.float32 else "double"
        if real not in _BATCH_KERNELS:
            mod = cp.RawModule(code=_BATCH_SRC.replace("{REAL}", real), options=("--std=c++14",))
            _BATCH_KERNELS[real] = (mod.get_function(f"recipe_unary_transform_{real}"), mod.get_function(f"recipe_binary_batch_{real}"))
        return _BATCH_KERNELS[real]  # type: ignore[no-any-return]


# unwired-ok: col_cache is a caller-supplied memo shared across calls; only tests inject one
def apply_unary_binary_gpu_resident_batch(recipes: "dict[str, EngineeredRecipe]", X: Any, col_cache: "dict[str, np.ndarray] | None" = None) -> "dict[str, Any]":
    """Batched resident replay of many ``unary_binary`` recipes -> ``{name: cupy 1-D | None}`` (None where the recipe is not batchable).

    The distinct raw columns are stacked once and uploaded as one resident operand. Each distinct (source column, unary code, log shift) is
    transformed once (pass 1), and every batchable recipe is one row of the output combining two of those transforms (pass 2). The log shifts
    are resolved on the device: a stored ``log_shift_<side>`` anchor, else the ``smart_log`` shift of that column (``nanmin`` taken once per
    distinct column)."""
    out: dict = {name: None for name in recipes}
    todo = {name: r for name, r in recipes.items() if _flat_batchable(r)}
    if not todo:
        return out

    import cupy as cp

    from .._fe_resident_operands import resident_operand

    # Intentional float64: dtype choice, float32 under VRAM pressure and float64 otherwise, as at fit
    dt = cp.float32 if _vram_f32() else cp.float64
    names = sorted({s for r in todo.values() for s in r.src_names})
    position = {s: i for i, s in enumerate(names)}
    hosts = np.stack([np.ascontiguousarray(_extract_column(X, s, col_cache=col_cache)) for s in names])  # (distinct raw columns, n)
    try:
        operands = resident_operand(hosts, ("recipe_src_stack", tuple(names)), dtype=dt)
    except Exception as e:  # best-effort: the cache only saves a re-upload, the direct upload below gives the same operand
        logger.debug("apply_unary_binary_gpu_resident_batch: resident-operand cache lookup failed, uploading directly: %s", e)
        operands = cp.asarray(hosts, dtype=dt)
    n = int(operands.shape[1])

    keys = list(todo)
    recs = [todo[k] for k in keys]
    R = len(recs)
    bcode_h = np.array([_BINARY_CODE[r.binary_name] for r in recs], dtype=np.int32)
    # one slot per (recipe, side); the transform of a slot is identified by (column, unary code, log shift); a shift is only read by log
    slot_key: dict = {}
    usrc_l: list = []
    ucode_l: list = []
    uhas_l: list = []
    ufrozen_l: list = []
    slot_of = np.empty((R, 2), dtype=np.int32)
    for ri, r in enumerate(recs):
        for side, (s, u_name, sd) in enumerate(zip(r.src_names, r.unary_names, ("a", "b"))):
            code = _UNARY_CODE[u_name]
            has = r.extra.get(f"log_shift_{sd}") is not None
            frozen = float(r.extra.get(f"log_shift_{sd}") or 0.0) if has and code == _LOG_CODE else 0.0
            has = has and code == _LOG_CODE
            k = (position[s], code, has, frozen)
            if k not in slot_key:
                slot_key[k] = len(usrc_l)
                usrc_l.append(position[s])
                ucode_l.append(code)
                uhas_l.append(has)
                ufrozen_l.append(frozen)
            slot_of[ri, side] = slot_key[k]
    U = len(usrc_l)

    # Intentional float64: the log shifts and their anchors are kept in double on the host, then cast to the crit dtype on the device
    frozen_u = np.asarray(ufrozen_l)
    has_u = np.asarray(uhas_l, dtype=bool)
    xmin = cp.nanmin(operands, axis=1).astype(dt)  # (distinct columns,)
    smart = cp.where(xmin > 0.0, 0.0, 1e-5 - xmin).astype(dt)
    usrc_d = cp.asarray(np.asarray(usrc_l, dtype=np.int32))
    shift_d = cp.where(cp.asarray(has_u), cp.asarray(frozen_u).astype(dt), smart[usrc_d]).astype(dt)
    transform, combine = _batch_kernels(cp, dt)
    T = cp.empty((U, n), dtype=dt)
    threads = threads_for(transform, n)
    transform(
        (U, (n + threads - 1) // threads),
        (threads,),
        (operands, np.int64(n), usrc_d, cp.asarray(np.asarray(ucode_l, dtype=np.int32)), shift_d, np.int64(U), T),
    )
    out_d = cp.empty((R, n), dtype=dt)
    threads = threads_for(combine, n)
    combine(
        (R, (n + threads - 1) // threads),
        (threads,),
        (T, np.int64(n), cp.asarray(slot_of[:, 0].copy()), cp.asarray(slot_of[:, 1].copy()), cp.asarray(bcode_h), np.int64(R), out_d),
    )
    # the comparison operators return int64 0/1 on the per-recipe path: the same dtype here, one cast of the whole block
    is_cmp = np.isin(bcode_h, [_BINARY_CODE["greater"], _BINARY_CODE["less"], _BINARY_CODE["equal"]])
    out_int = out_d.astype(cp.int64) if is_cmp.any() else None
    return {**out, **{k: (out_int[i] if (out_int is not None and is_cmp[i]) else out_d[i]) for i, k in enumerate(keys)}}


def apply_unary_binary_gpu(recipe: EngineeredRecipe, X: Any, col_cache: "dict[str, np.ndarray] | None" = None) -> Optional[np.ndarray]:
    """GPU-resident replay of a ``unary_binary`` recipe -> host 1-D ``np.ndarray``.

    Returns ``None`` when the recipe is NOT GPU-eligible (a ``prewarp`` / ``gate_med`` pseudo-unary or an
    unmapped unary/binary name, at any nesting level) so the caller falls back to the numpy
    ``_apply_unary_binary``. NESTED-engineered operands are now materialised device-born (recursion in
    ``_materialise_recipe_gpu``) rather than bailing to CPU. Raises on a cupy runtime failure - the caller's
    try/except logs debug + falls back.

    ``col_cache``: optional dict shared across every recipe replayed in ONE ``transform()`` call; forwarded to
    ``_materialise_recipe_gpu`` (see there)."""
    if len(recipe.src_names) != 2 or len(recipe.unary_names) != 2:
        return None  # let the numpy path raise its descriptive ValueError

    import cupy as cp

    # Intentional float64: dtype choice, float32 under VRAM pressure and float64 otherwise, as at fit
    dt = cp.float32 if _vram_f32() else cp.float64
    out_gpu = _materialise_recipe_gpu(recipe, X, cp, dt, col_cache=col_cache)
    if out_gpu is None:
        return None
    # The ONE legitimate output transfer: the materialised engineered column D2H.
    return np.asarray(cp.asnumpy(out_gpu))
