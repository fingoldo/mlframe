"""Regression: fused 3-op modular kernel in generate_modular_features stays bit-identical to three separate passes.

generate_modular_features computes the residue ONCE per (col, period) via _modular_all_ops_njit and emits mod/sin/cos together. This must match three
back-to-back single-op _modular_njit calls exactly (same residue formula, same NaN/inf scrub, same trig of the same phase). A future "just call apply_modular
three times" or a residue-formula drift in either kernel would break this pin.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters._periodic_fe import (
    _modular_njit,
    _modular_all_ops_njit,
    _VALID_OPS,
    engineered_name_modular,
    DEFAULT_PERIODS,
    generate_modular_features,
)

_FIXED_OPS = tuple(op for op in _VALID_OPS if op != "parity")


def _legacy_generate(X, periods):
    """Legacy generate."""
    out = {}
    for c in X.columns:
        x = np.ascontiguousarray(X[c].to_numpy(), dtype=np.float64)
        for p in periods:
            # ``parity`` is target-scanned (its period is chosen against y), so the y-free fused generator does not emit it.
            for op in _FIXED_OPS:
                oc = 0 if op == "mod" else (1 if op == "sin" else 2)
                out[engineered_name_modular(c, p, op)] = _modular_njit(x, float(p), oc)
    return pd.DataFrame(out, index=X.index)


def test_fused_modular_ops_bit_identical_to_separate_passes():
    """Fused modular ops bit identical to separate passes."""
    rng = np.random.default_rng(7)
    X = pd.DataFrame({f"f{j}": rng.normal(0, 50, 4096) for j in range(5)})
    X.iloc[::101, 0] = np.nan
    X.iloc[::103, 1] = np.inf
    X.iloc[::107, 2] = -np.inf

    legacy = _legacy_generate(X, DEFAULT_PERIODS)
    fused = generate_modular_features(X, periods=DEFAULT_PERIODS, dtype=np.float64)

    assert list(legacy.columns) == list(fused.columns)
    assert np.array_equal(legacy.to_numpy(), fused.to_numpy(), equal_nan=True)


def test_default_output_is_the_separate_passes_at_the_fit_float_dtype():
    """The default width is the fit's float dtype: the values are the float64 passes stored at that width (computed in float64, cast once)."""
    from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype

    rng = np.random.default_rng(7)
    X = pd.DataFrame({f"f{j}": rng.normal(0, 50, 4096) for j in range(3)})
    X.iloc[::101, 0] = np.nan
    legacy = _legacy_generate(X, DEFAULT_PERIODS)
    default = generate_modular_features(X, periods=DEFAULT_PERIODS)
    assert all(dt == np.dtype(_crit_np_dtype()) for dt in default.dtypes)
    assert np.array_equal(legacy.to_numpy().astype(_crit_np_dtype()), default.to_numpy(), equal_nan=True)


@pytest.mark.parametrize("period", [7.0, 24.0, 0.5, 365.0])
def test_fused_kernel_matches_single_op_kernel(period):
    """Fused kernel matches single op kernel."""
    rng = np.random.default_rng(11)
    arr = np.ascontiguousarray(rng.normal(0, 30, 2048), dtype=np.float64)
    arr[5] = np.nan
    arr[9] = np.inf

    mod_v, sin_v, cos_v = _modular_all_ops_njit(arr, period)
    assert np.array_equal(mod_v, _modular_njit(arr, period, 0), equal_nan=True)
    assert np.array_equal(sin_v, _modular_njit(arr, period, 1), equal_nan=True)
    assert np.array_equal(cos_v, _modular_njit(arr, period, 2), equal_nan=True)


def _llvm_ir_of_fresh_compile(kernel, args) -> str:
    """Optimised LLVM IR (parallel gufunc body included) of ``kernel``'s source compiled afresh: the shipped dispatchers are ``cache=True``, and numba refuses to inspect those."""
    import numba

    fresh = numba.njit(parallel=True)(kernel.py_func)
    fresh(*args)
    return "\n".join(fresh.inspect_llvm().values())


def test_fit_halves_never_pair_sin_with_cos_in_one_body():
    """No fit kernel computes ``sin`` and ``cos`` of one phase in the same body: LLVM turns such a pair into one ``sincos`` libcall, and on Darwin
    (``__sincos_stret``) that rounds ``sin`` 1 ulp away from the plain ``sin`` of the single-op replay kernel, so a fit column differed from its replay on macOS arm64.
    The pairing is chosen at instruction selection on the target, so the x86 CI cannot see the value difference; this pins its precondition in the IR."""
    import re

    from mlframe.feature_selection.filters._periodic_fe import _modular_cos_into, _modular_mod_sin_into

    arr = np.linspace(0.0, 50.0, 64)
    sin_ir = _llvm_ir_of_fresh_compile(_modular_mod_sin_into, (arr, 7.0, np.empty(64), np.empty(64)))
    cos_ir = _llvm_ir_of_fresh_compile(_modular_cos_into, (arr, 7.0, np.empty(64)))
    sin_call, cos_call = r"@(?:llvm\.)?sin(?:\.f64)?\b", r"@(?:llvm\.)?cos(?:\.f64)?\b"
    assert re.search(sin_call, sin_ir) and not re.search(cos_call, sin_ir)
    assert re.search(cos_call, cos_ir) and not re.search(sin_call, cos_ir)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_fit_kernel_into_matches_replay_kernel_bit_for_bit(dtype):
    """``generate_modular_features`` (fit, via ``_modular_all_ops_into``) agrees with the replay kernel ``_modular_njit`` (what ``apply_modular`` calls) cell for cell at the output width."""
    rng = np.random.default_rng(3)
    X = pd.DataFrame({"a": rng.normal(0, 40, 3000), "b": rng.uniform(-5, 900, 3000)})
    X.iloc[::97, 0] = np.nan
    fit = generate_modular_features(X, periods=(0.5, 7.0, 24.0, 365.0), dtype=dtype)
    for name in fit.columns:
        src, rest = name.rsplit("__", 1)
        op = {"mod": "mod", "modsin": "sin", "modcos": "cos"}[rest.split("_")[0]]
        period = float(rest.split("_", 1)[1].replace("p", "."))
        replay = np.asarray(_modular_njit(np.ascontiguousarray(X[src].to_numpy(), dtype=np.float64), period, {"mod": 0, "sin": 1, "cos": 2}[op])).astype(dtype)
        assert np.array_equal(fit[name].to_numpy(), replay, equal_nan=True), name
