"""The kernels that call the rank binners must not compile with ``nnan``/``ninf`` fast-math.

``_quantile_bin_njit`` / ``_quantile_bin_sorted_njit`` route NaN rows with ``x != x``. A ``fastmath=True`` caller compiled the binner in its own fast-math
context, the NaN test folded to False, NaN rows got out-of-range bin codes and the histogram write went out of bounds: a segfault on macOS arm64 CI and an
access violation on Windows, from a fresh numba cache whenever the caller compiled before the binner.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path


from mlframe.feature_selection.filters import _numba_utils as nu
from mlframe.feature_selection.filters import hermite_fe
from tests.conftest import skip_under_numba_disabled_jit

_CALLERS = (
    nu._plugin_mi_classif_njit,
    nu._plugin_mi_regression_njit,
    hermite_fe._plugin_mi_classif_batch_njit,
    hermite_fe._plugin_mi_classif_batch_rows_njit,
    hermite_fe._plugin_mi_regression_batch_njit,
)


@skip_under_numba_disabled_jit
def test_no_binner_caller_asks_for_nnan_or_ninf():
    """Every jitted caller of the rank binners compiles without the flags that fold a NaN test."""
    assert len(_CALLERS) == 5
    for disp in _CALLERS:
        flags = disp.targetoptions.get("fastmath")
        assert flags is not True, disp.py_func.__name__
        assert not ({"nnan", "ninf", "fast"} & set(flags or ())), (disp.py_func.__name__, flags)


@skip_under_numba_disabled_jit
def test_compiled_classif_mi_keeps_its_nan_compares():
    """The compiled plug-in MI kernel carries the binner's unordered compares without ``nnan``/``fast`` flags."""
    nu._plugin_mi_classif_njit.compile("(float64[::1], int64[::1], int64)")
    ir = "\n".join(nu._plugin_mi_classif_njit.inspect_llvm().values())
    unordered = re.findall(r"fcmp[^\n]* (?:uno|une) [^\n]*", ir)
    assert unordered, "no unordered compare left: the NaN routing of the binner was folded away"
    assert not [c for c in unordered if re.search(r"fcmp (?:[a-z]+ )*(?:nnan|fast)\b", c)]


_FRESH_CACHE_PROBE = textwrap.dedent(
    """
    import numpy as np
    from mlframe.feature_selection.filters import _numba_utils as nu
    from mlframe.feature_selection.filters._plugin_mi_numpy_twin import plugin_mi_classif_batch_numpy
    x = np.random.default_rng(0).standard_normal(400)
    x[::7] = np.nan
    y = np.random.default_rng(1).integers(0, 3, size=400).astype(np.int64)
    got = nu._plugin_mi_classif_njit(x.copy(), y, 8)  # the caller compiles first, in a fresh cache
    ref = float(plugin_mi_classif_batch_numpy(x[:, None], y, 8)[0])
    codes = nu._quantile_bin_njit(x.copy(), 8)
    assert 0 <= codes.min() and codes.max() < 8, (codes.min(), codes.max())
    assert abs(got - ref) <= 1e-9, (got, ref)
    print("OK")
    """
)


def test_caller_compiled_first_in_a_fresh_cache_bins_nan_rows_in_range(tmp_path: Path):
    """From an empty numba cache, the MI kernel compiled before the binner matches the numpy twin on a NaN column instead of crashing."""
    env = dict(os.environ, NUMBA_CACHE_DIR=str(tmp_path / "numba_cache"), MLFRAME_SKIP_NUMBA_WARMUP="1")
    src = str(Path(nu.__file__).resolve().parents[3])
    env["PYTHONPATH"] = os.pathsep.join([src, env.get("PYTHONPATH", "")])
    proc = subprocess.run([sys.executable, "-c", _FRESH_CACHE_PROBE], env=env, capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0 and proc.stdout.strip().endswith("OK"), (proc.returncode, proc.stdout[-2000:], proc.stderr[-4000:])
