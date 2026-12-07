"""Importing the discovery correlation modules compiles no numba kernel (tracker 2026-11-02 wave 16, IMP16-4)."""

import subprocess
import sys


def test_no_kernel_signature_exists_right_after_import():
    """The import-time warm-up compiled six parallel kernels (about 1 s) and started numba's thread pool for users who never run composite discovery."""
    code = (
        "from mlframe.training.composite.discovery import _corr_numba as c, _collinear_numba as k\n"
        # Under NUMBA_DISABLE_JIT (numba.config.DISABLE_JIT) the kernels are plain Python functions: they have no
        # ``signatures`` and nothing can compile, so they count as 0. With JIT on, a dispatcher that compiled at import
        # reports its real signature count and fails the check.
        "def _n(f):\n"
        "    return len(f.signatures) if hasattr(f, 'signatures') else 0\n"
        "print(_n(c._abs_corr_all_kernel), _n(k._keep_mask_kernel), _n(k._column_stats_allfinite))\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8", timeout=900)
    assert done.returncode == 0, done.stderr[-400:]
    assert done.stdout.split()[-3:] == ["0", "0", "0"]
