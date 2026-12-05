"""Kernel-tuning discovery imports every module of the filters package, benchmark scripts included; none of them may hide the GPU from the process.

A benchmark that ran ``os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")`` at import time switched the GPU off for the whole process once discovery had imported it,
and every GPU variant of the tests that ran afterwards was dropped from its sweep (the pair residual sweep then chose the CPU in every cell, depending on test order).
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

_PROBE = textwrap.dedent(
    """
    import os
    from pyutilz.performance.kernel_tuning.registry import discover_tuners

    discover_tuners("mlframe.feature_selection.filters", warn_on_import_fail=False)
    print("CVD=" + repr(os.environ.get("CUDA_VISIBLE_DEVICES")))
    """
)


def test_importing_every_filters_module_leaves_cuda_visible_devices_alone():
    """The environment variable is unset after discovery when it was unset before."""
    env = {k: v for k, v in __import__("os").environ.items() if k != "CUDA_VISIBLE_DEVICES"}
    out = subprocess.run([sys.executable, "-c", _PROBE], capture_output=True, text=True, env=env, timeout=600)
    line = next((x for x in out.stdout.splitlines() if x.startswith("CVD=")), None)
    assert line is not None, out.stderr[-2000:]
    assert line == "CVD=None", f"a module imported by discovery set CUDA_VISIBLE_DEVICES: {line}"
