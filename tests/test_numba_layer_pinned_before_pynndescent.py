"""``pin_requested_threading_layer`` keeps pynndescent from swapping the requested numba layer for ``workqueue``.

Run in a subprocess: the threading layer is process-wide and chosen once.
"""

import subprocess
import sys
import os
from pathlib import Path

import pytest

pytest.importorskip("pynndescent")

_CODE = """
import os
os.environ['NUMBA_THREADING_LAYER'] = 'omp'
from mlframe._numba_parallel_guard import pin_requested_threading_layer
pin_requested_threading_layer()
import numba, pynndescent
from numba.np.ufunc import parallel
print('LAYER', parallel._threading_layer)
"""


def test_pin_before_pynndescent_keeps_the_requested_layer_loaded():
    """Where omp loads, the layer chosen before pynndescent's rewrite stays omp; where it cannot, numba's own default is reported, never a silent switch caused by the import."""
    env = dict(os.environ)
    env.pop("NUMBA_THREADING_LAYER", None)
    env["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).resolve().parents[1] / "src"), env.get("PYTHONPATH", "")])
    out = subprocess.run([sys.executable, "-c", _CODE], capture_output=True, text=True, env=env, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    line = [ln for ln in out.stdout.splitlines() if ln.startswith("LAYER")][-1]
    layer = line.split()[1]
    if layer == "None":
        pytest.skip("omp runtime not loadable on this host; nothing to pin")
    assert layer == "omp", line
