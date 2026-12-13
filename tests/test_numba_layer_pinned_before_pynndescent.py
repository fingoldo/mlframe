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

# numba alone, without mlframe or pynndescent: whether this host can load the omp layer at all.
_OMP_PROBE = """
import os
os.environ['NUMBA_THREADING_LAYER'] = 'omp'
from numba.np.ufunc import parallel
try:
    parallel._launch_threads()
except Exception:
    pass
print('LAYER', parallel._threading_layer)
"""


def _loaded_layer(code: str) -> str:
    """The numba threading layer a fresh interpreter running ``code`` reports."""
    env = dict(os.environ)
    env.pop("NUMBA_THREADING_LAYER", None)
    env["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).resolve().parents[1] / "src"), env.get("PYTHONPATH", "")])
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    return [ln for ln in out.stdout.splitlines() if ln.startswith("LAYER")][-1].split()[1]


@pytest.fixture(scope="module")
def omp_loads() -> None:
    """Skip on a host where numba itself cannot load the omp layer: there is nothing to pin. Decided by numba alone, so a broken pin fails the test below
    instead of skipping it."""
    if _loaded_layer(_OMP_PROBE) != "omp":
        pytest.skip("numba cannot load the omp threading layer on this host; nothing to pin")


def test_pin_before_pynndescent_keeps_the_requested_layer_loaded(omp_loads: None) -> None:
    """The layer chosen before pynndescent's rewrite stays omp on a host where omp loads."""
    assert _loaded_layer(_CODE) == "omp"
