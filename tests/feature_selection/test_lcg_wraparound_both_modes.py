"""The permutation LCG gives the same states compiled and interpreted, and the interpreted run (nightly ``NUMBA_DISABLE_JIT=1``) emits no overflow warning.

The seed and step ``state * A + C`` wrap modulo 2**64; on numpy ``uint64`` scalars that wrap raised ``RuntimeWarning: overflow`` on every step of every permutation.
"""

import os
import subprocess  # nosec B404 - runs this repository's own interpreter on a fixed script
import sys

import numpy as np

_SCRIPT = """
import warnings
warnings.simplefilter("error", RuntimeWarning)
import numpy as np
from mlframe._numba_lcg import umuladd
from mlframe.feature_selection.filters.info_theory._batch_kernels import _shuffled_y_matrix
# a compiled call returns a Python int, so each call re-wraps the state as uint64 (inside the kernels it stays uint64)
s = umuladd(np.uint64(2**63 + 12345), np.uint64(2654435761), np.uint64(7))
seq = []
for _ in range(50):
    s = umuladd(np.uint64(s), np.uint64(6364136223846793005), np.uint64(1442695040888963407))
    seq.append(int(s))
m = _shuffled_y_matrix(np.arange(40, dtype=np.int32), 3, np.uint64(2**64 - 5))
print(seq[-1], sum(seq) % 1000003, m.sum(axis=1).tolist(), m[:, :5].ravel().tolist())
"""


def _run(disable_jit: bool) -> str:
    """Run the script with JIT on or off and return its output line."""
    env = dict(os.environ, NUMBA_DISABLE_JIT="1" if disable_jit else "0")
    out = subprocess.run([sys.executable, "-c", _SCRIPT], env=env, capture_output=True, text=True, check=True)  # nosec B603 - fixed argv
    return out.stdout.strip().splitlines()[-1]


def test_interpreted_states_equal_compiled_and_raise_no_warning():
    """Same final state, same shuffles; the interpreted run would fail on the first overflow warning (warnings are errors in the script)."""
    assert _run(True) == _run(False)


def test_the_wrap_is_modulo_two_to_the_64():
    """The helper's result is the exact unsigned 64-bit wrap of the product plus the increment."""
    from mlframe._numba_lcg import umuladd

    a, b, c = 2**64 - 1, 6364136223846793005, 1442695040888963407
    assert int(umuladd(np.uint64(a), np.uint64(b), np.uint64(c))) == (a * b + c) % 2**64
