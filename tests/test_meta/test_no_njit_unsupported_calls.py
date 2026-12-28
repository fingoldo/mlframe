"""Meta-test: no compiled function calls something its compiler rejects (``typing.cast``, ``np.median``, ``warnings.warn``, a logger).

``cast`` is a no-op at runtime but a real Python call to numba and TorchScript, so a mypy sweep that wraps an arithmetic chain in it breaks compilation
(``_ranknet_loss_precomputed_core`` under ``@torch.jit.script`` broke collection of every test importing ``ranker.py``). ``np.median`` inside ``@njit``
compiled locally yet raised ``TypingError`` on the CI Linux runners; derive the median from ``np.sort`` instead. ``np.percentile`` / ``np.quantile``
work under numba and are not reported. The scan is ``py_ci_shared.njit_unsupported_calls``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from py_ci_shared.njit_unsupported_calls import assert_njit_unsupported_calls

from tests.test_meta._gates_pass import gates

pytestmark = pytest.mark.timeout(3600)  # the first test of the shared pass runs this worker's part of it

_SRC = Path(__file__).resolve().parents[2] / "src" / "mlframe"

_compiled_calls = gates.add(assert_njit_unsupported_calls, _SRC, min_files=200)


def test_no_unsupported_call_in_compiled_functions():
    """No compiled function of the package calls ``cast``, ``np.median``/``np.nanmedian``, ``warnings.warn`` or a logger."""
    _compiled_calls()
