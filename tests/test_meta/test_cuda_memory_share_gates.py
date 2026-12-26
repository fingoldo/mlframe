"""Device and host memory budgets are sized from the bytes the operation needs, never as a share of the free memory or of the card.

Consumes ``py_ci_shared.cuda_memory_share_gates``. The accepted sites are the ones reviewed in the baseline (each carries a note naming why a fixed
share is the right figure there); a new ``free // 4`` or ``0.25 * room`` fails. Size a block with ``fit_items`` / ``fit_bytes`` from ``_device_budget``.
"""

from __future__ import annotations

from pathlib import Path

from py_ci_shared.cuda_memory_share_gates import assert_cuda_memory_share_gates

import pytest

from tests.test_meta._gates_pass import gates

pytestmark = [pytest.mark.timeout(3600), pytest.mark.xdist_group("shared_gates")]  # the first gate test runs the whole shared pass, on one worker

_SRC = Path(__file__).resolve().parents[2] / "src" / "mlframe" / "feature_selection"
_BASELINE = Path(__file__).resolve().parent / "_cuda_memory_share_gates_baseline.json"


_memory_share = gates.add(assert_cuda_memory_share_gates, _SRC, baseline_path=_BASELINE, min_files=200)


def test_no_new_memory_share_gates():
    """No memory budget in feature_selection is sized as a new share of the free room."""
    _memory_share()
