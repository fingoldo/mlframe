"""A block-sizing call in a function that sorts on the device declares the sort's scratch with ``slack=``.

Consumes ``py_ci_shared.cuda_block_slack_declared``. Sizing a block from the bytes it keeps ran the 100000 x 500 fit out of memory once the share that had hidden the
sort workspace was removed, and a thrust allocation failure aborts the process (uncatchable). Pass ``slack=<factor>`` or mark ``# slack-ok: <reason>``.
"""

from __future__ import annotations

from pathlib import Path

from py_ci_shared.cuda_block_slack_declared import assert_cuda_block_slack_declared

import pytest

from tests.test_meta._gates_pass import gates

pytestmark = [pytest.mark.timeout(3600), pytest.mark.xdist_group("shared_gates")]  # the first gate test runs the whole shared pass, on one worker

_SRC = Path(__file__).resolve().parents[2] / "src" / "mlframe" / "feature_selection"
_BASELINE = Path(__file__).resolve().parent / "_cuda_block_slack_declared_baseline.json"


_block_slack = gates.add(assert_cuda_block_slack_declared, _SRC, baseline_path=_BASELINE, min_files=200)


def test_block_sizing_in_sorting_functions_declares_slack():
    """Every block-sizing call in a function that sorts on the device declares its slack."""
    _block_slack()
