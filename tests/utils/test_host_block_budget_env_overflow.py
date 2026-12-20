"""``MLFRAME_HOST_BLOCK_BUDGET_MB=inf`` falls back to the default budget instead of raising OverflowError."""

from __future__ import annotations

import pytest

from mlframe.utils import host_block_budget as hbb


@pytest.mark.parametrize("raw", ["inf", "-inf", "nan", "abc"])
def test_non_finite_env_value_uses_default(monkeypatch, raw):
    """A non-finite or non-numeric budget string yields a normal in-bounds default."""
    monkeypatch.setenv("MLFRAME_HOST_BLOCK_BUDGET_MB", raw)
    total = hbb._default_total()
    assert hbb._MIN_BUDGET <= total <= hbb._MAX_BUDGET
