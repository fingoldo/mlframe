"""The pair search of a fit with more than one FE step runs inside the noise gate's memo scope: a pair rejected in one step is gated again in the next on the same
candidate chunk, and the repeat reads the stored result instead of gating and copying the scores back a second time. A one-step fit opens no scope (its chunks never
repeat, and keying them would cost more than it saves)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from mlframe.feature_selection.filters import _batch_mi_noise_gate_bits as B
from mlframe.feature_selection.filters._mrmr_fe_step import _step_core as C
from mlframe.feature_selection.filters._mrmr_fe_step import _step_core_parts as P


class _StopError(Exception):
    """Ends the step once the pair search has been entered."""


def _scope_seen_by_the_pair_search(fe_max_steps: int, monkeypatch) -> bool:
    """Whether the memo scope is open while the serial pair search of one FE step runs."""
    monkeypatch.setattr(P, "_run_fe_step_impl_part1", lambda *a, **k: None)
    monkeypatch.setattr(C, "_should_serialize_fe_pair_check", lambda *a, **k: True)
    seen = []

    def fake_check(*args, **kwargs):
        """Record the scope the pair search runs in, then stop the step."""
        seen.append(B._GATE_MEMO_SCOPE.get())
        raise _StopError

    st = SimpleNamespace(
        prospective_pairs={}, original_cols=[], numeric_vars_to_consider=set(), pair_nbins=8, _fe_subsample_stratify=False, _shared_fe_idx=None, _prewarp_enable=False,
        _prewarp_y_cont=None, _usab_y_cont=None, _prewarp_basis=None, _prewarp_max_degree=0, _prewarp_uplift=0.0, _prewarp_min_val_corr=0.0, _prewarp_specs={},
        _gate_med_enable=False, _multi_emit_max=1, _multi_emit_floor=0.0, _multi_emit_div_corr=0.0, _gate_med_specs={}, _eng_cap=0, _fe_serial_min_pairs_per_worker=1,
    )
    owner = SimpleNamespace(quantization_method="quantile", quantization_dtype=np.int8)
    with pytest.raises(_StopError):
        P._run_fe_step_impl_part5(
            owner, st, [], 0, np.zeros(10, dtype=np.int64), 1, np.zeros((10, 2)), fake_check, {}, {}, None, None, 1, fe_max_steps, 10, 1, False, 0.95, 1.0, 0.0, 0,
            {}, 1, 1.0, None, {},
        )
    assert len(seen) == 1
    return seen[0]


@pytest.mark.parametrize("fe_max_steps,want", [(1, False), (2, True), (3, True)])
def test_pair_search_memo_scope_follows_the_step_count(fe_max_steps, want, monkeypatch):
    """Open for two or more FE steps, closed for one; the scope is closed again after the step."""
    assert _scope_seen_by_the_pair_search(fe_max_steps, monkeypatch) is want
    assert B._GATE_MEMO_SCOPE.get() is False
