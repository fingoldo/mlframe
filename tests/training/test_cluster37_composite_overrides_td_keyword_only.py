"""37-F31: the 30-parameter discovery-context builder takes keywords only, so a transposed argument cannot go unnoticed."""

import inspect

from mlframe.training.core import _phase_composite_discovery as m


def test_every_parameter_is_keyword_only():
    """All 30 parameters are keyword-only."""
    sig = inspect.signature(m._run_composite_targ_split_cfg_overrides_td)
    assert len(sig.parameters) == 30
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in sig.parameters.values())


def test_caller_passes_every_parameter_by_its_own_name():
    """The call site spells out every parameter name."""
    src = inspect.getsource(m.run_composite_target_discovery)
    call = src[src.index("_run_composite_targ_split_cfg_overrides_td(") :]
    call = call[: call.index("\n    )")]
    names = list(inspect.signature(m._run_composite_targ_split_cfg_overrides_td).parameters)
    assert len(names) == 30
    for name in names:
        assert f"{name}={name}" in call or f"{name}=" in call
