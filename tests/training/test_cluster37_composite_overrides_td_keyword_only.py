"""37-F31: the 30-parameter discovery-context builder takes keywords only, so a transposed argument cannot go unnoticed."""

import inspect

from mlframe.training.core import _phase_composite_discovery as m
from tests._bench_ast import calls_to, parse_script


def test_every_parameter_is_keyword_only():
    """All 30 parameters are keyword-only."""
    sig = inspect.signature(m._run_composite_targ_split_cfg_overrides_td)
    assert len(sig.parameters) == 30
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in sig.parameters.values())


def test_caller_passes_every_parameter_by_its_own_name():
    """The call site spells out every parameter name: no positional argument, no ``**`` spread, and exactly the builder's parameters."""
    calls = calls_to(parse_script(m.__file__), "_run_composite_targ_split_cfg_overrides_td")
    params = set(inspect.signature(m._run_composite_targ_split_cfg_overrides_td).parameters)
    assert len(params) == 30
    sites = [c for c in calls if c.keywords]  # the definition is not a call; every call site passes keywords
    assert len(sites) == 1
    site = sites[0]
    assert site.args == [] and all(kw.arg is not None for kw in site.keywords)
    assert {kw.arg for kw in site.keywords} == params
