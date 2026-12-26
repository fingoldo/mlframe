"""Meta-test: a test must not switch an FE family on while pinning ``fe_max_steps=0``.

``fe_max_steps=0`` is the unconditional "no feature engineering at all" contract - it outranks every ``fe_*_enable`` flag. Combining the two in one construction
asks for a family and then switches it off, and the result is silent: the fit succeeds, the roster of engineered columns is simply empty, and the assertion
about that roster fails for a reason that looks nothing like its cause. Where the assertion is a threshold rather than a membership check, it can even keep
passing while measuring a raw-only fit.

Three separate test factories had drifted into this, each using ``fe_max_steps=0`` in an older sense - "no pair step", "isolate the general-FE competitors",
"keep the run cheap" - none of which the knob means now. The clearest symptom was four different mechanisms in one file reporting a bit-identical +0.0048 lift,
because all four were measuring the same raw-only fit.

Both spellings are caught: a direct ``MRMR(...)`` call, and a ``dict(...)``/dict-literal preset that is later splatted into one. The check is deliberately
syntactic - it looks at literal keyword arguments in a single call - so a factory that computes the budget at runtime (the correct fix: grant a budget when the
caller explicitly opts a family in) is not flagged.

Refresh with::

    pytest tests/test_meta/test_no_fe_family_enabled_without_budget.py --refresh-fe-budget-conflict-baseline
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import orjson
import pytest

from tests.test_meta._shared_ast_cache import walk_cached
from tests.test_meta._gates_pass import pass_scan, text_of, tree_of

pytestmark = [pytest.mark.timeout(3600), pytest.mark.xdist_group("shared_gates")]

_TESTS_DIR = Path(__file__).resolve().parent.parent
_BASELINE_PATH = Path(__file__).resolve().parent / "_fe_budget_conflict_baseline.json"


def _refresh_requested() -> bool:
    """True if ``--refresh-fe-budget-conflict-baseline`` was passed on the pytest command line."""
    return "--refresh-fe-budget-conflict-baseline" in sys.argv


def _is_zero(node: ast.AST) -> bool:
    """True for a literal ``0`` (the only value that trips the no-FE contract)."""
    return isinstance(node, ast.Constant) and node.value == 0 and node.value is not False


def _is_truthy_literal(node: ast.AST) -> bool:
    """True for a literal that switches a flag ON. A non-literal is left alone - it may be a test parameter."""
    return isinstance(node, ast.Constant) and node.value is True


def _conflicts_in_call(node: ast.Call) -> list[str]:
    """``fe_*_enable`` flags set to a literal True in the same call that pins ``fe_max_steps=0``."""
    budget_zero = False
    enabled: list[str] = []
    for kw in node.keywords:
        if kw.arg is None:
            continue
        if kw.arg == "fe_max_steps" and _is_zero(kw.value):
            budget_zero = True
        elif kw.arg.startswith("fe_") and kw.arg.endswith("_enable") and _is_truthy_literal(kw.value):
            enabled.append(kw.arg)
    return enabled if budget_zero else []


def _conflicts_in_dict(node: ast.Dict) -> list[str]:
    """Same check for a dict LITERAL preset that is later splatted into a constructor."""
    budget_zero = False
    enabled: list[str] = []
    for k, v in zip(node.keys, node.values):
        if not isinstance(k, ast.Constant) or not isinstance(k.value, str):
            continue
        if k.value == "fe_max_steps" and _is_zero(v):
            budget_zero = True
        elif k.value.startswith("fe_") and k.value.endswith("_enable") and _is_truthy_literal(v):
            enabled.append(k.value)
    return enabled if budget_zero else []


def _pins_zero_budget(node: ast.AST) -> bool:
    """True if this call or dict literal sets ``fe_max_steps`` to 0."""
    if isinstance(node, ast.Call):
        return any(kw.arg == "fe_max_steps" and _is_zero(kw.value) for kw in node.keywords)
    if isinstance(node, ast.Dict):
        return any(isinstance(k, ast.Constant) and k.value == "fe_max_steps" and _is_zero(v) for k, v in zip(node.keys, node.values))
    return False


def _zero_budget_preset_merged_with_a_call(tree: ast.Module) -> list[tuple[int, str]]:
    """``[(lineno, "merged-preset"), ...]`` for a zero-budget preset merged with flags from a CALL.

    The literal check above cannot see through ``kwargs.update(_all_on_kwargs())``: the flags live in another function, so a preset pinning ``fe_max_steps=0`` and
    then merging in an externally-built FE config reads as harmless and is not. That is exactly how the mega-fixture factory came to fit raw-only while its name and
    its assertions both said "all on".

    Reported per enclosing function, and only when the merge argument is a call - merging a literal dict is already covered by the direct checks.
    """
    out: list[tuple[int, str]] = []
    for fn in walk_cached(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not any(_pins_zero_budget(n) for n in walk_cached(fn)):
            continue
        for n in ast.walk(fn):
            if (
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr == "update"
                and len(n.args) == 1
                and isinstance(n.args[0], ast.Call)
            ):
                out.append((fn.lineno, "merged-preset"))
                break
    return out


def _candidate_files() -> list[Path]:
    """The files this gate scans; the population canary asserts the list is not empty."""
    return sorted(_TESTS_DIR.rglob("*.py"))


def _files() -> list:
    """The files this check reads."""
    return [py for py in _candidate_files() if "__pycache__" not in py.parts]


def _conflicts_in_file(py) -> set[str]:
    """What one file contributes to this check."""
    out: set[str] = set()
    text = text_of(py)
    # every finding needs a literal ``fe_max_steps`` pin (call keyword, dict key or preset), so other files cannot offend
    if text is None or "fe_max_steps" not in text:
        return out
    tree = tree_of(py)
    if tree is None:
        return out
    rel = py.relative_to(_TESTS_DIR).as_posix()
    for node in walk_cached(tree):
        flags: list[str] = []
        if isinstance(node, ast.Call):
            flags = _conflicts_in_call(node)
        elif isinstance(node, ast.Dict):
            flags = _conflicts_in_dict(node)
        for flag in flags:
            out.add(f"{rel}:{node.lineno}:{flag}")
    for lineno, what in _zero_budget_preset_merged_with_a_call(tree):
        out.add(f"{rel}:{lineno}:{what}")
    return out


_SCAN = pass_scan(_files, _conflicts_in_file)


def _build_offending_set() -> set[str]:
    """``{"relpath:lineno:flag", ...}`` for every construction that enables a family under a zero budget."""
    out: set[str] = set()
    for found in _SCAN.results().values():
        out |= found
    return out


def test_no_new_fe_family_enabled_under_a_zero_budget():
    """No construction switches an FE family on while pinning ``fe_max_steps=0``, beyond the baseline."""
    if _refresh_requested() or not _BASELINE_PATH.exists():
        _BASELINE_PATH.write_text(orjson.dumps(sorted(_build_offending_set()), option=orjson.OPT_INDENT_2).decode("utf-8"), encoding="utf-8")
        pytest.skip("fe-budget-conflict baseline written")
    current = _build_offending_set()

    baseline = set(orjson.loads(_BASELINE_PATH.read_bytes()))
    added = sorted(current - baseline)
    drained = sorted(baseline - current)

    if drained:
        sys.stderr.write(
            f"\n[test_no_new_fe_family_enabled_under_a_zero_budget] {len(drained)} site(s) DRAINED:\n  "
            + "\n  ".join(drained)
            + "\n  Refresh: pytest ... --refresh-fe-budget-conflict-baseline\n"
        )

    assert not added, (
        f"{len(added)} construction(s) switch an FE family on while pinning fe_max_steps=0, which is the "
        "unconditional no-FE contract and outranks the flag. The family never runs, so the roster of "
        "engineered columns is empty and the assertion about it fails for a reason unrelated to its message "
        "- or, if the assertion is a threshold, quietly keeps passing while measuring a raw-only fit. Give "
        "the family the budget it needs and express whatever fe_max_steps=0 was standing in for (no pair "
        "step, isolating competitors) with the flags that name it.\n  " + "\n  ".join(added)
    )


_SAMPLE_CONFLICT = """
MRMR(fe_max_steps=0, fe_hybrid_orth_enable=True)
MRMR(fe_max_steps=1, fe_hybrid_orth_enable=True)
MRMR(fe_max_steps=0, fe_hybrid_orth_enable=False)
kw = dict(fe_max_steps=0, fe_rankgauss_enable=True)
kw2 = {"fe_max_steps": 0, "fe_spline_enable": True}
MRMR(fe_max_steps=0, fe_hybrid_orth_enable=flag)
"""


def test_detector_flags_only_the_real_conflicts():
    """Only the zero-budget-plus-enabled combinations are reported; a real budget or a non-literal is not.

    Without this the gate would look healthy forever if the matcher broke, since a baseline-diff test is green exactly when it finds nothing new.
    """
    tree = ast.parse(_SAMPLE_CONFLICT)  # one-parse-ok: a synthetic snippet, not the corpus
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            found |= {(node.lineno, f) for f in _conflicts_in_call(node)}
        elif isinstance(node, ast.Dict):
            found |= {(node.lineno, f) for f in _conflicts_in_dict(node)}
    assert found == {
        (2, "fe_hybrid_orth_enable"),
        (5, "fe_rankgauss_enable"),
        (6, "fe_spline_enable"),
    }, found
