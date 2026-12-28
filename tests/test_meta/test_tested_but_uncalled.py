"""A test must not certify a production function that nothing in production calls.

``refit_transform_on_fold`` sat in the uncalled-functions baseline while a biz_val test certified the leak fix it implemented, so the suite reported a fix that
no fit ran. This joins the two facts: a composite function listed as uncalled whose name a test references must be recorded here with a reason (a public API
kept for callers, a diagnostic run by hand), and a gate, rerank, filter or per-group module in discovery must have a test that imports it.
"""

from __future__ import annotations

import orjson
import re
from collections.abc import Iterable, Iterator
from pathlib import Path

from py_ci_shared._core import nodes_of
from tests.test_meta._repo_files import repo_files

_ROOT = Path(__file__).resolve().parents[2]
_UNCALLED = Path(__file__).resolve().parent / "_uncalled_functions_baseline.json"
_ACCEPTED = Path(__file__).resolve().parent / "_tested_but_uncalled_baseline.json"
_GATE_MODULE = re.compile(r"gate|rerank|_filter|_per_group")


def _test_texts() -> Iterator[str]:
    """Every test module's source, one at a time: joined they are over 100 MB."""
    for path in repo_files(_ROOT / "tests", "test_*.py"):
        yield path.read_text(encoding="utf-8", errors="replace")


def _tested_but_uncalled(texts: Iterable[str]) -> set[str]:
    """Composite functions in the uncalled baseline whose name appears in a test."""
    raw = orjson.loads(_UNCALLED.read_text(encoding="utf-8"))
    keys = [k for k in (raw if isinstance(raw, (dict, list)) else []) if "/training/composite/" in k]
    wanted = {k.split("::")[-1] for k in keys}
    named: set[str] = set()
    for text in texts:
        named |= wanted.intersection(re.findall(r"\b[A-Za-z_]\w*\b", text))
    return {k for k in keys if k.split("::")[-1] in named}


def test_no_new_test_certifies_an_uncalled_composite_function():
    """Tested-but-uncalled composite functions are exactly the recorded ones; a fixed or wired entry must leave the list."""
    found = _tested_but_uncalled(_test_texts())
    accepted = set(_accepted())
    new, stale = sorted(found - accepted), sorted(accepted - found)
    assert not new, f"tests certify composite functions no production code calls; wire them in or record why: {new}"
    assert not stale, f"these entries are called now (or untested); remove them from {_ACCEPTED.name}: {stale}"


def _accepted() -> dict[str, str]:
    """``{path::function: why it is tested yet uncalled}`` from the triaged record."""
    return dict(orjson.loads(_ACCEPTED.read_text(encoding="utf-8")))


# The reasons used for whole categories; an entry whose own docstring speaks of a leak, a guard, a fix or a gate needs a
# reason of its own, since a template cannot say why such a function is safe to leave unwired.
_TEMPLATE_REASONS = frozenset({"public API exported for callers; no suite path calls it", "diagnostic plot run by hand on a fitted object"})
_GATE_WORDS = re.compile(r"leak|optimis|guard|fix|gate", re.IGNORECASE)


def _docstring(key: str) -> str:
    """The docstring of the function a ``path::function`` key names (empty when not found)."""
    import ast

    path, _, name = key.partition("::")
    tree = ast.parse((_ROOT / path).read_text(encoding="utf-8"))  # one-parse-ok: one file named by an accepted entry
    fn = next((n for n in nodes_of(tree, ast.FunctionDef, ast.AsyncFunctionDef) if n.name == name), None)
    return (ast.get_docstring(fn) or "") if fn else ""


def test_every_accepted_entry_carries_a_reason_and_gate_like_ones_a_specific_one():
    """Each recorded function says why it is tested yet uncalled; one describing a leak / guard / fix / gate says it specifically."""
    accepted = _accepted()
    assert all(str(r).strip() for r in accepted.values()), [k for k, r in accepted.items() if not str(r).strip()]
    generic = [k for k, r in accepted.items() if r in _TEMPLATE_REASONS and _GATE_WORDS.search(_docstring(k))]
    assert not generic, f"these gate-like functions need a reason of their own, not a category template: {generic}"


def test_every_gate_module_has_an_importing_test():
    """Each discovery gate / rerank / filter / per-group module is imported by at least one test."""
    mods = [p.stem for p in (_ROOT / "src/mlframe/training/composite/discovery").glob("*.py") if _GATE_MODULE.search(p.name)]
    assert len(mods) >= 5, f"only {len(mods)} gate modules matched; the pattern no longer fits the tree"
    missing = mods
    for text in _test_texts():
        if "discovery" in text:
            missing = [m for m in missing if not re.search(rf"discovery[./]{m}\b|discovery import [^\n]*\b{m}\b", text)]
    assert not missing, f"gate modules without an importing test: {missing}"
