"""E2 — meta-test that the set of public symbols WITHOUT type annotations doesn't grow.

A function counts as "annotated" iff it has a return-type annotation AND every non-``self``/``cls`` parameter is annotated. ``*args`` / ``**kwargs`` slots are
exempted (they're rarely usefully typed in library code).

Snapshot-style — same shape as the docstring coverage test (E1). First run captures the baseline; later runs allow shrinkage but fail on growth. Refresh:

  pytest tests/test_meta/test_public_annotations.py --refresh-annotation-baseline

Catches contributors who skip annotations on new symbols (most public APIs in pyutilz are annotated; growth would be an erosion).
"""

from __future__ import annotations

import ast
import orjson
import sys
from pathlib import Path

import pytest

from tests.test_meta._gates_pass import pass_scan, tree_of
from tests.test_meta._repo_files import PACKAGE_DIR, repo_files

pytestmark = pytest.mark.timeout(3600)  # the first test of the shared pass runs this worker's part of it


MLFRAME_DIR = PACKAGE_DIR
_BASELINE_PATH = Path(__file__).resolve().parent / "_annotation_baseline.json"

_EXEMPT_FILES = {"version.py", "__init__.py", "__main__.py"}
_EXEMPT_PATH_FRAGMENTS = ("__pycache__", "tests", "legacy", "profiling", "explore", "_benchmarks")


def _refresh_requested() -> bool:
    """True if ``--refresh-annotation-baseline`` was passed on the pytest command line."""
    return "--refresh-annotation-baseline" in sys.argv


def _is_fully_annotated(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """A function is fully annotated when:
      * it has a non-None ``returns`` annotation, AND
      * every regular parameter (excluding self/cls/*args/**kwargs) has an annotation.

    Classes themselves don't carry signature-level annotations and are treated as annotated.
    """
    if fn.returns is None:
        return False
    args = fn.args
    regulars = list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs)
    for i, arg in enumerate(regulars):
        # Skip implicit self/cls on the first positional slot of methods. We can't tell here whether ``fn`` is a method without parent context, but ``self`` / ``cls``
        # rarely have annotations and exempting them everywhere is the right behaviour.
        if i == 0 and arg.arg in ("self", "cls"):
            continue
        if arg.annotation is None:
            return False
    return True


def _is_class_node(node) -> bool:
    """True for an ``ast.ClassDef`` node."""
    return isinstance(node, ast.ClassDef)


def _public_top_level_nodes(path: Path):
    """Yield every public (non-underscore) top-level function/class def in ``path``."""
    tree = tree_of(path)
    if tree is None:
        return
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if not node.name.startswith("_"):
                yield node


def _source_files() -> list[Path]:
    """The package modules that are not exempt."""
    return [
        py
        for py in repo_files(MLFRAME_DIR)
        if py.name not in _EXEMPT_FILES and not any(frag in py.parts for frag in _EXEMPT_PATH_FRAGMENTS) and not py.name.endswith(".py.old")
    ]


def _missing_in_file(py: Path) -> list[str]:
    """``relpath::name`` for each public top-level symbol of ``py`` that is missing its annotation."""
    rel = py.relative_to(MLFRAME_DIR).as_posix()
    return [f"{rel}::{node.name}" for node in _public_top_level_nodes(py) if not _is_class_node(node) and not _is_fully_annotated(node)]


_SCAN = pass_scan(_source_files, _missing_in_file)


def _build_missing_set() -> set[str]:
    """``{relpath:lineno::name}`` for every public top-level function missing a full signature annotation."""
    return {key for keys in _SCAN.results().values() for key in keys}


def regenerate_baseline() -> None:
    """Rewrite the annotation baseline from the current tree. Called by `regen_baselines.py`.

    This module was the one entry in that script's table with no regenerator, so the script printed `[skip]` and moved on -- meaning "regenerate every baseline"
    quietly regenerated all but this one, and the gap was visible only to someone reading the script's own output.
    """
    _BASELINE_PATH.write_text(
        orjson.dumps(sorted(_build_missing_set()), option=orjson.OPT_INDENT_2).decode("utf-8"),
        encoding="utf-8",
    )


def test_annotation_detector_catches_missing_return_and_param_types_and_passes_a_full_signature():
    """A missing return or parameter annotation is reported; a full signature and a bare ``self`` are accepted."""
    no_return, no_param, full, method = ast.parse(
        "def a(x: int):\n    return x\n\n\ndef b(x) -> int:\n    return x\n\n\ndef c(x: int) -> int:\n    return x\n\n\ndef d(self, x: int) -> int:\n    return x\n"
    ).body
    assert not _is_fully_annotated(no_return)
    assert not _is_fully_annotated(no_param)
    assert _is_fully_annotated(full)
    assert _is_fully_annotated(method)


def test_no_new_unannotated_public_functions():
    """No new public top-level function missing a full signature annotation beyond the frozen baseline."""
    if _refresh_requested() or not _BASELINE_PATH.exists():
        _BASELINE_PATH.write_text(
            orjson.dumps(sorted(_build_missing_set()), option=orjson.OPT_INDENT_2).decode("utf-8"),
            encoding="utf-8",
        )
        pytest.skip(f"annotation baseline refreshed at {_BASELINE_PATH.name}")
    current = _build_missing_set()

    baseline = set(orjson.loads(_BASELINE_PATH.read_bytes()))
    new = sorted(current - baseline)
    fixed = sorted(baseline - current)

    if fixed:
        sys.stderr.write(
            f"\n[test_no_new_unannotated_public_functions] "
            f"{len(fixed)} function(s) DRAINED — now fully annotated:\n  "
            + "\n  ".join(fixed[:15])
            + (f"\n  ... and {len(fixed) - 15} more" if len(fixed) > 15 else "")
            + "\n  Refresh baseline to lock in: pytest "
            "tests/test_meta/test_public_annotations.py "
            "--refresh-annotation-baseline\n"
        )

    if new:
        pytest.fail(
            f"{len(new)} new public function(s) without complete type "
            f"annotations. Add types to params + return, OR refresh the "
            f"baseline if intentional:\n  " + "\n  ".join(new[:30]) + (f"\n  ... and {len(new) - 30} more" if len(new) > 30 else "")
        )
