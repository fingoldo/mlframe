"""A shuffled KFold in discovery or ensemble code is built only by the shared splitter factory.

Hand-built ``KFold(shuffle=True)`` next to a CV that honours groups and time order is how the WAIC tie-break and the
auto-chain admission came to score specs on the per-group memorisation and look-ahead the tiny rerank was fixed to reject.
``make_discovery_splitter`` applies one precedence (groups, then time, then contiguous or shuffled) everywhere.
"""

from __future__ import annotations

import ast
from pathlib import Path

import mlframe
import pytest
from tests.test_meta._gates_pass import pass_scan, tree_of

pytestmark = [pytest.mark.timeout(3600), pytest.mark.xdist_group("shared_gates")]


_PKG = Path(mlframe.__file__).resolve().parent
_SCOPE = ("training/composite/discovery", "training/composite/ensemble", "training/core/_phase_composite_post_xt_ensemble")
_FACTORY = "training/composite/discovery/_splitter.py"
_SHUFFLED = {"KFold", "StratifiedKFold", "RepeatedKFold", "ShuffleSplit"}


def _shuffled_constructions(tree: ast.Module) -> list[int]:
    """Line numbers of ``KFold(..., shuffle=True)``-style constructions (ShuffleSplit shuffles by definition)."""
    lines = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = getattr(node.func, "attr", getattr(node.func, "id", None))
        if name not in _SHUFFLED:
            continue
        shuffles = name == "ShuffleSplit" or any(k.arg == "shuffle" and not (isinstance(k.value, ast.Constant) and k.value.value is False) for k in node.keywords)
        if shuffles:
            lines.append(node.lineno)
    return lines


def _files() -> list:
    """The files this check reads."""
    return [path for rel in _SCOPE for path in sorted((_PKG / rel).rglob("*.py")) if "_benchmarks" not in path.parts]


def _constructions_in_file(path):
    """What one file contributes to this check."""
    tree = tree_of(path)
    return None if tree is None else list(_shuffled_constructions(tree))


_SCAN = pass_scan(_files, _constructions_in_file)


def test_shuffled_kfold_is_built_only_by_the_splitter_factory():
    """Only ``_splitter.py`` may construct a shuffled KFold in discovery / ensemble / the cross-target builder."""
    scanned, offenders = 0, []
    for path, found in _SCAN.results().items():
        if found is None:
            continue
        scanned += 1
        relpath = path.relative_to(_PKG).as_posix()
        if relpath == _FACTORY:
            continue
        offenders += [f"{relpath}:{ln}" for ln in found]
    assert scanned >= 60, f"scanned only {scanned} modules; the scope paths no longer match the tree"
    assert not offenders, f"shuffled KFold built outside make_discovery_splitter: {offenders}"


def test_the_scan_sees_a_shuffled_kfold():
    """Canary: the detector fires on the shape it exists for, and not on an unshuffled or explicitly unshuffled one."""
    tree = ast.parse("KFold(n_splits=3, shuffle=True, random_state=0)\nKFold(3)\nKFold(3, shuffle=False)\nShuffleSplit(3)\n")
    assert _shuffled_constructions(tree) == [1, 4]
