"""Every fitted attribute a selector assigns must be backfilled by ``__setstate__`` or be declared core or fit-scratch.

Generalises ``test_every_fitted_attr_is_setstate_safe`` (MRMR) to RFECV, BorutaShap and ShapProxiedFS. An estimator pickled by an older release lacks
any attribute added since; methods that read it without a ``getattr`` default then raise ``AttributeError`` on first use. Each estimator keeps a
``_SETSTATE_LEGACY_DEFAULTS`` roster next to its ``__setstate__``; a new ``self.<name>_ = ...`` has to join the roster, or the module's
``CORE_FITTED_ATTRS`` (state whose absence must keep the estimator unfitted), or ``SCRATCH_FITTED_ATTRS`` / a leading underscore (re-derived each fit).
"""

from __future__ import annotations

import ast
import pathlib

import pytest

from py_ci_shared._core import walk
from tests.test_meta._scan_guard import assert_scanned_enough
from tests.test_meta._declared import dict_keys, literal, strings
from tests.test_meta._gates_pass import pass_scan, tree_of
from tests.test_meta._repo_files import repo_files

pytestmark = pytest.mark.timeout(3600)  # the first test of the shared pass runs this worker's part of it

_SRC = pathlib.Path(__file__).resolve().parents[2] / "src"

# label, source package directory, module of that package with the roster
_SELECTORS = (
    ("RFECV", "mlframe/feature_selection/wrappers/rfecv", "_state_compat.py"),
    ("BorutaShap", "mlframe/feature_selection/boruta_shap", "_estimator_protocol.py"),
    ("ShapProxiedFS", "mlframe/feature_selection/shap_proxied_fs", "_state_compat.py"),
)
_IDS = [s[0] for s in _SELECTORS]


def _package_files(package: str) -> list:
    """The package's modules outside ``_benchmarks``."""
    return [p for p in repo_files(_SRC / package) if "_benchmarks" not in p.parts]


def _fitted_attrs_in_file(path: pathlib.Path) -> set:
    """Every ``self.<name>_ = ...`` target in one module, excluding the double-underscore dunder form."""
    names: set = set()
    for node in walk(tree_of(path)):
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            targets = [node.target]
        else:
            continue
        for target in targets:
            if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id == "self":
                if target.attr.endswith("_") and not target.attr.endswith("__"):
                    names.add(target.attr)
    return names


_SCAN = pass_scan(lambda: [p for selector in _SELECTORS for p in _package_files(selector[1])], _fitted_attrs_in_file)


def _assigned_fitted_attrs(package: str) -> set:
    """Every ``self.<name>_ = ...`` target in the package."""
    files = _package_files(package)
    assert_scanned_enough(len(files), str(_SRC / package), minimum=2)
    found = _SCAN.results()
    return set().union(*(found[path] for path in files))


@pytest.mark.parametrize("label,package,roster", _SELECTORS, ids=_IDS)
def test_every_assigned_fitted_attribute_is_in_the_roster_or_declared_core_or_scratch(label, package, roster):
    """A fitted attribute assigned by the selector's fit must be backfilled, core, or fit-scratch."""
    module = _SRC / package / roster
    covered = set(dict_keys(module, "_SETSTATE_LEGACY_DEFAULTS")) | set(literal(module, "CORE_FITTED_ATTRS"))
    if label == "BorutaShap":  # its scratch set is an expression: some names, and the old public names with an underscore added
        covered |= strings(module, "SCRATCH_FITTED_ATTRS") | {f"{name}_" for name in literal(module, "PRE_RENAME_ATTRS")}
    uncovered = sorted(a for a in _assigned_fitted_attrs(package) - covered if not a.startswith("_"))
    assert not uncovered, (
        f"{label}: fitted attribute(s) {uncovered} are assigned by fit but are neither in _SETSTATE_LEGACY_DEFAULTS (with the default an older "
        f"release's pickle should get), CORE_FITTED_ATTRS, nor SCRATCH_FITTED_ATTRS"
    )
