"""mlframe starts on an install that lacks the extras: each entry is imported in a subprocess in which the libraries of those extras cannot be imported."""

from __future__ import annotations

import re
from importlib import metadata
from typing import Dict, List, Set

import pytest
from packaging.requirements import Requirement
from py_ci_shared.ci_install_covers_entry_imports import assert_entry_imports_without_extras

from tests._workflow_files import REPO_ROOT, dry_run_entry_points, expand_extras, load_workflow, pyproject, workflow_extras

# Import name -> distribution for imports whose name differs from the distribution (llvmlite is numba's own hard requirement).
_NAME_MAP = {"llvmlite": "numba"}


def _norm(name: str) -> str:
    """PEP 503 normalised distribution name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _core_closure(core_specs: List[str]) -> Set[str]:
    """Distributions the core dependencies need, transitively: blocking one of them would break a core install, not test it."""
    seen: Set[str] = set()
    todo = [_norm(Requirement(spec).name) for spec in core_specs]
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        try:
            requires = metadata.requires(name) or []
        except metadata.PackageNotFoundError:
            continue
        for spec in requires:
            req = Requirement(spec)
            if req.marker is None or req.marker.evaluate({"extra": ""}):
                todo.append(_norm(req.name))
    return seen


def _extra_dists(extra: str, optional: Dict[str, List[str]]) -> Set[str]:
    """Distributions an extra provides, following ``mlframe[...]`` self-references."""
    out: Set[str] = set()
    for spec in optional[extra]:
        req = Requirement(spec)
        if _norm(req.name) == "mlframe":
            for inner in req.extras:
                out |= _extra_dists(inner, optional)
        else:
            out.add(_norm(req.name))
    return out


def test_core_only_install_can_import_the_public_subpackages():
    """With the libraries of every extra the core does not itself need made unimportable, the main public subpackages still import."""
    project = pyproject()["project"]
    optional = project["optional-dependencies"]
    closure = _core_closure(project["dependencies"])
    extras = sorted(extra for extra in optional if not _extra_dists(extra, optional) & closure)
    assert extras, "every extra overlaps the core closure; the test would block nothing"
    modules = [
        "mlframe.training",
        "mlframe.training.core",
        "mlframe.inference.predict",
        "mlframe.feature_selection",
        "mlframe.feature_selection.filters",
        "mlframe.feature_selection.wrappers",
        "mlframe.feature_selection.boruta_shap",
        "mlframe.feature_selection.shap_proxied_fs",
        "mlframe.models",
        "mlframe.models.ensembling",
        "mlframe.evaluation.reports",
        "mlframe.calibration",
        "mlframe.training.composite",
        "mlframe.feature_engineering.numerical",
        "mlframe.votenrank",
        "mlframe.metrics",
    ]
    assert_entry_imports_without_extras(REPO_ROOT, modules, blocked_extras=extras, name_map=_NAME_MAP, single_process=True)


@pytest.mark.parametrize("workflow", ["fs-benchmark-nightly.yml", "deep-nightly.yml", "ci.yml"])
def test_workflow_install_is_enough_to_import_mlframe_and_run_its_dry_run_entry(workflow: str) -> None:
    """With every extra the workflow does NOT install unimportable, ``import mlframe`` and its dry-run entry still start."""
    doc = load_workflow(workflow)
    optional = pyproject()["project"]["optional-dependencies"]
    installed_dists = expand_extras(workflow_extras(doc), optional)
    # An extra shares no distribution with the install exactly when blocking its libraries cannot break something the job provides.
    blocked_extras = sorted(extra for extra in optional if not expand_extras({extra}, optional) & installed_dists)
    assert blocked_extras, "nothing to block; the test would pass vacuously"
    assert_entry_imports_without_extras(REPO_ROOT, ["mlframe", *dry_run_entry_points(doc)], blocked_extras=blocked_extras)
