"""Readers of the CI workflow files and of the extras that pyproject.toml declares, for the tests that compare the two."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import yaml
from packaging.requirements import Requirement

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - python < 3.11
    import tomli as tomllib  # type: ignore[no-redef]

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
EXTRAS_RE = re.compile(r"\.\[([^\]]+)\]")


def load_workflow(name: str) -> Dict[Any, Any]:
    """Parse one workflow file into a dict."""
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def steps(doc: Dict[Any, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    """(job name, step) pairs of every step in the workflow."""
    return [(job_name, step) for job_name, job in doc.get("jobs", {}).items() for step in job.get("steps", [])]


def workflow_extras(doc: Dict[Any, Any]) -> Set[str]:
    """Extras this workflow installs, from ``project-extras`` inputs and ``.[extras]`` in run scripts."""
    extras: Set[str] = set()
    for _, step in steps(doc):
        specs = [str(step.get("with", {}).get("project-extras", ""))]
        specs.append(str(step.get("run", "")))
        for spec in specs:
            for group in EXTRAS_RE.findall(spec):
                extras.update(part.strip() for part in group.split(",") if part.strip())
    return extras


def pyproject() -> Dict[str, Any]:
    """The parsed pyproject.toml."""
    with open(REPO_ROOT / "pyproject.toml", "rb") as fh:
        return tomllib.load(fh)


def expand_extras(requested: Set[str], optional: Dict[str, List[str]]) -> Set[str]:
    """Distribution names provided by the requested extras, following ``mlframe[...]`` self-references."""
    seen: Set[str] = set()
    dists: Set[str] = set()
    todo = list(requested)
    while todo:
        extra = todo.pop()
        if extra in seen:
            continue
        seen.add(extra)
        for spec in optional.get(extra, []):
            req = Requirement(spec)
            if req.name.lower() == "mlframe":
                todo.extend(req.extras)
            else:
                dists.add(req.name.lower().replace("_", "-"))
    return dists


def dry_run_entry_points(doc: Dict[Any, Any]) -> List[List[str]]:
    """``python -m mlframe...`` invocations of the workflow that carry ``--dry-run``, as argv lists (expressions read as ``nightly``)."""
    found: List[List[str]] = []
    for _, step in steps(doc):
        script = re.sub(r"\$\{\{.*?\}\}", "nightly", str(step.get("run", "")).replace("\\\n", " "))
        for line in script.splitlines():
            if "python -m mlframe" in line and "--dry-run" in line:
                argv = [tok.strip('"') for tok in line.split()]
                found.append(argv[argv.index("-m") + 1 :])
    return found
