"""Structural gates over the CI workflows, the install extras they use, uv.lock and text-mode ``open``.

Each test parses YAML/TOML (or runs the real tool) and asserts on structure or behaviour, never on prose.

* master CI runs must not be cancelled by a newer push, or no commit ever gets a completed run;
* every workflow's installed extras must be enough for ``import mlframe`` and for the entry points the workflow runs;
* a self-hosted runner executes repo code, so only a manual dispatch may reach it;
* uv.lock records pyutilz as a git commit from the branch pyproject names;
* no ``open()`` / ``Path.read_text`` / ``Path.write_text`` in src relies on the platform default encoding.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Set

import pytest
from py_ci_shared.ci_default_branch_never_cancelled import assert_ci_default_branch_never_cancelled
from py_ci_shared.ci_install_covers_entry_imports import assert_ci_install_covers_entry_imports

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - python < 3.11
    import tomli as tomllib  # type: ignore[no-redef]

from tests._workflow_files import REPO_ROOT, WORKFLOWS, expand_extras, load_workflow, pyproject, workflow_extras
from tests.test_meta._gates_pass import gates
from tests.test_meta._scan_guard import assert_scanned_enough

pytestmark = pytest.mark.timeout(3600)  # the first test of the shared pass runs this worker's part of it


def _all_workflows() -> List[Path]:
    """Every workflow file, failing closed when the directory is not where it should be."""
    files = sorted(WORKFLOWS.glob("*.yml"))
    assert_scanned_enough(len(files), "workflow files", minimum=10)
    return files


def _triggers(doc: Dict[Any, Any]) -> Set[str]:
    """The event names of a workflow (YAML 1.1 reads the ``on`` key as the boolean True)."""
    on = doc.get("on", doc.get(True))
    if isinstance(on, str):
        return {on}
    if isinstance(on, list):
        return set(on)
    return set(on)


def test_master_ci_runs_are_never_cancelled_by_a_newer_push() -> None:
    """Only pull_request events may cancel an in-progress CI run; a push to master must run to completion."""
    group = load_workflow("ci.yml")["concurrency"]
    cancel = group["cancel-in-progress"]
    if isinstance(cancel, bool):
        assert cancel is False
        return
    expr = str(cancel).strip()
    assert expr.startswith("${{") and expr.endswith("}}"), expr
    body = expr[3:-2].strip()
    assert body == "github.event_name == 'pull_request'", f"cancel-in-progress must be limited to pull_request, got {body!r}"


def test_workflow_install_extras_exist_in_pyproject() -> None:
    """Every extra a workflow installs is declared in pyproject.toml's optional-dependencies."""
    optional = pyproject()["project"]["optional-dependencies"]
    seen = 0
    for path in _all_workflows():
        for extra in workflow_extras(load_workflow(path.name)):
            if "${{" in extra or "$" in extra:
                continue
            seen += 1
            assert extra in optional, f"{path.name} installs unknown extra {extra!r}"
    assert seen >= 5, "no workflow installs any extra; the extras parser reads nothing"


def test_the_benchmark_workflow_installs_the_signal_extra_wavelet_code_needs() -> None:
    """The nightly benchmark installs the extras providing pywavelets (lazy wavelet arms) and the boosters its dry run imports."""
    optional = pyproject()["project"]["optional-dependencies"]
    provided = expand_extras(workflow_extras(load_workflow("fs-benchmark-nightly.yml")), optional)
    assert {"pywavelets", "catboost"} <= provided


_entry_imports = gates.add(assert_ci_install_covers_entry_imports, REPO_ROOT, min_files=10)


def test_every_workflow_installs_what_the_modules_it_runs_import() -> None:
    """The extras a job installs cover the module-level imports of each entry command (python -m, python script.py) and of the tests it starts."""
    _entry_imports()


def test_no_workflow_that_runs_on_a_master_push_cancels_its_own_master_runs() -> None:
    """Every workflow that fires on a push to master either cancels pull requests only or says why it may cancel."""
    assert_ci_default_branch_never_cancelled(REPO_ROOT, default_branches=["master"], min_files=10)


def test_self_hosted_runners_are_reachable_only_by_manual_dispatch() -> None:
    """A workflow with a self-hosted job fires on workflow_dispatch alone, never on push, pull_request or schedule."""
    checked = 0
    for path in _all_workflows():
        doc = load_workflow(path.name)
        for job in doc.get("jobs", {}).values():
            runs_on = job.get("runs-on")
            labels = runs_on if isinstance(runs_on, list) else [runs_on]
            if "self-hosted" in [str(label) for label in labels]:
                checked += 1
                assert _triggers(doc) == {"workflow_dispatch"}, f"{path.name} exposes a self-hosted runner to {_triggers(doc)}"
    assert checked >= 1, "no self-hosted job found; the GPU workflow moved or was renamed"


def test_uv_lock_records_pyutilz_as_a_pinned_commit_of_the_branch_pyproject_names() -> None:
    """uv.lock stores pyutilz as a 40-hex commit of the repository and branch in [tool.uv.sources]."""
    source = pyproject()["tool"]["uv"]["sources"]["pyutilz"]
    with open(REPO_ROOT / "uv.lock", "rb") as fh:
        lock = tomllib.load(fh)
    entries = [pkg for pkg in lock["package"] if pkg["name"] == "pyutilz"]
    assert len(entries) == 1
    git = entries[0]["source"]["git"]
    match = re.fullmatch(r"(?P<repo>[^?#]+)\?branch=(?P<branch>[^#]+)#(?P<sha>[0-9a-f]{40})", git)
    assert match, git
    assert match["repo"] == source["git"]
    assert match["branch"] == source["branch"]


def _ruff_cmd() -> List[str]:
    """Command prefix that runs the pinned ruff."""
    exe = shutil.which("ruff")
    return [exe] if exe else [sys.executable, "-m", "ruff"]


def test_no_text_mode_open_in_src_relies_on_the_platform_default_encoding() -> None:
    """ruff PLW1514 (unspecified-encoding) reports nothing under src/mlframe: text I/O names its encoding."""
    src = REPO_ROOT / "src" / "mlframe"
    assert_scanned_enough(len(list(src.rglob("*.py"))), "mlframe source files")
    proc = subprocess.run(
        [*_ruff_cmd(), "check", str(src), "--isolated", "--preview", "--select", "PLW1514", "--output-format", "concise"],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-1000:]
