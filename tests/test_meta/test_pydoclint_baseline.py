"""pydoclint (docstring versus signature consistency, ``--style=google``, the project's ``[tool.pydoclint]`` options) is blocking.

The baseline is empty and ``_pydoclint_baseline.json`` is on the zero-tolerance list, so any finding fails the build; the
same command runs as the ``pydoclint`` pre-commit hook. The invocation must match that hook: the earlier version of this
test ran pydoclint without ``--style=google`` and so tracked about a thousand findings in a style nothing else used.

Accepting a finding on purpose means adding it to the baseline with a note, and the zero-tolerance list then has to be
amended in the same change::

    pytest tests/test_meta/test_pydoclint_baseline.py --refresh-pydoclint-baseline
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from py_ci_shared.baseline_ratchet import Baseline

from tests.test_meta._scan_guard import assert_scanned_enough

TEST_META_DIR = Path(__file__).resolve().parent
REPO_ROOT = TEST_META_DIR.parent.parent
SRC_DIR = REPO_ROOT / "src" / "mlframe"

_FINDING_RE = re.compile(r"^\s+(\d+): (DOC\d+): (.*)$")
_SYMBOL_RE = re.compile(r"`([^`]+)`")
REFRESH_FLAG = "--refresh-pydoclint-baseline"


def _shards() -> list[list[str]]:
    """``src/mlframe`` split into path lists of about equal file count, one pydoclint process each.

    pydoclint checks every file on its own, so the union of the shards' reports is the report of one run over the whole tree (the same options come
    from ``[tool.pydoclint]``). The loose modules of the package directory form one shard on their own; each subpackage goes whole into the lightest shard.
    """
    n_shards = max(1, min(4, (os.cpu_count() or 2) // 2))
    subpackages = sorted((d for d in SRC_DIR.iterdir() if d.is_dir() and d.name != "__pycache__"), key=lambda d: -sum(1 for _ in d.rglob("*.py")))
    shards: list[list[str]] = [[] for _ in range(n_shards)]
    weights = [0] * n_shards
    loose = sorted(SRC_DIR.glob("*.py"))
    shards[0].extend(f"src/mlframe/{f.name}" for f in loose)
    weights[0] += len(loose)
    for sub in subpackages:
        lightest = weights.index(min(weights))
        shards[lightest].append(f"src/mlframe/{sub.name}")
        weights[lightest] += sum(1 for _ in sub.rglob("*.py"))
    return [shard for shard in shards if shard]


def _run_pydoclint_shard(pydoclint_exe: str, paths: list[str]) -> str:
    """The text report of one ``pydoclint --style=google`` run over *paths* (it writes to stderr)."""
    proc = subprocess.run([pydoclint_exe, "--style=google", *paths], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    report = proc.stdout + proc.stderr
    assert report.strip(), f"pydoclint invocation over {paths} produced no output at all (rc={proc.returncode})"
    return report


def _run_pydoclint() -> dict[str, str]:
    """Run ``pydoclint --style=google src/mlframe`` (the invocation of the pre-commit hook and CI) and parse its text report into ``{path::symbol:code: message}``.

    Keyed on the function/class the message names, not the line: a line number goes stale on any edit above the
    docstring, which reported every moved finding as new. A symbol with the same code twice in one file gets ``#2``.

    pydoclint prints every scanned file's path unconditionally (even with zero findings) followed by an
    indented ``LINE: CODE: message`` line per violation, so only the indented lines are findings; the most
    recent unindented, non-"Skipping" line is the file the following findings belong to.
    """
    import shutil

    pydoclint_exe = shutil.which("pydoclint")
    if pydoclint_exe is None:
        # console-script entry point, not a runnable `python -m pydoclint` package.
        pydoclint_exe = str(Path(sys.executable).with_name("pydoclint"))
    shards = _shards()
    with ThreadPoolExecutor(max_workers=len(shards)) as pool:  # the threads only wait for their child processes
        report = "\n".join(pool.map(lambda shard: _run_pydoclint_shard(pydoclint_exe, shard), shards))
    found: dict[str, str] = {}
    current_file: str | None = None
    scanned = 0
    for line in report.splitlines():
        if line.startswith("Skipping files"):
            continue
        match = _FINDING_RE.match(line)
        if match:
            _line_no, code, message = match.groups()
            symbol = _SYMBOL_RE.search(message)
            base = f"{current_file}::{symbol.group(1) if symbol else '?'}:{code}"
            key, n = base, 1
            while key in found:
                n += 1
                key = f"{base}#{n}"
            found[key] = message.strip()
        elif line.strip() and not line.startswith(" "):
            current_file = line.strip().replace("\\", "/")
            scanned += 1
    assert_scanned_enough(scanned, "src/mlframe (files in the pydoclint report)")
    return found


def test_the_pydoclint_shards_cover_every_module_exactly_once() -> None:
    """Each ``.py`` file under ``src/mlframe`` falls in exactly one shard, so the merged report is the report of a single run over the tree."""
    seen: list[Path] = []
    for shard in _shards():
        for entry in shard:
            path = REPO_ROOT / entry
            seen.extend(sorted(path.rglob("*.py")) if path.is_dir() else [path])
    expected = sorted(SRC_DIR.rglob("*.py"))
    assert len(seen) == len(set(seen)), "a module is in two shards"
    assert sorted(set(seen)) == expected, f"modules in no shard: {sorted(set(expected) - set(seen))[:5]}"


def regenerate_baseline(path: Path = TEST_META_DIR / "_pydoclint_baseline.json") -> None:
    """Rewrite the pydoclint baseline from today's findings, for ``regen_baselines.py``."""
    Baseline("_pydoclint_baseline", directory=str(TEST_META_DIR), refresh_command=f"pytest tests/test_meta/test_pydoclint_baseline.py {REFRESH_FLAG}").regenerate(_run_pydoclint())


def test_no_new_pydoclint_findings() -> None:
    """A docstring/signature mismatch absent from the frozen baseline fails the build."""
    baseline = Baseline("_pydoclint_baseline", directory=str(TEST_META_DIR), refresh_command=f"pytest tests/test_meta/test_pydoclint_baseline.py {REFRESH_FLAG}")
    found = _run_pydoclint()
    if REFRESH_FLAG in sys.argv:
        baseline.regenerate(found)
        return
    assert (
        baseline.enforce(
            found,
            label="pydoclint baseline",
            guidance="Fix the docstring (preferred), or if pydoclint is flagging a correct terse docstring per this repo's own style, add it with a note.",
        )
        == 0
    )
