"""pydoclint (docstring versus signature consistency, ``--style=google``, the project's ``[tool.pydoclint]`` options) is blocking.

The baseline is empty and ``_pydoclint_baseline.json`` is on the zero-tolerance list, so any finding fails the build; the
same command runs as the ``pydoclint`` pre-commit hook. The invocation must match that hook: the earlier version of this
test ran pydoclint without ``--style=google`` and so tracked about a thousand findings in a style nothing else used.

Accepting a finding on purpose means adding it to the baseline with a note, and the zero-tolerance list then has to be
amended in the same change::

    pytest tests/test_meta/test_pydoclint_baseline.py --refresh-pydoclint-baseline
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from py_ci_shared._core.cache_files import read_cache_json, user_cache_dir, write_cache_json
from py_ci_shared.baseline_ratchet import Baseline

from tests.test_meta._repo_files import repo_files
from tests.test_meta._scan_guard import assert_scanned_enough

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib  # type: ignore[no-redef]

TEST_META_DIR = Path(__file__).resolve().parent
REPO_ROOT = TEST_META_DIR.parent.parent
SRC_DIR = REPO_ROOT / "src" / "mlframe"

_FINDING_RE = re.compile(r"^\s+(\d+): (DOC\d+): (.*)$")
_SYMBOL_RE = re.compile(r"`([^`]+)`")
REFRESH_FLAG = "--refresh-pydoclint-baseline"
_FILES_PER_RUN = 150  # Windows allows 32,767 characters in a command line


def _shards() -> list[list[str]]:
    """``src/mlframe`` split into file lists of about equal size, one pydoclint process each.

    pydoclint checks every file on its own, so the union of the shards' reports is the report of one run over the whole tree (the same options come
    from ``[tool.pydoclint]``).
    """
    n_shards = max(1, min(4, (os.cpu_count() or 2) // 2))
    total = sum(1 for _ in SRC_DIR.rglob("*.py"))
    # A unit is a directory no bigger than half a shard, else its children: one subpackage can hold half the tree (feature_selection: 1731 of 3619
    # modules), and a whole-subpackage shard then sets the wall time for the run. Directories keep the command line short.
    units: list[Path] = []
    todo = [SRC_DIR]
    while todo:
        node = todo.pop()
        if node.is_dir() and node.name != "__pycache__" and sum(1 for _ in node.rglob("*.py")) > total // (2 * n_shards):
            todo.extend(node.iterdir())
        elif (node.is_dir() and node.name != "__pycache__") or node.suffix == ".py":
            units.append(node)
    shards: list[list[str]] = [[] for _ in range(n_shards)]
    weights = [0] * n_shards
    for unit in sorted(units, key=lambda u: -sum(1 for _ in (u.rglob("*.py") if u.is_dir() else [u]))):
        lightest = weights.index(min(weights))
        shards[lightest].append(unit.relative_to(REPO_ROOT).as_posix())
        weights[lightest] += sum(1 for _ in (unit.rglob("*.py") if unit.is_dir() else [unit]))
    return [shard for shard in shards if shard]


def _run_pydoclint_shard(pydoclint_exe: str, paths: list[str]) -> str:
    """The text report of one ``pydoclint --style=google`` run over *paths* (it writes to stderr)."""
    proc = subprocess.run([pydoclint_exe, "--style=google", *paths], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    report = proc.stdout + proc.stderr
    assert report.strip(), f"pydoclint invocation over {paths} produced no output at all (rc={proc.returncode})"
    return report


def _digests() -> dict[str, str]:
    """``{module below the repository: digest of its bytes}`` for every module of the package."""
    return {path.relative_to(REPO_ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()[:32] for path in repo_files(SRC_DIR)}


def _clean_list() -> Path:
    """Where the digests of the modules without a finding are kept: one file for each version and configuration of pydoclint."""
    options = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")).get("tool", {}).get("pydoclint", {})
    told_by = json.dumps([importlib.metadata.version("pydoclint"), sys.version_info[:2], options], sort_keys=True)
    return user_cache_dir("mlframe", "pydoclint") / f"{hashlib.sha256(told_by.encode()).hexdigest()}.json"


def _known_clean(clean_list: Path) -> set[str]:
    """The digests in *clean_list*; none when it cannot be read."""
    try:
        return set(read_cache_json(clean_list))
    except (OSError, ValueError, TypeError):  # best-effort: without the list every module is checked
        return set()


def _shards_of(files: list[str]) -> list[list[str]]:
    """*files* for as many runs of pydoclint as pay off; most of the package goes by folder."""
    if len(files) > 4 * _FILES_PER_RUN:
        return _shards()
    return [files[start : start + _FILES_PER_RUN] for start in range(0, len(files), _FILES_PER_RUN)]


def _run_pydoclint() -> dict[str, str]:
    """Run ``pydoclint --style=google src/mlframe`` (the invocation of the pre-commit hook and CI) and parse its text report into ``{path::symbol:code: message}``.

    Keyed on the function/class the message names, not the line: a line number goes stale on any edit above the
    docstring, which reported every moved finding as new. A symbol with the same code twice in one file gets ``#2``.

    pydoclint prints every scanned file's path unconditionally (even with zero findings) followed by an indented ``LINE: CODE: message`` line per violation, so only
    the indented lines are findings; the most recent unindented, non-"Skipping" line is the file the following findings belong to.

    A module is checked by itself, so one whose bytes were found clean before, by this version with these options, is not checked again.
    """
    digests, clean_list = _digests(), _clean_list()
    clean = _known_clean(clean_list)
    unknown = sorted(name for name, digest in digests.items() if digest not in clean)
    pydoclint_exe = shutil.which("pydoclint")
    if pydoclint_exe is None:
        # console-script entry point, not a runnable `python -m pydoclint` package.
        pydoclint_exe = str(Path(sys.executable).with_name("pydoclint"))
    shards = _shards_of(unknown)
    with ThreadPoolExecutor(max_workers=max(1, len(shards))) as pool:  # the threads only wait for their child processes
        report = "\n".join(pool.map(lambda shard: _run_pydoclint_shard(pydoclint_exe, shard), shards))
    found: dict[str, str] = {}
    current_file: str | None = None
    scanned: set[str] = set()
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
            scanned.add(current_file)
    missed = [name for name in unknown if name not in scanned]
    assert not missed, f"pydoclint did not report on {len(missed)} module(s) it was given: {missed[:5]}"
    assert_scanned_enough(len(digests), "src/mlframe (files in the pydoclint report)")
    faulty = {key.partition("::")[0] for key in found}
    try:
        write_cache_json(clean_list, sorted(digest for name, digest in digests.items() if name not in faulty))
    except OSError:  # best-effort: the next run checks every module again
        pass
    return found


def test_a_changed_module_is_checked_again(tmp_path, monkeypatch) -> None:
    """Only modules whose bytes are not on the list are handed to pydoclint, and one with a finding never gets on it."""
    clean_list, given = tmp_path / "clean.json", []
    contents = {"src/a.py": "1", "src/b.py": "2"}

    def report(_exe: str, paths: list[str]) -> str:
        """What pydoclint would print: one finding, in ``b.py`` while it holds its first text."""
        given.append(paths)
        return "\n".join(path + ("\n    3: DOC101: Function `f`: bad" if contents[path] == "2" else "") for path in paths)

    for name, value in {
        "_digests": lambda: dict(contents),
        "_clean_list": lambda: clean_list,
        "_run_pydoclint_shard": report,
        "assert_scanned_enough": lambda *_: None,
    }.items():
        monkeypatch.setitem(globals(), name, value)
    assert list(_run_pydoclint()) == ["src/b.py::f:DOC101"]
    assert list(_run_pydoclint()) == ["src/b.py::f:DOC101"]
    contents["src/b.py"] = "3"
    assert _run_pydoclint() == _run_pydoclint() == {}
    assert given == [["src/a.py", "src/b.py"], ["src/b.py"], ["src/b.py"]]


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
