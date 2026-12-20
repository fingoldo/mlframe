"""No run debris may be tracked at the repository root or under a scratch directory.

Ad-hoc runs leave ``*.log`` / ``*.db`` / ``*.tmp`` files in the working directory, which for a shell opened at the
checkout is the repo root, and a later ``git add -A`` commits them. The same holds for ``scratchpad/`` notes and the
per-combo logs ``tests/training/run_fuzz_10k.py`` writes under ``_fuzz_child_logs/``. ``.gitignore`` keeps them out of
``git add``; this gate keeps them out of the index.
"""

from __future__ import annotations

import os
import subprocess  # nosec B404 - runs git against this repo, no external input
from pathlib import PurePosixPath
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

JUNK_ROOT_SUFFIXES = {".log", ".db", ".tmp"}
JUNK_DIR_NAMES = {"scratchpad", "_fuzz_child_logs"}
# Tracked paths that are allowed despite matching a rule above (repo-relative, posix). Keep this short; add a reason per entry.
ALLOWED: frozenset[str] = frozenset()

_GIT_ENV = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}  # a hook's GIT_DIR/GIT_INDEX_FILE must not steer the child git


def _tracked_files() -> list[str]:
    """Every path git tracks, repo-relative with forward slashes."""
    proc = subprocess.run(  # nosec B603 B607 - fixed argv, no shell
        ["git", "ls-files", "--full-name"], capture_output=True, text=True, cwd=str(REPO_ROOT), env=_GIT_ENV, check=True
    )
    return [line for line in proc.stdout.splitlines() if line]


def find_junk(paths: list[str]) -> list[str]:
    """Return the paths among ``paths`` that are root-level log/db/tmp files or live under a scratch directory, minus ``ALLOWED``."""
    bad: list[str] = []
    for path in paths:
        if path in ALLOWED:
            continue
        p = PurePosixPath(path)
        if len(p.parts) == 1 and p.suffix.lower() in JUNK_ROOT_SUFFIXES:
            bad.append(path)
        elif JUNK_DIR_NAMES.intersection(p.parts[:-1]):
            bad.append(path)
    return bad


def test_finder_flags_each_junk_shape() -> None:
    """The matcher catches root debris and scratch directories and leaves ordinary paths alone."""
    sample = ["a.log", "x.db", "t.tmp", "scratchpad/n.md", "tests/training/_fuzz_child_logs/a.log", "src/pkg/mod.py", "audits/run.log", "README.md"]
    assert find_junk(sample) == ["a.log", "x.db", "t.tmp", "scratchpad/n.md", "tests/training/_fuzz_child_logs/a.log"]


def test_no_junk_tracked() -> None:
    """No tracked root-level .log/.db/.tmp file and nothing under scratchpad/ or _fuzz_child_logs/."""
    bad = find_junk(_tracked_files())
    assert not bad, f"junk is tracked (git rm it, or add it to ALLOWED with a reason): {bad[:20]}"
