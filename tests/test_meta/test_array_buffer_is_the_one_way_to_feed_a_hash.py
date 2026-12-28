"""No production module hashes an array through ``np.ascontiguousarray(a).data``, which raises on datetime64 and timedelta64.

``mlframe._array_buffer.array_buffer`` is the one way to feed an array to a hash; what it returns is tested in ``tests/training/composite/cache/test_array_buffer_digests.py``.
"""

from __future__ import annotations

import re
from pathlib import Path

from py_ci_shared._core.scan import ParsedFile

from tests.test_meta._gates_pass import add_scan, universal_newlines
from tests.test_meta._repo_files import repo_files

REPO_ROOT = Path(__file__).resolve().parents[2]

_BROKEN_FORM = re.compile(r"np\.ascontiguousarray\([^()]*\)\.data")


def _source_files() -> list[Path]:
    """Production modules. Benchmarks are exempt: several deliberately keep an ``_old_hash`` to measure the new one against."""
    return [p for p in repo_files(REPO_ROOT / "src") if "_benchmarks" not in p.as_posix() and p.name != "_array_buffer.py"]


def _broken_lines(parsed: ParsedFile) -> list[int]:
    """The lines of one file that spell the form out, comments aside."""
    if ".data" not in parsed.source:
        return []
    lines = enumerate(universal_newlines(parsed.source).split("\n"), 1)
    return [number for number, line in lines if not line.lstrip().startswith("#") and _BROKEN_FORM.search(line)]


_hashed_through_data = add_scan(_source_files, _broken_lines)


def test_no_production_module_feeds_a_hash_through_data():
    """Twenty copies of a cache-key rule is what made one broken copy invisible: the helper only helps while it is the thing being called."""
    found = _hashed_through_data()
    assert len(found) > 1000, f"only {len(found)} modules read"
    offenders = [f"{path.relative_to(REPO_ROOT).as_posix()}:{line}" for path, lines in found.items() for line in lines]
    assert offenders == [], "these raise on datetime64/timedelta64; use mlframe._array_buffer.array_buffer:\n  " + "\n  ".join(offenders)
