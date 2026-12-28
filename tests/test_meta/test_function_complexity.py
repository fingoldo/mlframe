"""Blocking complexity ratchet: no new function over McCabe complexity 15, and the complex ones may not get worse.

Complexity is ruff's C901 number, keyed by ``path::Qual.name`` (py_ci_shared.function_complexity). The threshold is this codebase's measured distribution
(median 2, p90 9, p95 13, p99 30) read against the functions a reader actually struggles with, not a copied default. The baseline holds the functions over it
today, each a tracked refactor in audits/implemented/full_audit_2026-09-20/complexity_refactor.md; a refactor that lowers one must lower or drop its ceiling:
``python tests/test_meta/regen_baselines.py``.
"""

from __future__ import annotations

from pathlib import Path

from py_ci_shared._core.perfile import FileCheck, checked_per_file, run_check
from py_ci_shared.function_complexity import assert_complexity_does_not_grow, function_complexities, write_complexity_baseline

from tests.test_meta._gates_pass import gates
from tests.test_meta._repo_files import repo_files
from tests.test_meta._scan_guard import assert_scanned_enough

REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE = Path(__file__).resolve().parent / "_function_complexity_baseline.json"
LIMIT = 15  # mandatory gate; the target steps 15 -> 10 (see pyproject [tool.ruff.lint.mccabe])


def _src_files() -> list[Path]:
    """Production modules, minus frozen bench copies (the same set the function-length ratchet measures)."""
    files = sorted(p for p in repo_files(REPO_ROOT / "src") if "_benchmarks" not in p.parts and "_cpx36_baseline" not in p.parts)
    assert_scanned_enough(len(files), "src")
    return files


def _complexity_check() -> FileCheck:
    """The per-file form of :func:`_scan_complexity`."""
    return assert_complexity_does_not_grow.per_file(_src_files(), REPO_ROOT, BASELINE, limit=LIMIT, min_functions=5000)


@checked_per_file(_complexity_check)
def _scan_complexity() -> None:
    """Run the ratchet by itself."""
    run_check(_complexity_check())


_complexity = gates.add(_scan_complexity)


def test_functions_do_not_get_more_complex():
    """No function grows more complex than its baseline, and new ones stay under the limit."""
    _complexity()


def regenerate_baseline(path: Path = BASELINE) -> None:
    """Rewrite the complexity ceilings from the current tree. Called by ``regen_baselines.py``."""
    write_complexity_baseline(path, function_complexities(_src_files(), REPO_ROOT, limit=LIMIT)[0])
