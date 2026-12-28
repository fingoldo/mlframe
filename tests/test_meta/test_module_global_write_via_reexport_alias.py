"""A private ALL_CAPS module global is written through the module that defines it, not through one that re-exports the name.

``_sel._X = v`` on a facade rebinds the facade's copy and the code that reads the sibling's global never sees it (2026-07-18,
``_gpu_resident_radix_ktc.py``). The scan is ``py_ci_shared.global_write_via_reexport_alias``; a ``# nosemgrep:`` comment of the semgrep rule of the
same name is honoured.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from py_ci_shared.global_write_via_reexport_alias import assert_global_write_via_reexport_alias

from tests.test_meta._gates_pass import gates
from tests.test_meta._repo_files import imported_package_dir

pytestmark = pytest.mark.timeout(3600)  # the first test of the shared pass runs this worker's part of it

_SRC = Path(__file__).resolve().parents[2] / "src" / "mlframe"
_IMPORTED = imported_package_dir()

_gate = gates.add(
    assert_global_write_via_reexport_alias, _SRC, flag_unbound=True, accept_lines=("nosemgrep: module-global-write-via-reexport-alias",), min_files=500
)


def test_no_module_global_write_via_reexport_alias():
    """A write to a module global targets the module that defines it."""
    _gate()


def test_gate_audits_this_checkout_not_a_sibling_worktree():
    """The source scans read this checkout's package, so ``import mlframe`` must resolve to it."""
    assert _IMPORTED == _SRC, f"`import mlframe` resolves to {_IMPORTED}, not this checkout's {_SRC}"
