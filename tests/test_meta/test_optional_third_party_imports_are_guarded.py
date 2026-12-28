"""A module-level import of a third-party package must be a hard dependency or be guarded.

``pip install mlframe`` installs only ``[project.dependencies]``; everything else lives in an extra. A module that does
``import catboost`` at the top of the file makes every importer of that module fail with a bare ``ModuleNotFoundError`` on a
core-only install, even when the code path in use never touches the extra.

The static check is ``py_ci_shared.optional_imports_guarded`` over the modules ``import mlframe`` reaches (the dynamic one,
which starts them with every extra's libraries unimportable, is ``tests/system/test_import_without_extras.py``). A guarded import is a ``try`` catching ``ImportError``,
``TYPE_CHECKING``, an availability flag, a function-level import or a line marked ``# optional-import-ok: <reason>``.
"""

from __future__ import annotations

from pathlib import Path

from py_ci_shared.optional_imports_guarded import assert_optional_imports_guarded

import pytest

from tests.test_meta._gates_pass import gates

pytestmark = pytest.mark.timeout(3600)  # the first test of the shared pass runs this worker's part of it

_REPO = Path(__file__).resolve().parents[2]

# Import name -> distribution for imports whose name differs from the distribution (llvmlite is numba's own hard requirement).
_NAME_MAP = {"llvmlite": "numba"}

# Packages that are the implementation namespace of one extra: modules under them may import that extra's libraries at module level.
_EXTRA_NAMESPACES = {"training/neural": ["torch", "lightning", "pytorch_lightning"]}


_optional_imports = gates.add(assert_optional_imports_guarded, _REPO, reachable_from=["mlframe"], name_map=_NAME_MAP, extra_namespaces=_EXTRA_NAMESPACES, min_files=1000)


def test_every_module_level_third_party_import_is_a_hard_dependency_or_guarded():
    """A module-level import of an extra-only package must be lazy or guarded so a core-only install can still import the module."""
    _optional_imports()
