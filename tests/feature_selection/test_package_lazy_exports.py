"""``import mlframe.feature_selection.<submodule>`` does not load the whole package, and every exported name still resolves to what the eager import bound."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import mlframe.feature_selection as fs

_INIT = Path(fs.__file__)

_CHILD_LIGHT = """
import json, sys
import mlframe.feature_selection as fs
heavy = [m for m in ("general", "filters", "wrappers", "mi", "hybrid_selector", "ace") if f"mlframe.feature_selection.{m}" in sys.modules]
import mlframe.feature_selection.forward_select as _submodule_first
import mlframe.feature_selection.compare_selectors
from mlframe.feature_selection import forward_select, compare_selectors
print(json.dumps({"heavy": heavy, "forward_select": type(forward_select).__name__, "compare_selectors": type(compare_selectors).__name__,
                  "dotted_import_as": type(_submodule_first).__name__}))
"""

_CHILD_RESOLVE = """
import json
import mlframe.feature_selection as fs
ns = {}
exec("from mlframe.feature_selection import *", ns)
out = {"star": sorted(n for n in fs.__all__ if n not in ns), "bad": [], "dir_missing": sorted(n for n in fs.__all__ if n not in dir(fs))}
for name in fs.__all__:
    obj = getattr(fs, name)
    out["bad"].append(name) if getattr(obj, "__module__", None) != fs._LAZY_EXPORTS[name] and name != "RFECV" and name != "OptimumSearch" and name != "VotesAggregation" else None
out["wrappers"] = [getattr(fs, n).__module__.split(".")[2] for n in ("RFECV", "OptimumSearch", "VotesAggregation")]
for name in ("filters", "wrappers", "general", "mi", "ace", "hybrid_selector"):
    out.setdefault("submodules", {})[name] = type(getattr(fs, name)).__name__
try:
    fs.no_such_name
except AttributeError:
    out["missing"] = "AttributeError"
print(json.dumps(out))
"""


def _run(code: str) -> dict:
    """Run ``code`` in a fresh interpreter and parse the JSON line it prints."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(_INIT.parents[2]), os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep)}
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600, check=False, env=env)
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def _init_tree() -> ast.Module:
    """The parsed package ``__init__``."""
    return ast.parse(_INIT.read_text(encoding="utf-8"))


def _literal(name: str) -> object:
    """The value of the module-level assignment ``name`` of the package ``__init__``, read without importing anything."""
    for node in _init_tree().body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(name)


def test_every_public_name_has_a_row_in_the_lazy_table_and_the_type_checking_block_agrees_with_it():
    """``__all__`` is covered by the name -> submodule table, and the ``TYPE_CHECKING`` imports (what mypy reads) name exactly the table's pairs."""
    table = _literal("_LAZY_EXPORTS")
    assert isinstance(table, dict)
    exported = _literal("__all__")
    assert sorted(set(exported) - set(table)) == []
    typed = {}
    for node in _init_tree().body:
        if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING":
            for stmt in node.body:
                assert isinstance(stmt, ast.ImportFrom) and stmt.module
                typed.update({alias.name: stmt.module for alias in stmt.names})
    assert typed == table


def test_importing_the_package_loads_none_of_the_heavy_submodules_and_a_name_shared_with_its_submodule_stays_the_function():
    """A fresh ``import mlframe.feature_selection`` leaves the heavy submodules unloaded; importing a submodule first still leaves ``forward_select`` the function, as the eager init did."""
    got = _run(_CHILD_LIGHT)
    assert got == {"heavy": [], "forward_select": "function", "compare_selectors": "function", "dotted_import_as": "function"}


def test_every_exported_name_resolves_to_its_defining_module_and_star_import_and_dir_list_them():
    """Each ``__all__`` name resolves to an object defined in the table's module, ``import *`` binds all of them, ``dir`` lists them, the formerly bound submodules are reachable."""
    got = _run(_CHILD_RESOLVE)
    assert got["star"] == [] and got["dir_missing"] == [] and got["bad"] == []
    assert got["wrappers"] == ["wrappers", "wrappers", "wrappers"]
    assert got["submodules"] == dict.fromkeys(("filters", "wrappers", "general", "mi", "ace", "hybrid_selector"), "module")
    assert got["missing"] == "AttributeError"
