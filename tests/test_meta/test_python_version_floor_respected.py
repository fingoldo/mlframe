"""Nothing in the tree may need a Python newer than the floor `pyproject.toml` advertises.

Two CI failures on the 3.9 shard turned out to be different instances of one class: a walrus operator in the subscript of an assignment TARGET (a 3.9 syntax
error, which made a whole module unimportable on a supported runtime) and a `__slots__` read that assumed `@dataclass(slots=True)` had applied, which on 3.9
silently yielded an EMPTY set and turned half the assertions around it into vacuous passes.

Both only surfaced because a shard happened to run that interpreter, and both are cheap to catch statically.
This pins the whole class instead of waiting for the next one.

Deliberately AST-based rather than grep: `match` and `tomllib` appear in comments, docstrings and string
literals all over a codebase that talks about them, and a text search cannot tell those from real uses.

A guarded use is not a finding. `import tomllib` inside a `try` with an `ImportError` handler is the
documented way to reach a 3.11 stdlib module from 3.9, and the tree already does that in four places.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

from tests.test_meta._shared_ast_cache import walk_cached
from tests.test_meta._gates_pass import pass_scan, tree_of

pytestmark = [pytest.mark.timeout(3600), pytest.mark.xdist_group("shared_gates")]

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SCANNED_ROOTS = ("src/mlframe", "tests")

# (module name, first version that ships it in the stdlib). Reaching these from the floor needs a fallback.
NEWER_STDLIB = {"tomllib": "3.11", "graphlib": "3.9"}

# Call keyword arguments that do not exist at the floor.
NEWER_CALL_KWARGS = {"zip": {"strict"}, "dataclass": {"slots", "kw_only"}}


def _python_floor() -> tuple[int, int]:
    """The (major, minor) floor declared by `requires-python` in pyproject.toml."""
    import re

    text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'requires-python\s*=\s*"[^0-9]*(\d+)\.(\d+)', text)
    assert match, "requires-python is missing from pyproject.toml, so there is no floor to check against"
    return int(match.group(1)), int(match.group(2))


def _python_files() -> list[pathlib.Path]:
    """Every Python file under the scanned roots."""
    return [path for root in SCANNED_ROOTS if (REPO_ROOT / root).exists() for path in sorted((REPO_ROOT / root).rglob("*.py"))]


def _guarded_import_lines(tree: ast.Module) -> set[int]:
    """Line numbers of imports the module reaches only behind an explicit guard.

    Two guard forms count, because both are correct and the tree uses both: a `try` whose handler catches ImportError, and an `if sys.version_info >= (...)` branch.
    The version check is the better of the two -- it says WHICH version the fallback is for instead of inferring it from a failed import -- so a check that
    recognised only the try/except form would have pushed authors toward the weaker one.
    """
    guarded: set[int] = set()

    for node in walk_cached(tree):
        if isinstance(node, ast.If) and any(isinstance(n, ast.Attribute) and n.attr == "version_info" for n in ast.walk(node.test)):
            for branch in (node.body, node.orelse):
                for stmt in branch:
                    for inner in ast.walk(stmt):
                        if isinstance(inner, (ast.Import, ast.ImportFrom)):
                            guarded.add(inner.lineno)

    for node in walk_cached(tree):
        if not isinstance(node, ast.Try):
            continue
        handles_import_error = any(handler.type is None or any(isinstance(n, ast.Name) and n.id in {"ImportError", "ModuleNotFoundError"} for n in ast.walk(handler.type)) for handler in node.handlers)
        if not handles_import_error:
            continue
        for stmt in node.body:
            for inner in ast.walk(stmt):
                if isinstance(inner, (ast.Import, ast.ImportFrom)):
                    guarded.add(inner.lineno)
    return guarded


def _walrus_target_lines(tree: ast.Module) -> list[int]:
    """Line numbers of assignments with a walrus inside a target."""
    lines = []
    for node in walk_cached(tree):
        if not isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            for inner in ast.walk(target):
                if isinstance(inner, ast.NamedExpr):
                    lines.append(node.lineno)
    return lines


def _unguarded_newer_imports(tree: ast.Module) -> list[tuple[int, str]]:
    """``(line, module)`` of each unguarded import of a module listed in NEWER_STDLIB."""
    guarded = _guarded_import_lines(tree)
    found = []
    for node in walk_cached(tree):
        names = [a.name for a in node.names] if isinstance(node, ast.Import) else ([node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
        for name in names:
            root_name = (name or "").split(".")[0]
            if root_name in NEWER_STDLIB and node.lineno not in guarded:
                found.append((node.lineno, root_name))
    return found


def _newer_call_keywords(tree: ast.Module) -> list[tuple[int, str, str]]:
    """``(line, function, keyword)`` of each literal call keyword listed in NEWER_CALL_KWARGS."""
    found = []
    for node in walk_cached(tree):
        if not isinstance(node, ast.Call):
            continue
        fname = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
        for kw in node.keywords:
            if kw.arg and kw.arg in NEWER_CALL_KWARGS.get(fname, set()):
                found.append((node.lineno, fname, kw.arg))
    return found


def _check_file(path: pathlib.Path) -> dict | None:
    """What the tests below need from one file, or None when there is nothing to read."""
    try:
        # The governed process-wide cache first; a file it cannot parse is parsed again here, so a syntax error still names its line.
        tree = tree_of(path)
    except SyntaxError as exc:
        return {"broken": f"{exc.lineno}: {exc.msg}"}
    except UnicodeDecodeError:
        return None
    except FileNotFoundError:
        # Gone between the glob and the read: test_progress_xdist_plugin_conflict writes and deletes a probe
        # file in this directory, and under -n 4 this walk met it half-way. A file that no longer exists has
        # no import to check.
        return None
    return {
        "walrus": _walrus_target_lines(tree),
        "match": [node.lineno for node in walk_cached(tree) if node.__class__.__name__ == "Match"],
        "imports": _unguarded_newer_imports(tree),
        "kwargs": _newer_call_keywords(tree),
    }


_SCAN = pass_scan(_python_files, _check_file)


def _found(key: str):
    """``(repo-relative path, value)`` for every scanned file that has ``key``."""
    for path, result in _SCAN.results().items():
        if result and key in result:
            yield path.relative_to(REPO_ROOT).as_posix(), result[key]


def test_every_module_in_the_tree_parses():
    """A module that will not parse is not merely untested -- it is unimportable wherever it lands.

    The slugify meta test AST-walks the tree and fails on anything it cannot read, so an unparseable module
    takes an unrelated test down with it rather than reporting itself.
    """
    broken = [f"{rel}:{where}" for rel, where in _found("broken")]
    assert not broken, "modules that do not parse:\n  " + "\n  ".join(broken)


def test_no_walrus_in_an_assignment_target_subscript():
    """`cols[name := x] = v` is a syntax error on 3.9, so the module cannot even be imported there.

    It parses on 3.10+, which is exactly why it reached master: every local check and most shards accept it.
    """
    offenders = [f"{rel}:{line}" for rel, lines in _found("walrus") for line in lines]
    assert not offenders, "walrus inside an assignment-target subscript (3.9 SyntaxError):\n  " + "\n  ".join(offenders)


def test_no_match_statement_below_the_floor():
    """`match` is 3.10 syntax; below that floor it is a parse error for the whole module."""
    if _python_floor() >= (3, 10):
        pytest.skip("the declared floor is 3.10 or newer, so match statements are fine")
    offenders = [f"{rel}:{line}" for rel, lines in _found("match") for line in lines]
    assert not offenders, "match statements below the declared Python floor:\n  " + "\n  ".join(offenders)


def test_no_unguarded_import_of_a_newer_stdlib_module():
    """Reaching a stdlib module the floor does not ship needs an ImportError fallback, not a bare import."""
    floor = _python_floor()
    offenders = [
        f"{rel}:{line}: {name} needs {NEWER_STDLIB[name]}"
        for rel, imports in _found("imports")
        for line, name in imports
        if tuple(int(p) for p in NEWER_STDLIB[name].split(".")) > floor
    ]
    assert not offenders, "unguarded imports of a stdlib module newer than the floor:\n  " + "\n  ".join(offenders)


def test_no_call_keyword_newer_than_the_floor():
    """`zip(strict=)` and `@dataclass(slots=/kw_only=)` are 3.10+; below that they raise TypeError at runtime.

    `_training_context.py` reaches `slots=True` correctly, by building the keyword dict behind a version
    check, which is invisible to this scan precisely because it is not a literal keyword in the call.
    """
    if _python_floor() >= (3, 10):
        pytest.skip("the declared floor is 3.10 or newer")
    offenders = [f"{rel}:{line}: {fname}({arg}=...)" for rel, calls in _found("kwargs") for line, fname, arg in calls]
    assert not offenders, "call keywords newer than the declared Python floor:\n  " + "\n  ".join(offenders)
