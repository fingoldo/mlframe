"""A Python ``for`` loop that issues several small cupy calls per iteration is launch-bound and is on the reviewed baseline or batched.

The old pair-floor code looped ``for p in range(n_pairs)`` and called ``cp.bincount`` / ``cp.sum`` / ``cp.where`` / ``cp.log`` for every pair: tens of thousands of kernel launches, each
doing microseconds of work, so the wall time is the launch latency and not the arithmetic. The fix is one batched kernel over all iterations (a grid dimension instead of the Python
loop) or a vectorised expression over a stacked array.

Detector (AST, no cupy or mlframe import at test time). In modules that mention cupy, a ``for`` loop (not ``while``) whose iterable is not a small literal ``range`` (bound <= 16) or a
literal tuple/list of at most 16 items is examined. The cupy calls counted for the loop are:

1. direct calls through a cupy alias in the loop body (``cp``, ``cupy``, ``xp``, any ``import cupy as X`` alias), nested loops included;
2. bare calls to names imported from cupy (``from cupy import bincount, sum as csum``);
3. one level of callees: a call in the loop body whose target is a function defined in the same module, or imported from an mlframe module (``from mlframe.x import f``, a relative
   ``from .x import f``, a re-export through a package ``__init__``, or ``import mlframe.x as m; m.f()``). Callees are followed up to ``_CALL_DEPTH`` levels (loop, callee, callee of callee); ``self.f`` and ``cls.f`` resolve to a method of the same module.

The loop is flagged when the count is at least 3, or at least 2 when one of them is a data-size-dependent routine (bincount, unique, argsort, sort, where, searchsorted, cumsum).
Loops whose bound is small by construction (``range(nd)``, degrees, streams) are skipped only when the bound is a literal; others are reviewed by hand.

Severity. A chunk or tile loop (a 3-argument ``range(start, stop, step)``, or a bound or iterable whose name ends in chunk/tile/block, optionally plural) is reported with severity
``low`` instead of ``high``. ``low`` hits are baselined and fail the test like any other new hit; the tag only tells the reviewer which worklist entries to take first.

Budget-sized blocks are accepted. A 3-argument ``range`` whose step is a block/chunk name assigned (alone or in a tuple unpacking) from a run-time expression (a memory budget or a division, not a literal) is not reported:
its block is sized to the device memory budget, so each iteration already batches over the block and the iteration count is bounded by that budget. A literal block size, or a plain
chunk parameter, is still reported as ``low``.

Known limitations (findings A3, A4 and B2 in ``audits/tiny_cupy_detector_2026-10-19``): calls through attribute receivers other than ``self``, ``cls`` or a
module alias are not followed; a loop with a single cupy call per iteration is not flagged even over a huge range; cupy operator launches
(``a[p] * b[p]``) are not counted; a once-only branch inside the loop still counts (a known false positive, reviewed through the baseline).

Benchmark scripts under ``_benchmarks`` are skipped: their loops time launches on purpose.

The baseline is a worklist of launch-bound loops for future optimisation, not a verdict: some loops run a handful of iterations in practice. A new loop outside the baseline fails the
test, and a baseline entry whose loop is gone fails too, so the list only shrinks.
"""

from __future__ import annotations

import ast
import functools
import orjson
from pathlib import Path

import pytest

from tests.test_meta._scan_guard import assert_scanned_enough
from collections.abc import Callable

from tests.test_meta._shared_ast_cache import parsed_ast, walk_statements
from tests.test_meta._one_pass import one_pass

SRC_ROOT = Path(__file__).resolve().parents[2] / "src" / "mlframe"
BASELINE = Path(__file__).with_name("_tiny_cupy_loops_baseline.json")

_CUPY_ROOTS = {"cp", "cupy", "xp"}
_HEAVY = {"bincount", "unique", "argsort", "sort", "where", "searchsorted", "cumsum"}
#: A touch of the custom-kernel compile/launch machinery itself: unlike a library op, launching an actual RawKernel/RawModule
#: already IS the "batch it into one kernel" fix this check wants, so a few bookkeeping calls around it (upload, read the
#: result back) are not the launch-bound anti-pattern - raise the tolerance instead of flagging them the same as plain
#: library calls.
_KERNEL_TOUCH = {"RawModule", "RawKernel", "get_function"}
_SMALL_RANGE = 16
_CHUNK_SUFFIXES = ("chunk", "chunks", "tile", "tiles", "block", "blocks")
_PKG = "mlframe"
#: How many levels of calls a loop body is followed through (loop -> callee -> callee of callee).
_CALL_DEPTH = 2


def _is_small_literal_loop(loop: ast.For) -> bool:
    """True when the iterable is ``range(<int literal <= 16>)`` or a literal tuple/list of at most 16 items."""
    it = loop.iter
    if isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range" and it.args:
        last = it.args[0] if len(it.args) == 1 else it.args[1]
        return isinstance(last, ast.Constant) and isinstance(last.value, int) and last.value <= _SMALL_RANGE
    if isinstance(it, (ast.Tuple, ast.List)):
        return len(it.elts) <= _SMALL_RANGE
    return False


def _is_chunk_loop(loop: ast.For) -> bool:
    """True for a 3-argument ``range`` or a bound/iterable whose name ends in chunk/tile/block (see the module docstring for the severity policy)."""
    it = loop.iter
    if isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range" and it.args:
        if len(it.args) == 3:
            return True
        bound = it.args[-1]
    else:
        bound = it
    if isinstance(bound, ast.Name):
        name = bound.id
    elif isinstance(bound, ast.Attribute):
        name = bound.attr
    else:
        name = ""
    return name.lower().endswith(_CHUNK_SUFFIXES)


def _is_budget_block_loop(loop: ast.For, scope: ast.AST) -> bool:
    """True for a 3-argument ``range(0, n, block)`` whose step name ends in block/chunk and is assigned in ``scope`` from a run-time expression (a memory budget, a division), not a literal.

    Such a block is sized to fit the device memory budget, so the loop runs as many iterations as the budget allows and each one already batches its work over the block's columns or rows.
    The gate accepts it without a baseline entry; a block size that is a literal constant, or a loop whose step is not a block name, is still counted as before.
    """
    it = loop.iter
    if not (isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range" and len(it.args) == 3):
        return False
    step = it.args[2]
    if not isinstance(step, ast.Name) or not step.id.lower().endswith(_CHUNK_SUFFIXES):
        return False
    for node in ast.walk(scope):
        if isinstance(node, ast.Assign) and any(_binds_name(t, step.id) for t in node.targets):
            if not _is_literal(node.value):
                return True
    return False


def _is_literal(value: ast.AST) -> bool:
    """True for a constant or a tuple/list of constants (``64`` or ``(64, 8)``): a block size fixed in the source, not sized at run time."""
    if isinstance(value, ast.Constant):
        return True
    return isinstance(value, (ast.Tuple, ast.List)) and all(_is_literal(e) for e in value.elts)


def _binds_name(target: ast.AST, name: str) -> bool:
    """True when the assignment target ``target`` binds ``name``: the name itself or an element of a tuple/list unpacking (``block, pblock = budget_search(...)``)."""
    if isinstance(target, ast.Name):
        return target.id == name
    if isinstance(target, (ast.Tuple, ast.List)):
        return any(_binds_name(e, name) for e in target.elts)
    return False


def _cupy_names(tree: ast.AST) -> "tuple[set[str], set[str]]":
    """``(attribute roots, bare names)``: aliases bound to the cupy module, and names imported from it."""
    roots = set(_CUPY_ROOTS)
    bare: set[str] = set()
    for node in walk_statements(tree):  # imports are statements
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "cupy" or alias.name.startswith("cupy."):
                    roots.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module and (node.module == "cupy" or node.module.startswith("cupy.")):
            bare.update(alias.asname or alias.name for alias in node.names)
    return roots, bare


def _cupy_calls(stmts: list, roots: set, bare: set) -> "list[str]":
    """Names of every cupy call (attribute or bare imported name) inside ``stmts``, nested nodes included."""
    names: list[str] = []
    for stmt in stmts:
        for node in ast.walk(stmt):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id in roots:
                names.append(func.attr)
            elif isinstance(func, ast.Name) and func.id in bare:
                names.append(func.id)
    return names


def _import_target(node: ast.ImportFrom, pkg: "tuple[str, ...] | None") -> "tuple[str, ...] | None":
    """Package-relative module parts an ``ImportFrom`` points at, or None when it does not point into mlframe."""
    if node.level == 0:
        mod = node.module or ""
        if mod != _PKG and not mod.startswith(_PKG + "."):
            return None
        return tuple(mod.split("."))[1:]
    if pkg is None or node.level - 1 > len(pkg):
        return None
    base = pkg[: len(pkg) - (node.level - 1)]
    return base + tuple(node.module.split(".")) if node.module else base


def _call_refs(stmts: list) -> "list[tuple]":
    """Outgoing call references in ``stmts``: ``("name", f)`` for ``f(...)`` and ``("attr", base, attr)`` for ``base.attr(...)``; resolved later against a module summary."""
    refs: list[tuple] = []
    for stmt in stmts:
        for node in ast.walk(stmt):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Name):
                refs.append(("name", func.id))
            elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                refs.append(("attr", func.value.id, func.attr))
    return refs


class _PerFunction:
    """``{function name: fact}`` over the unique function names of a module, each fact computed on first use (most callees of a module are never followed)."""

    def __init__(self, nodes: dict, compute: Callable[[list], list]) -> None:
        """Remember the functions that appear once and how to derive their fact."""
        self._defs = {name: defs[0] for name, defs in nodes.items() if len(defs) == 1}
        self._compute = compute
        self._done: dict[str, list] = {}

    def __contains__(self, name: object) -> bool:
        """True when ``name`` is a function defined exactly once in the module."""
        return name in self._defs

    def __getitem__(self, name: str) -> list:
        """The fact of ``name`` (computed once); ``KeyError`` for a name that is not a unique function."""
        if name not in self._done:
            self._done[name] = self._compute(self._defs[name].body)
        return self._done[name]

    def get(self, name: str, default: "list | None" = None) -> "list | None":
        """``self[name]`` or ``default`` for a name that is not a unique function."""
        return self[name] if name in self._defs else default


def _summarise(tree: ast.AST, pkg: "tuple[str, ...] | None") -> dict:
    """Per-module facts used for call-following: each unique function's cupy calls and outgoing call references, its import table, and module aliases into mlframe."""
    roots, bare = _cupy_names(tree)
    nodes: dict[str, list] = {}
    statements = walk_statements(tree)  # functions and imports are statements: the expression trees are not entered
    for node in statements:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            nodes.setdefault(node.name, []).append(node)
    funcs = _PerFunction(nodes, lambda body: _cupy_calls(body, roots, bare))
    refs = _PerFunction(nodes, _call_refs)
    imports: dict[str, tuple] = {}
    modalias: dict[str, tuple] = {}
    for node in statements:
        if isinstance(node, ast.ImportFrom):
            target = _import_target(node, pkg)
            if target is not None:
                for alias in node.names:
                    imports[alias.asname or alias.name] = (target, alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname and (alias.name == _PKG or alias.name.startswith(_PKG + ".")):
                    modalias[alias.asname] = tuple(alias.name.split("."))[1:]
    return {"funcs": funcs, "refs": refs, "imports": imports, "modalias": modalias}


def _module_file(root: Path, parts: tuple) -> "Path | None":
    """The ``.py`` file or package ``__init__.py`` for module ``parts`` under ``root``."""
    base = root.joinpath(*parts)
    if parts:
        cand = base.with_name(base.name + ".py")
        if cand.is_file():
            return cand
    init = base / "__init__.py"
    return init if init.is_file() else None


@functools.cache
def _file_summary(root: str, parts: tuple) -> "dict | None":
    """Cached summary of one mlframe module; each file is parsed once per scan."""
    path = _module_file(Path(root), parts)
    if path is None:
        return None
    tree = parsed_ast(path)  # the process-wide parse cache: the other meta-scans of the package parsed this module already
    if tree is None:
        return None
    return _summarise(tree, parts if path.name == "__init__.py" else parts[:-1])


def _locate(ref: tuple, summ: dict, root: str, hops: int = 2) -> "tuple[dict, str] | None":
    """The module summary and function name a call reference denotes, or ``None`` when it is not an mlframe function.

    ``self.f`` / ``cls.f`` resolve to a method of the same module; ``mod.f`` through a module alias into mlframe; a bare ``f`` through a local def or an import (following
    a package re-export up to ``hops`` hops).
    """
    if ref[0] == "name":
        name = ref[1]
        if name in summ["funcs"]:
            return summ, name
        if name in summ["imports"] and hops:
            target, orig = summ["imports"][name]
            tsum = _file_summary(root, target)
            if tsum is not None:
                return _locate(("name", orig), tsum, root, hops - 1)
        return None
    _, base, attr = ref
    if base in ("self", "cls") and attr in summ["funcs"]:
        return summ, attr
    if base in summ["modalias"]:
        tsum = _file_summary(root, summ["modalias"][base])
        if tsum is not None and attr in tsum["funcs"]:
            return tsum, attr
    return None


def _follow(refs: "list[tuple]", summ: dict, root: str, depth: int) -> "list[str]":
    """Cupy calls made by the mlframe functions referenced in ``refs``, followed through ``depth`` levels of calls.

    Stops descending past a callee that ALREADY makes a ``_HEAVY`` call of its own: a function credited with one real GPU-heavy operation (a sort, a unique, ...) is
    counted as that one operation, not decomposed into whatever allocation/retry bookkeeping its own implementation needs around it - that bookkeeping is the
    callee's own reviewed concern, not a sign the CALLING loop repeats tiny work per iteration (the pattern this check targets)."""
    extra: list[str] = []
    for ref in refs:
        found = _locate(ref, summ, root)
        if found is None:
            continue
        callee_summ, name = found
        own_calls = callee_summ["funcs"][name]
        extra.extend(own_calls)
        if depth > 1 and not (_HEAVY & set(own_calls)):
            extra.extend(_follow(callee_summ["refs"].get(name, []), callee_summ, root, depth - 1))
    return extra


def _callee_calls(stmts: list, summ: dict, root: str, depth: int = _CALL_DEPTH) -> "list[str]":
    """Cupy calls made by the functions invoked inside ``stmts``, followed through up to ``depth`` levels."""
    return _follow(_call_refs(stmts), summ, root, depth)


def tiny_cupy_loops(source: str, rel: "tuple[str, ...] | None" = None, root: Path = SRC_ROOT, tree: "ast.Module | None" = None) -> "list[tuple[str, int, str]]":
    """``[(function name, line, severity)]`` of launch-bound cupy loops in ``source``.

    ``rel`` is the module's path parts relative to ``root`` (needed to resolve relative imports); ``root`` is the mlframe package directory used for absolute imports;
    ``tree`` is the already parsed ``source`` when the caller has one.
    """
    if not any(tok in source for tok in ("cupy", "cp.", "xp.")):
        return []
    tree = tree if tree is not None else ast.parse(source)
    roots, bare = _cupy_names(tree)
    summ = _summarise(tree, tuple(rel[:-1]) if rel else None)
    root_str = str(root)
    hits: list[tuple[str, int, str]] = []

    def visit(node: ast.AST, func: str, scope: ast.AST) -> None:
        """Walk ``node`` carrying the name of the enclosing function and its scope node (for the block-size lookup)."""
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                visit(child, child.name if func == "<module>" else f"{func}.{child.name}", child)
                continue
            if isinstance(child, ast.For) and not _is_small_literal_loop(child) and not _is_budget_block_loop(child, scope):
                calls = _cupy_calls(child.body, roots, bare) + _callee_calls(child.body, summ, root_str)
                is_chunk = _is_chunk_loop(child)
                # A chunk loop that launches an actual custom kernel (RawKernel/RawModule) is already doing the batched work this check wants - that launch itself is not a
                # library call, so a few calls of ordinary bookkeeping around it (upload, allocate, read back) get more room than a loop with no such launch at all. A _HEAVY
                # library call (sort, unique, ...) does NOT get this same allowance even in a chunk loop:
                # unlike an actual kernel launch, it can legitimately still be the per-item anti-pattern this check
                # polices (see test_chunk_named_bound_loop_is_low_severity/test_chunk_step_loop_is_low_severity, which
                # pin that a chunk loop with a _HEAVY call stays flagged, just at low severity).
                if is_chunk and (_KERNEL_TOUCH & set(calls)):
                    flagged = len(calls) > 4
                elif _HEAVY & set(calls):
                    flagged = len(calls) >= 2
                else:
                    flagged = len(calls) >= 3
                if flagged:
                    hits.append((func, child.lineno, "low" if is_chunk else "high"))
            visit(child, func, scope)

    visit(tree, "<module>", tree)
    return hits


def _files() -> list:
    """The files this check reads."""
    files = sorted(SRC_ROOT.rglob("*.py"))
    assert_scanned_enough(len(files), str(SRC_ROOT))
    return [path for path in files if "_benchmarks" not in path.parts]


def _hits_in_file(path: Path) -> "list[tuple[str, str, int]]":
    """``(<module path>::<function>, severity, line)`` for every flagged loop of one module; empty when it does not parse."""
    text = path.read_text(encoding="utf-8", errors="replace")
    if not any(tok in text for tok in ("cupy", "cp.", "xp.")):
        return []  # the checker returns nothing for such a module; skip the parse
    tree = parsed_ast(path)
    if tree is None:
        return []
    rel = str(path.relative_to(SRC_ROOT.parent.parent)).replace("\\", "/")
    return [(f"{rel}::{func}", severity, line) for func, line, severity in tiny_cupy_loops(text, rel=path.relative_to(SRC_ROOT).parts, tree=tree)]


_SCAN = one_pass.scan(_files, _hits_in_file)


def _scan_hits():
    """Yield ``(<module path>::<function>, severity, line)`` for every flagged loop over the package source (scanned once per process)."""
    results = _SCAN.results()
    _file_summary.cache_clear()  # the summaries hold the function nodes of the modules they describe
    for _path, hits in sorted(results.items()):
        yield from hits


def _current_hits() -> "dict[str, str]":
    """``{"<module path>::<function>": severity}`` over the package source; a function with any high hit is high."""
    found: dict[str, str] = {}
    for key, severity, _ in _scan_hits():
        if found.get(key) != "high":
            found[key] = severity
    return found


def _current_hit_lines() -> "dict[str, list[int]]":
    """``{"<module path>::<function>": [loop lines]}`` so a failure names the exact loops to review."""
    lines: dict[str, list[int]] = {}
    for key, _, line in _scan_hits():
        lines.setdefault(key, []).append(line)
    return lines


def _current() -> "set[str]":
    """``{"<module path>::<function>"}`` over the package source."""
    return set(_current_hits())


EXCEPTIONS = Path(__file__).with_name("_tiny_cupy_loops_exceptions.json")


def _exceptions() -> "dict[str, str]":
    """``{"<module path>::<function>": reason}``: loops accepted as they are, each with the measurement or structural reason that rules out batching them."""
    return orjson.loads(EXCEPTIONS.read_text(encoding="utf-8"))


def _baseline() -> "set[str]":
    """The reviewed ``{"<module path>::<function>"}`` worklist, together with the accepted exceptions (a stale exception fails the stale check like a stale entry)."""
    return set(orjson.loads(BASELINE.read_text(encoding="utf-8"))) | set(_exceptions())


def test_exceptions_carry_a_reason():
    """Every accepted loop states why it is not batched; a bare name is not an exception."""
    assert _exceptions(), "no accepted exception to check"
    for key, reason in _exceptions().items():
        assert isinstance(reason, str) and len(reason) >= 120, f"exception {key} has no measured or structural reason"


def test_no_new_launch_bound_cupy_loops():
    """A launch-bound cupy loop outside the reviewed baseline fails the test; batch it into one kernel or a vectorised expression."""
    hits = _current_hits()
    new = sorted(key for key in hits if key not in _baseline())
    lines = _current_hit_lines()
    detail = [f"{key} [{hits[key]}] at line(s) {lines[key]}" for key in new]
    assert not new, f"Python loops of small cupy calls outside the baseline (batch them into one kernel / vectorised op, or review and baseline): {detail}"


def test_baseline_has_no_stale_entries():
    """A baseline entry whose loop is gone or batched is removed, so the baseline only shrinks."""
    stale = sorted(_baseline() - _current())
    assert not stale, f"baseline entries no longer needed (remove them): {stale}"


@pytest.mark.parametrize("rel", sorted({e.split("::")[0] for e in _baseline()}))
def test_baselined_module_exists(rel):
    """Every baseline path points at a real module, so a rename cannot hide a loop."""
    assert (SRC_ROOT.parent.parent / rel).is_file(), rel


def _fake_pkg(tmp_path: Path) -> Path:
    """A throwaway ``mlframe`` tree with a package re-export, so the import resolver is exercised without touching the repo."""
    root = tmp_path / "mlframe"
    (root / "fs").mkdir(parents=True)
    (root / "fs" / "__init__.py").write_text("from .helpers_impl import reexported\n", encoding="utf-8")
    (root / "fs" / "helpers_impl.py").write_text(
        "import cupy as cp\n"
        "def heavy_helper(x):\n"
        "    return cp.log(cp.sum(cp.bincount(x)))\n"
        "def reexported(x):\n"
        "    return cp.where(x, cp.sum(x), cp.unique(x))\n",
        encoding="utf-8",
    )
    return root


def test_checker_flags_per_pair_loop_and_accepts_batched_form():
    """The old per-pair bincount/sum/where/log loop is flagged; a vectorised expression and a tiny literal loop are accepted."""
    bad = (
        "import cupy as cp\n"
        "def pair_floor(codes, n_pairs):\n"
        "    for p in range(n_pairs):\n"
        "        h = cp.bincount(codes[p])\n"
        "        s = cp.sum(h)\n"
        "        out[p] = cp.log(s)\n"
    )
    good = (
        "import cupy as cp\n"
        "def pair_floor(codes):\n"
        "    h = cp.bincount(codes.ravel())\n"
        "    return cp.log(cp.sum(h))\n"
        "def small(a):\n"
        "    for d in range(4):\n"
        "        a = cp.sum(cp.where(a, 1, 0))\n"
    )
    assert tiny_cupy_loops(bad) == [("pair_floor", 3, "high")]
    assert not tiny_cupy_loops(good)


def test_method_call_through_self_is_flagged():
    """A loop that calls ``self._step(x)`` counts the cupy calls of the method ``_step`` defined in the same module (finding A1)."""
    bad = (
        "import cupy as cp\n"
        "class K:\n"
        "    def _step(self, x):\n"
        "        return cp.log(cp.sum(cp.bincount(x)))\n"
        "    def run(self, xs):\n"
        "        for x in xs:\n"
        "            self._step(x)\n"
    )
    assert tiny_cupy_loops(bad) == [("run", 6, "high")]


def test_call_chain_two_levels_deep_is_flagged():
    """Cupy calls two helper levels below the loop (loop -> helper -> helper) count against it (finding A2)."""
    bad = (
        "import cupy as cp\n"
        "def _leaf(x):\n"
        "    return cp.log(cp.sum(cp.bincount(x)))\n"
        "def _mid(x):\n"
        "    return _leaf(x)\n"
        "def driver(xs):\n"
        "    for x in xs:\n"
        "        _mid(x)\n"
    )
    assert tiny_cupy_loops(bad) == [("driver", 7, "high")]


def test_call_chain_beyond_the_depth_limit_is_not_followed():
    """Three helper levels below the loop are past the depth limit, so the chain is not counted (the limit is the documented cost bound)."""
    deep = (
        "import cupy as cp\n"
        "def _leaf(x):\n"
        "    return cp.log(cp.sum(cp.bincount(x)))\n"
        "def _mid2(x):\n"
        "    return _leaf(x)\n"
        "def _mid1(x):\n"
        "    return _mid2(x)\n"
        "def driver(xs):\n"
        "    for x in xs:\n"
        "        _mid1(x)\n"
    )
    assert tiny_cupy_loops(deep) == []


def test_call_hidden_in_same_module_helper_is_flagged():
    """Three cupy calls inside a module-level helper, called once per iteration, count against the loop."""
    bad = (
        "import cupy as cp\n"
        "def _step(x):\n"
        "    return cp.log(cp.sum(cp.bincount(x)))\n"
        "def driver(codes, n):\n"
        "    for p in range(n):\n"
        "        out = _step(codes[p])\n"
    )
    assert tiny_cupy_loops(bad) == [("driver", 5, "high")]


def test_call_hidden_in_mlframe_helper_imported_inside_function_is_flagged(tmp_path):
    """A function-local ``from mlframe.<pkg>.<mod> import f`` resolves to the helper file under the package root, as the blind-spot caller does."""
    root = _fake_pkg(tmp_path)
    bad = (
        "import cupy as cp\n"
        "def driver(codes, n):\n"
        "    from mlframe.fs.helpers_impl import heavy_helper\n"
        "    for p in range(n):\n"
        "        heavy_helper(codes[p])\n"
    )
    assert tiny_cupy_loops(bad, rel=("fs", "caller.py"), root=root) == [("driver", 4, "high")]


def test_relative_and_reexported_helpers_are_flagged(tmp_path):
    """A relative import of a helper, and a helper re-exported by a package ``__init__``, both resolve to the defining file."""
    root = _fake_pkg(tmp_path)
    relative = "import cupy as cp\nfrom .helpers_impl import heavy_helper\ndef driver(xs):\n    for x in xs:\n        heavy_helper(x)\n"
    reexport = "import cupy as cp\nfrom mlframe.fs import reexported\ndef driver(xs):\n    for x in xs:\n        reexported(x)\n"
    assert tiny_cupy_loops(relative, rel=("fs", "caller.py"), root=root) == [("driver", 4, "high")]
    assert tiny_cupy_loops(reexport, rel=("fs", "caller.py"), root=root) == [("driver", 4, "high")]


def test_chunk_step_loop_is_low_severity():
    """A 3-argument ``range`` (chunk loop) is reported with severity low; it is baselined, not excluded."""
    chunked = (
        "import cupy as cp\n"
        "def pooled(x, nperm, perm_chunk):\n"
        "    for p0 in range(0, nperm, perm_chunk):\n"
        "        a = cp.bincount(x)\n"
        "        b = cp.sum(a)\n"
        "        c = cp.log(b)\n"
    )
    assert tiny_cupy_loops(chunked) == [("pooled", 3, "low")]


def test_chunk_named_bound_loop_is_low_severity():
    """A bound whose name ends in chunk/tile/block also gets the low severity."""
    named = "import cupy as cp\ndef f(x, n_chunks):\n    for c in range(n_chunks):\n        a = cp.bincount(x); b = cp.sum(a); cp.log(b)\n"
    assert tiny_cupy_loops(named) == [("f", 3, "low")]


def test_budget_sized_block_loop_is_accepted():
    """A block loop whose block size comes from a run-time budget expression is accepted (it batches over the block by design)."""
    budgeted = (
        "import cupy as cp\n"
        "def pooled(x, k, budget):\n"
        "    block = max(1, budget // max(1, k))\n"
        "    for c0 in range(0, k, block):\n"
        "        a = cp.bincount(x)\n"
        "        b = cp.sum(a)\n"
        "        c = cp.log(b)\n"
    )
    assert tiny_cupy_loops(budgeted) == []


def test_block_sizes_unpacked_from_a_budget_search_are_accepted():
    """Block sizes bound by a tuple unpacking of a run-time call (``block, pblock = search(...)``) are budget-derived too; a tuple of literals is not."""
    unpacked = (
        "import cupy as cp\n"
        "def pooled(x, k, m, budget):\n"
        "    block, pblock = search(k, m, budget)\n"
        "    for k0 in range(0, m, pblock):\n"
        "        for c0 in range(0, k, block):\n"
        "            a = cp.bincount(x)\n"
        "            b = cp.sum(a)\n"
        "            c = cp.log(b)\n"
    )
    assert tiny_cupy_loops(unpacked) == []
    literal = unpacked.replace("search(k, m, budget)", "(64, 8)")
    assert tiny_cupy_loops(literal) != []


def test_literal_sized_block_loop_is_still_flagged():
    """A block size fixed by a literal is not budget-derived, so the loop stays a low-severity hit."""
    literal = (
        "import cupy as cp\n"
        "def pooled(x, k):\n"
        "    block = 64\n"
        "    for c0 in range(0, k, block):\n"
        "        a = cp.bincount(x)\n"
        "        b = cp.sum(a)\n"
        "        c = cp.log(b)\n"
    )
    assert tiny_cupy_loops(literal) == [("pooled", 4, "low")]


def test_module_alias_and_bare_cupy_import_are_counted():
    """``import cupy as X`` aliases and names imported from cupy count, so renaming the import does not hide a loop."""
    aliased = (
        "import cupy as cupy_mod\n"
        "from cupy import bincount, sum as csum\n"
        "def f(xs):\n"
        "    for x in xs:\n"
        "        s = csum(bincount(x))\n"
        "        cupy_mod.log(s)\n"
    )
    assert tiny_cupy_loops(aliased) == [("f", 4, "high")]


def test_module_summary_lists_only_functions_defined_once_and_computes_their_facts_on_demand():
    """A name defined twice is not a followable callee; a unique one answers with its own cupy calls and outgoing calls, nested defs and imports included."""
    tree = ast.parse(
        "import cupy as cp\n"
        "from mlframe.fs import helper\n"
        "def twice(x):\n    return cp.sort(x)\n"
        "def twice(x):\n    return cp.sum(x)\n"
        "def once(x):\n    helper(x)\n    return cp.unique(x)\n"
        "class K:\n    def method(self, x):\n        return cp.cumsum(x)\n"
    )
    summ = _summarise(tree, ("pkg",))
    assert "twice" not in summ["funcs"] and "twice" not in summ["refs"]
    assert summ["funcs"]["once"] == ["unique"] and summ["funcs"]["method"] == ["cumsum"]
    assert summ["refs"]["once"] == [("name", "helper"), ("attr", "cp", "unique")] and summ["refs"].get("absent", []) == []
    assert summ["imports"] == {"helper": (("fs",), "helper")}
