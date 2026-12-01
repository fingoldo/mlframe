"""List the call paths on which two Python threads can end up inside one numba ``parallel=True`` kernel.

    python -m mlframe._nested_parallel_scan            # every thread fan-out in the package
    python -m mlframe._nested_parallel_scan --from check_prospective_fe_pairs   # one entry point

numba's default threading layer is not safe to enter concurrently from several Python threads. Linux
mostly tolerates it; macOS aborts the process. mlframe's first three-OS CI run crashed 92 xdist workers
with ``Fatal Python error: Aborted``, every faulthandler dump showing several pool threads stopped at the
same prange call site.

``tests/test_meta/test_no_unguarded_nested_parallel.py`` is the gate that fails a build when a new such
path appears. This module is the investigation tool behind it, and exists separately because the two jobs
are different: a gate answers "is anything unguarded", while fixing a site needs the actual paths, the
kernels at the end of them, and what is left after each guard lands. Guarding the pair sweep took four
rounds, and after each one this printed what remained.

Both share the same rule for what counts as guarded: a path stops being a finding as soon as it passes
through a module importing ``mlframe._numba_parallel_guard``, because guarding at a shared dispatcher
covers every caller and is better than making each caller guard separately.

One deliberate difference: this prints RAW paths, while the gate additionally honours its allowlist of
sites judged unable to race (today: a single-worker watchdog pool whose caller blocks on the future, so
only one thread is ever running). So a path here that the gate does not fail on is expected -- read the
allowlist entry before assuming it is a miss.
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

#: Directories that are not production code, so a fan-out inside them cannot reach a user.
SKIP_DIRS = frozenset({"_benchmarks", "legacy", "benchmarks", "profiling", "__pycache__"})

#: How many call hops to follow.
#:
#: Started at 4, which was what the first crash needed (``per_feature_edges`` -> ``edges_fayyad_irani`` ->
#: ``mdlp_bin_edges`` -> ``_mdlp_recurse_validated_bfs`` -> kernel). CI then found a fifth-hop path this
#: missed entirely -- ``check_prospective_fe_pairs`` -> ``_fit_prewarp_and_gate_med`` ->
#: ``_prewarp_generalises`` -> ``build_basis_matrix`` -> ``fit_pair_prewarp_als`` -> kernel -- so a depth
#: tuned to the last known bug is a depth that finds only the last known bug. 6 covers every path seen so
#: far with room above it; raise it rather than trimming a path that reaches a kernel.
MAX_DEPTH = 6
MAX_DEFINITIONS = 2  # same-named definitions in other modules followed from one call (a call to a function defined in the caller's own module follows only that one)


def is_parallel_kernel(node: ast.AST) -> bool:
    """True for a function decorated ``@njit(..., parallel=True)``."""
    return isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
        isinstance(d, ast.Call) and any(k.arg == "parallel" and isinstance(k.value, ast.Constant) and k.value.value is True for k in d.keywords)
        for d in node.decorator_list
    )


#: Calls that fan out through joblib. ``parallel_run`` is a thin shim over ``Parallel``, so it is one too.
_FAN_OUT_CALLS = frozenset({"Parallel", "parallel_run"})


def _function_facts(node: ast.AST, tables: Dict[str, Set[str]]) -> Tuple[Set[str], bool]:
    """``(edges, starts_pool)`` of one function from a single walk of its subtree.

    Gives exactly what the per-call name collection (plus the dispatch-table edges) gave together with the thread-pool check, which walked the
    subtree about ten times; the rules are the same ones, applied to one list of nodes. The pool check is True for a ``ThreadPoolExecutor`` or any joblib
    ``Parallel`` / ``parallel_run`` call, whatever its backend: the backend is often a runtime value, and a fallback from the process backend to threads
    (loky refusing to nest inside a worker thread) is how the X6 crash reached numba.
    """
    nodes = list(ast.walk(node))
    calls = [n for n in nodes if isinstance(n, ast.Call)]
    guarded: Set[int] = set()
    for with_node in nodes:
        if not isinstance(with_node, (ast.With, ast.AsyncWith)):
            continue
        holds = any(
            isinstance(item.context_expr, ast.Call)
            and (getattr(item.context_expr.func, "id", None) or getattr(item.context_expr.func, "attr", None)) == "parallel_kernel_entry"
            for item in with_node.items
        )
        if holds:
            guarded.update(id(c) for c in ast.walk(with_node) if isinstance(c, ast.Call))
    names = [getattr(c.func, "id", None) or getattr(c.func, "attr", None) for c in calls]
    out = {name for call, name in zip(calls, names) if id(call) not in guarded}
    for call, name in zip(calls, names):
        if name == "delayed":
            out |= {a.id for a in call.args if isinstance(a, ast.Name)}
    called = {n for n in out if n}
    starts_pool = "ThreadPoolExecutor" in called or any(name in _FAN_OUT_CALLS for name in names)
    edges = set(called)
    if tables and not guarded:
        referenced = {n.id for n in nodes if isinstance(n, ast.Name)}
        for table, members in tables.items():
            if table in referenced:
                edges |= members
    return edges, starts_pool


def _dispatch_tables(tree: ast.AST) -> Dict[str, Set[str]]:
    """``{dict name: the function names it holds}`` for module-level ``{"a": fn_a, ...}`` literals.

    A kernel reached through a lookup table is invisible to a plain call-graph walk: the call site reads
    ``builder(x)``, and ``builder`` came out of a dict. That is not a corner case here --
    ``_BASIS_BUILDERS`` maps four basis names to four ``parallel=True`` builders, and
    ``build_basis_matrix`` calls whichever one it looked up. The first version of this scan missed it, and
    CI found the crash instead.
    """
    tables: Dict[str, Set[str]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Dict):
            continue
        names = {v.id for v in node.value.values if isinstance(v, ast.Name)}
        if not names:
            continue
        for target in node.targets:
            if isinstance(target, ast.Name):
                tables.setdefault(target.id, set()).update(names)
    return tables


class Package:
    """The parsed call graph of one source tree.

    Construction parses every production module under the given root.

    Args:
        root: Directory searched recursively for ``*.py`` modules to parse.
    """

    def __init__(self, root: Path) -> None:
        self.kernels: Set[str] = set()
        self.calls: Dict[Tuple[Path, str], Set[str]] = {}
        self.where: Dict[str, List[Path]] = {}
        self.pools: List[Tuple[Path, str]] = []
        for path in sorted(root.rglob("*.py")):
            if SKIP_DIRS & set(path.parts):
                continue
            try:
                text = path.read_text(encoding="utf-8")
                tree = ast.parse(text)
            except (SyntaxError, UnicodeDecodeError):
                continue
            tables = _dispatch_tables(tree)
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                self.where.setdefault(node.name, []).append(path)
                # A function that touches a dispatch table can call anything in it, so every entry is an edge (see ``_function_facts``).
                # A reference to the table is enough, because the lookup and the call are usually separate statements; a function that
                # guards anything at all is taken to guard the dispatch too, an over-approximation that avoids four false paths per table.
                edges, starts_pool = _function_facts(node, tables)
                self.calls[(path, node.name)] = edges
                if is_parallel_kernel(node):
                    self.kernels.add(node.name)
                if starts_pool:
                    self.pools.append((path, node.name))

    def _definitions(self, callee: str, caller_path: Path) -> Tuple[Path, ...]:
        """The modules whose ``callee`` a call from ``caller_path`` can reach.

        A function defined in the caller's own module is the one that call means, so it alone is followed. Otherwise the name is ambiguous across modules and the
        first ``MAX_DEFINITIONS`` are followed: an unbounded walk reports paths through unrelated functions that merely share a common name (``fn``).
        """
        modules = self.where.get(callee, ())
        if caller_path in modules:
            return (caller_path,)
        return tuple(modules[:MAX_DEFINITIONS])

    def reachable_kernels(self, path: Path, fname: str) -> Dict[str, str]:
        """``{kernel name: the call path that reaches it}`` for every UNGUARDED kernel below this function.

        A kernel call wrapped in ``with parallel_kernel_entry():`` is not reported, and neither is anything
        below it -- holding the guard around a call covers everything that call goes on to do.
        """
        found: Dict[str, str] = {}

        def walk(p: Path, f: str, depth: int, seen: Dict[Tuple[Path, str], int], trail: Tuple[str, ...]) -> None:
            """Depth-first over the call graph, stopping at guarded modules."""
            # Skip a node only when it was already expanded with at LEAST this much depth budget left: a node first reached through a long chain
            # (little budget) must still be re-expanded when a shorter chain reaches it, else the result depends on traversal / hash order.
            if depth == 0 or seen.get((p, f), 0) >= depth:
                return
            seen[(p, f)] = depth
            for callee in sorted(self.calls.get((p, f), ())):
                if callee in self.kernels:
                    found.setdefault(callee, " -> ".join((*trail[-2:], f, callee)))
                for other in self._definitions(callee, p):
                    walk(other, callee, depth - 1, seen, (*trail, f))

        walk(path, fname, MAX_DEPTH, {}, ())
        return found


def main(argv: Optional[List[str]] = None) -> int:
    """Print every thread fan-out that can reach an unguarded prange kernel."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", default=str(Path(__file__).resolve().parent), help="source tree to scan")
    parser.add_argument("--from", dest="entry", default=None, help="only this function, by name")
    args = parser.parse_args(argv)

    pkg = Package(Path(args.root))
    starts = [(p, f) for p, f in pkg.pools if args.entry is None or f == args.entry]
    if args.entry and not starts:
        # A named entry point that starts no pool is worth reporting: it is usually a typo, and silently
        # printing "0 findings" for it would read as "this one is clean".
        print(f"{args.entry!r} does not start a thread pool anywhere under {args.root}")
        return 2

    total = 0
    for path, fname in starts:
        found = pkg.reachable_kernels(path, fname)
        if not found:
            continue
        total += len(found)
        print(f"\n{path}")
        for kernel, trail in sorted(found.items()):
            print(f"    {kernel:42} via {trail}")
    print(f"\n{len(pkg.kernels)} parallel kernels, {len(pkg.pools)} thread fan-outs, {total} unguarded path(s).")
    return 1 if total else 0


if __name__ == "__main__":  # pragma: no cover -- CLI entry
    raise SystemExit(main())
