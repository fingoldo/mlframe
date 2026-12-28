"""Nothing in the suite orchestrators mutates models or metadata after the last save.

``finalize_suite`` saved metadata and persisted the ``_CT_ENSEMBLE__*`` entries, and then composite post-processing created those entries, wrapped the composite
models in place and stamped their metadata, so a reloaded suite served the unwrapped inner models in T-scale and lacked the ensemble. This walks
``training/core``: a mutator is any function that assigns into ``models[...]`` / ``metadata[...]`` or sets ``.model``, or calls one (transitively); a persister
is a save entry point, or a function whose last save follows its last mutation. In every orchestrator function that saves, no mutator may be called after the
last persister.
"""

from __future__ import annotations

import ast
from pathlib import Path
import pytest
from py_ci_shared._core import nodes_of, walk
from tests.test_meta._gates_pass import pass_scan, tree_of
from tests.test_meta._repo_files import repo_files

pytestmark = pytest.mark.timeout(3600)  # the first test of the shared pass runs this worker's part of it


_CORE = Path(__file__).resolve().parents[2] / "src" / "mlframe" / "training" / "core"
_PERSIST = {"finalize_suite", "_finalize_and_save_metadata", "_persist_ct_ensemble_entries", "persist_after_composite_post"}
_MUTATED = {"models", "metadata"}
# A mutation after the last save that is intentionally not persisted, with the reason. Empty: none is known.
_ALLOWED_LATE: dict[tuple[str, str], str] = {}
# What the checks need from one function: (name, line, assigns into suite state, its calls as (line, name)).
_Function = tuple[str, int, bool, list[tuple[int, str]]]


def _calls(node: ast.AST) -> list[tuple[int, str]]:
    """``(line, name)`` of every call under ``node``, by the called name or attribute."""
    out = []
    for n in walk(node):
        if isinstance(n, ast.Call):
            name = n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", None)
            if name:
                out.append((n.lineno, name))
    return out


def _assigns_into_suite_state(fn: ast.AST) -> bool:
    """True when ``fn`` assigns into ``models[...]`` / ``metadata[...]`` (bare or as an attribute) or sets ``.model``."""
    for n in walk(fn):
        targets = n.targets if isinstance(n, ast.Assign) else [n.target] if isinstance(n, (ast.AugAssign, ast.AnnAssign)) else []
        for t in targets:
            if isinstance(t, ast.Attribute) and t.attr == "model":
                return True
            if isinstance(t, ast.Subscript):
                base = t.value
                while isinstance(base, ast.Subscript):
                    base = base.value
                if (isinstance(base, ast.Name) and base.id in _MUTATED) or (isinstance(base, ast.Attribute) and base.attr in _MUTATED):
                    return True
    return False


def _summaries(tree: ast.AST) -> list[_Function]:
    """One summary per function defined anywhere in ``tree``."""
    return [(n.name, n.lineno, _assigns_into_suite_state(n), _calls(n)) for n in nodes_of(tree, ast.FunctionDef, ast.AsyncFunctionDef)]


def _core_files() -> list[Path]:
    """The ``training/core`` modules outside ``_benchmarks``."""
    return [path for path in repo_files(_CORE) if "_benchmarks" not in path.parts]


def _summaries_in_file(path: Path) -> list[_Function] | None:
    """The function summaries of one module, or None when it does not parse."""
    tree = tree_of(path)
    return None if tree is None else _summaries(tree)


_SCAN = pass_scan(_core_files, _summaries_in_file)


def _core_functions() -> dict[str, list[_Function]]:
    """Every function defined under ``training/core``, by name."""
    funcs: dict[str, list[_Function]] = {}
    for found in _SCAN.results().values():
        for summary in found or ():
            funcs.setdefault(summary[0], []).append(summary)
    return funcs


def _classify(funcs: dict[str, list[_Function]]) -> tuple[set[str], set[str]]:
    """``(mutators, persisters)``: mutation is closed transitively over calls; a persister saves after it mutates."""
    direct = {name for name, defs in funcs.items() if any(assigns for _, _, assigns, _ in defs)}
    persisters = set(_PERSIST)
    changed = True
    while changed:
        changed = False
        for name, defs in funcs.items():
            if name in persisters:
                continue
            for _, lineno, _, calls in defs:
                saves = [ln for ln, c in calls if c in persisters]
                muts = [ln for ln, c in calls if c in direct] + ([lineno] if name in direct else [])
                if saves and (not muts or max(saves) >= max(muts)):
                    persisters.add(name)
                    changed = True
                    break
    mutators, changed = set(direct), True
    while changed:
        changed = False
        for name, defs in funcs.items():
            if name not in mutators and any(c in mutators for _, _, _, calls in defs for _, c in calls):
                mutators.add(name)
                changed = True
    return mutators - persisters, persisters


def _late_mutations(functions: list[_Function], mutators: set[str], persisters: set[str]) -> list[str]:
    """``function:line:call`` for every mutator called after the last persister in a function that persists."""
    late = []
    for name, _, _, calls in functions:
        saves = [ln for ln, c in calls if c in persisters]
        if saves:
            last = max(saves)
            late += [f"{name}:{ln}:{c}" for ln, c in sorted(set(calls)) if c in mutators and ln > last and (name, c) not in _ALLOWED_LATE]
    return late


def test_no_orchestrator_mutates_after_its_last_save():
    """In ``_main_train_suite*.py`` every mutation of models / metadata is followed by a save."""
    funcs = _core_functions()
    assert len(funcs) >= 300, f"only {len(funcs)} functions found under training/core; the scan no longer fits the tree"
    mutators, persisters = _classify(funcs)
    assert {"run_composite_post_processing", "_run_composite_target_wrapping"} <= mutators, "the composite wrap must count as a mutation"
    orchestrators = sorted(_CORE.glob("_main_train_suite*.py"))
    assert len(orchestrators) >= 3
    of_file = _SCAN.results()
    late = [f"{p.name}:{x}" for p in orchestrators for x in _late_mutations(of_file[p], mutators, persisters)]
    assert not late, f"models / metadata mutated after the last save (the saved suite will not match the returned one): {late}"


def test_a_save_through_a_persisting_callee_counts_as_a_save():
    """Canary: a function whose last save is a call to a persisting helper is a persister, so a later mutation is still flagged."""

    def _fn(src: str) -> _Function:
        """The summary of the one function *src* defines."""
        return _summaries(ast.parse(src))[0]  # one-parse-ok: a synthetic snippet, not the corpus

    funcs = {
        "save_all": [_fn("def save_all(ctx):\n    finalize_suite(ctx)\n")],
        "mutate": [_fn("def mutate(ctx):\n    models[0] = ctx\n")],
        "outer": [_fn("def outer(ctx):\n    mutate(ctx)\n    save_all(ctx)\n    mutate(ctx)\n")],
        "clean": [_fn("def clean(ctx):\n    mutate(ctx)\n    save_all(ctx)\n")],
    }
    mutators, persisters = _classify(funcs)
    assert "save_all" in persisters and "clean" in persisters and "outer" not in persisters
    late = _late_mutations(_summaries(ast.parse("def wrap(ctx):\n    save_all(ctx)\n    mutate(ctx)\n")), mutators, persisters)
    assert late == ["wrap:3:mutate"]


def test_the_scan_sees_a_save_before_post_processing():
    """Canary: the shape that shipped INT-02 (save, then post-process, then return) is flagged; a re-save clears it."""
    src = "def tail(ctx):\n    finalize_suite(ctx)\n    run_composite_post_processing(ctx)\n"
    fixed = src + "    persist_after_composite_post(ctx)\n"
    mutators, persisters = {"run_composite_post_processing"}, set(_PERSIST)
    assert _late_mutations(_summaries(ast.parse(src)), mutators, persisters) == ["tail:3:run_composite_post_processing"]  # one-parse-ok: a synthetic snippet, not the corpus
    assert _late_mutations(_summaries(ast.parse(fixed)), mutators, persisters) == []  # one-parse-ok: a synthetic snippet, not the corpus
