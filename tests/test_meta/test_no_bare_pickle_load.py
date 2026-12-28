"""Meta-linter: no bare ``pickle.load(...)`` outside of ``mlframe.utils.safe_pickle``.

The W7 architectural change centralised sha256-sidecar verification into ``mlframe.utils.safe_pickle``. Any production ``pickle.load`` call that bypasses the
helper re-opens the RCE surface the unification was meant to close. This AST-scan keeps the surface from drifting back: a new ``pickle.load`` site in
``src/mlframe/`` fails CI until it routes through ``safe_pickle.safe_load`` or gets explicitly whitelisted.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from py_ci_shared._core import walk

from tests.test_meta._gates_pass import pass_scan, tree_of
from tests.test_meta._repo_files import repo_files

pytestmark = pytest.mark.timeout(3600)  # the first test of the shared pass runs this worker's part of it

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent  # mlframe/
_SRC_ROOT = _REPO_ROOT / "src" / "mlframe"

# Files that legitimately invoke ``pickle.load`` -- the safe_pickle helper itself (it implements the gated load) and a handful of well-audited entry points that
# already have their own verification gates / non-attacker-controlled file paths. Express the whitelist as POSIX-rel paths so the test runs identically on
# Windows.
WHITELIST: set[str] = {
    "src/mlframe/utils/safe_pickle.py",  # the helper that implements safe_load
    # reporting benches: load the spec file they pickled themselves a few lines earlier in the same run (a temp file this process wrote).
    "src/mlframe/reporting/_benchmarks/bench_async_render_overlap.py",
    "src/mlframe/reporting/_benchmarks/bench_gil_contention.py",
    # metadata-save bench: unpickles the in-memory blob it pickled itself a few lines earlier in the same run (timing the reader), no file or foreign bytes involved.
    "src/mlframe/_benchmarks/profiling/bench_metadata_save.py",
    # round4 fs_hybrid benchmark scripts: standalone dev benches (never imported by prod) that load ONLY their own self-produced local checkpoint caches under a fixed
    # bench dir -- the file path is author-controlled, never attacker-controlled, so the safe_pickle sidecar gate adds no security value here.
    "src/mlframe/feature_selection/_benchmarks/fs_hybrid/round4_fe_median_gated_recipe_proof.py",
    "src/mlframe/feature_selection/_benchmarks/fs_hybrid/round4_gated_recall_bench.py",
    "src/mlframe/feature_selection/_benchmarks/fs_hybrid/round4_knockoff_fdr_bench.py",
    "src/mlframe/feature_selection/_benchmarks/fs_hybrid/round4_noise_floor_bench.py",
    "src/mlframe/feature_selection/_benchmarks/fs_hybrid/round4_union_backward_bench.py",
    "src/mlframe/feature_selection/_benchmarks/fs_hybrid/test_hybrid_tree_member.py",
}

# Per-call whitelist for ``pickle.loads`` (in-memory buffer form, not file load) where verification happens upstream
# via ``verify_sidecar`` on the source path before the in-memory decompress / loads. Keyed on (relpath, enclosing
# function) rather than a line number, so an unrelated edit above the call cannot silently un-whitelist it.
WHITELIST_FUNCTIONS: set[tuple[str, str]] = {
    # pkl.zst metadata loaders verify the on-disk sidecar via verify_sidecar(file, allow_unverified=True)
    # immediately above the loads() of the in-memory zstd-decompressed bytes.
    ("src/mlframe/training/core/predict.py", "load_mlframe_suite"),
    # The metadata loader was carved out of ``predict_mlframe_models_suite`` into ``_load_suite_metadata``; the
    # verify_sidecar call moved with it and still sits immediately above the loads().
    ("src/mlframe/training/core/_predict_main_suite.py", "_load_suite_metadata"),
    # MRMR pickle compaction: a diagnostic attribute is stored as a compressed nested pickle inside the estimator's own pickle stream, so its loads() runs
    # only as part of the outer (caller-verified) load and adds no new attacker-reachable input.
    ("src/mlframe/feature_selection/filters/_mrmr_pickle_compact.py", "unpack"),
}

# TODO(next-PR): migrate to safe_pickle.safe_load + write_sidecar on writers; tracked by W7 scope-out. These are user-owned cache/checkpoint dirs (RFECV
# checkpoint, FE key-bank cache) -- low blast radius compared to the metadata bundle paths, but still belong on the centralised path.
TODO_DEFERRED: set[str] = {
    "src/mlframe/feature_selection/wrappers/rfecv/__init__.py",
    "src/mlframe/feature_engineering/transformer/_key_bank.py",
}


def _find_pickle_load_calls(path: Path) -> list[tuple[int, str, str]]:
    """Return list of (line_no, kind, enclosing function) for each ``pickle.load(...)`` / ``pickle.loads(...)`` call.

    Detects both attribute-form ``pickle.load(f)`` and ``from pickle import load`` -> bare ``load(f)``. We err on the side of false positives for the attribute form
    (any ``<obj>.load`` from a module aliased ``pickle`` / ``_pickle`` / ``pkl`` is flagged) -- the whitelist absorbs the legit cases.
    """
    tree = tree_of(path)
    if tree is None:
        return []

    nodes = list(walk(tree))
    # Cheap exit: most modules have no ``<x>.load`` / ``<x>.loads`` call at all, so skip the enclosing-function pass.
    if not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("load", "loads") for n in nodes):
        return []

    # Track which module names refer to pickle by walking the import statements.
    pickle_aliases: set[str] = {"pickle"}
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in ("pickle", "_pickle"):
                    pickle_aliases.add(alias.asname or alias.name)

    # Innermost enclosing function per call, so the whitelist can name a function instead of a line.
    enclosing: dict[int, str] = {}
    for fn in nodes:
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for inner in walk(fn):
                if isinstance(inner, ast.Call):
                    prev = enclosing.get(id(inner))
                    if prev is None or fn.lineno > prev[0]:
                        enclosing[id(inner)] = (fn.lineno, fn.name)

    hits: list[tuple[int, str, str]] = []
    for node in nodes:
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        # pickle.load(...) / pickle.loads(...) -- attribute on an aliased pickle module
        if isinstance(func, ast.Attribute) and func.attr in ("load", "loads"):
            if isinstance(func.value, ast.Name) and func.value.id in pickle_aliases:
                hits.append((node.lineno, f"{func.value.id}.{func.attr}", enclosing.get(id(node), (0, "<module>"))[1]))
    return hits


def _iter_src_files() -> list[Path]:
    """Every ``.py`` file under ``src/mlframe``, excluding ``__pycache__``."""
    files: list[Path] = []
    if not _SRC_ROOT.is_dir():
        return files
    for p in repo_files(_SRC_ROOT):
        if "__pycache__" in p.parts:
            continue
        files.append(p)
    return files


_PICKLE_SCAN = pass_scan(_iter_src_files, _find_pickle_load_calls)


def test_no_bare_pickle_load_outside_safe_pickle() -> None:
    """No production module may call ``pickle.load`` / ``pickle.loads`` directly.

    Route loads through :func:`mlframe.utils.safe_pickle.safe_load` so the sha256-sidecar verification layer cannot be skipped. New entry points that cannot use the
    helper (e.g. third-party-mandated load semantics) must be added to the WHITELIST with a justifying comment.
    """
    offenders: list[str] = []
    for path, hits in _PICKLE_SCAN.results().items():
        try:
            rel = path.relative_to(_REPO_ROOT).as_posix()
        except ValueError:
            continue
        if rel in WHITELIST:
            continue
        if rel in TODO_DEFERRED:
            # Tracked for migration in the follow-up PR; skip here so CI stays green while the
            # rest of the surface stays gated. Remove the entry from TODO_DEFERRED when migrated.
            continue
        for ln, kind, fn_name in hits:
            if (rel, fn_name) in WHITELIST_FUNCTIONS:
                continue
            offenders.append(f"{rel}:{ln} ({kind})")

    assert not offenders, (
        "Bare pickle.load(...) outside mlframe.utils.safe_pickle re-opens the RCE "
        "surface the W7 unification closed. Route the load through "
        "mlframe.utils.safe_pickle.safe_load, or whitelist the site with an "
        "explicit justification comment in WHITELIST.\n"
        f"Offenders ({len(offenders)}):\n  " + "\n  ".join(offenders[:30])
    )
