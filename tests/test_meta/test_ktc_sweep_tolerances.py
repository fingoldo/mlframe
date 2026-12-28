"""Meta-test: a kernel-tuning equivalence sweep must not use a tolerance far looser than its own claim.

``sweep_backend_grid(..., equiv_rtol=, equiv_atol=)`` decides, on each host, whether a candidate backend is "equivalent enough" to be crowned the fastest. When
the two variants are the SAME arithmetic differing only in float64 reduction order, their real divergence is ~1e-12; a 5e-2 tolerance is then thirteen orders
too loose and can crown a genuinely divergent kernel - on MI values in the 0.001-0.5 range an ABSOLUTE 5e-2 can exceed the value being compared.

Sweeps that compare genuinely DIFFERENT algorithms (a rank binner vs a percentile-edge binner, DTW variants) legitimately need a loose tolerance; those are
listed in ``_USER_DEFERRED_LOOSE_TOLERANCE`` with the reason, so the gate fires only where the module itself claims bit-identity or FP-reorder-only divergence.
"""

from __future__ import annotations

import ast

import pytest
from py_ci_shared._core import nodes_of, walk
from tests.test_meta._gates_pass import pass_scan, tree_of
from tests.test_meta._repo_files import PACKAGE_DIR, repo_files

pytestmark = pytest.mark.timeout(3600)  # the first test of the shared pass runs this worker's part of it


MLFRAME_DIR = PACKAGE_DIR

_EXEMPT_PATH_FRAGMENTS = ("__pycache__", "tests", "legacy", "profiling", "explore")

# An FP-reorder twin diverges by a few ULP x O(cells); 1e-6 is already generous for that class.
_MAX_TOLERANCE = 1e-6

# "relpath::funcname" -> why a genuinely-different-algorithm comparison needs a loose tolerance.
_USER_DEFERRED_LOOSE_TOLERANCE: dict[str, str] = {
    "feature_selection/filters/_unary_credit_logit_cuda.py::_run_sweep": (
        "the device kernel accumulates its terms in float32 and the njit twin in double: the same Newton steps in two precisions, agreeing to about 1e-3 on likelihood-ratio statistics of 1 to 100. A tighter "
        "tolerance would crown the double build of the kernel (the only one that meets it), which times 16 to 32 times slower than the float32 build production runs on a consumer card. The kernel itself is pinned by "
        "tests/feature_selection/fe/unary_credit/test_unary_credit_logit_kernels.py: the double build to the numpy reference at 1e-8, the float32 build to 2e-3."
    ),
}


def _tolerance_kwargs(call: ast.Call) -> dict[str, float]:
    """``{'equiv_rtol': v, 'equiv_atol': v}`` for the literal tolerance kwargs on a sweep call."""
    out: dict[str, float] = {}
    for kw in call.keywords:
        if kw.arg in ("equiv_rtol", "equiv_atol") and isinstance(kw.value, ast.Constant):
            value = kw.value.value
            if isinstance(value, (int, float)):
                out[kw.arg] = float(value)
    return out


def _enclosing_function(tree: ast.Module, target: ast.Call) -> str:
    """Name of the function lexically containing ``target``, or ``"<module>"``."""
    for node in nodes_of(tree, ast.FunctionDef, ast.AsyncFunctionDef):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for child in walk(node):
                if child is target:
                    return node.name
    return "<module>"


def _files() -> list:
    """The files this check reads."""
    return [py for py in repo_files(MLFRAME_DIR) if not any(frag in py.parts for frag in _EXEMPT_PATH_FRAGMENTS)]


def _loose_sweeps_in_file(py) -> list[str]:
    """What one file contributes to this check."""
    out: list[str] = []
    tree = tree_of(py)
    if tree is None:
        return out
    rel = py.relative_to(MLFRAME_DIR).as_posix()
    for node in nodes_of(tree, ast.Call):
        fname = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
        if fname != "sweep_backend_grid":
            continue
        tols = _tolerance_kwargs(node)
        loose = {k: v for k, v in tols.items() if v > _MAX_TOLERANCE}
        if not loose:
            continue
        key = f"{rel}::{_enclosing_function(tree, node)}"
        if key in _USER_DEFERRED_LOOSE_TOLERANCE:
            continue
        out.append(f"{key} (line {node.lineno}) " + ", ".join(f"{k}={v:g}" for k, v in sorted(loose.items())))
    return out


_SCAN = pass_scan(_files, _loose_sweeps_in_file)


def _build_offending_list() -> list[str]:
    """``["relpath::fname equiv_rtol=..", ...]`` for every sweep whose tolerance exceeds the cap."""
    return [line for found in _SCAN.results().values() for line in found]


def test_no_ktc_sweep_uses_a_loose_equivalence_tolerance():
    """No backend-equivalence sweep accepts a divergence far larger than its own documented numerics."""
    offenders = _build_offending_list()
    assert not offenders, (
        f"{len(offenders)} kernel-tuning sweep(s) use an equivalence tolerance looser than {_MAX_TOLERANCE:g}. "
        "A sweep decides which backend a host runs, so a slack tolerance can crown a genuinely divergent kernel. "
        "Fix: tighten to the real FP-reorder divergence (e.g. equiv_rtol=1e-9, equiv_atol=1e-12) and bump the "
        "module's cache SALT so stale regions re-tune; or, if the two variants are genuinely different "
        "algorithms, add the entry to _USER_DEFERRED_LOOSE_TOLERANCE with the reason.\n  " + "\n  ".join(sorted(offenders))
    )
