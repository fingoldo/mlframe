"""A thread fan-out must not let two threads into a numba ``parallel=True`` kernel at once.

numba's default threading layer is not safe to enter concurrently from several Python threads. Linux mostly tolerates it; macOS aborts the process. mlframe's
first three-OS CI run crashed 92 xdist workers with ``Fatal Python error: Aborted``, every faulthandler dump showing multiple pool threads stopped at the same
``parallel=True`` call site in ``per_feature_edges``.

That instance is fixed, and this gate exists because the NEXT one is easy to add by accident: the pattern is ordinary and reads as obviously good -- fan work
out over columns or chunks, and let each worker call the fast kernel. Nothing about it looks wrong until it runs on macOS.

The rule is the shared gate ``py_ci_shared.nested_numba_parallel_guard``: a function that starts a pool or a thread and can reach a prange kernel, transitively and six hops deep, has to hold
``parallel_kernel_entry()`` around the call that leads there, or say ``# parallel-guarded: <reason>`` on the line that starts it. The allowlist records the modules where the answer was "this one cannot race".
"""

from __future__ import annotations

import ast
from pathlib import Path

from py_ci_shared._core import nodes_of
from py_ci_shared._core.scan import ParsedFile
from py_ci_shared.nested_numba_parallel_guard import assert_nested_numba_parallel_guard

from tests.test_meta._gates_pass import add_scan, gates
from tests.test_meta._repo_files import module_from_file, repo_files

SRC = Path(__file__).resolve().parents[2] / "src" / "mlframe"
_nested_parallel_scan = module_from_file(SRC / "_nested_parallel_scan.py")
SKIP_DIRS, is_parallel_kernel = _nested_parallel_scan.SKIP_DIRS, _nested_parallel_scan.is_parallel_kernel

#: Modules that start a pool and reach a prange kernel, but cannot have two threads inside one, with the
#: reason each is safe. A new entry needs that reason, not just a path.
_ALLOWLIST = {
    # Watchdog, not parallelism: the pool has one worker and the CALLING thread blocks on
    # ``_future.result(timeout=...)`` until it finishes, so exactly one thread is ever running work.
    "feature_selection/filters/_mrmr_fe_step/_step_pairmi.py",
}


_nested_guard = gates.add(
    assert_nested_numba_parallel_guard,
    SRC,
    guard_name="parallel_kernel_entry",
    allow=tuple(sorted(_ALLOWLIST)),
    joblib_any_backend=True,
    fan_out_calls=("parallel_run",),
    prefer_own_module=True,
    argument_callees=False,
)


def test_a_module_that_threads_into_a_prange_kernel_takes_the_guard():
    """Starting a pool or a thread whose workers can enter a prange kernel unguarded is what aborts the process on macOS."""
    _nested_guard()


def test_the_allowlist_still_describes_real_modules():
    """An entry for a module that no longer exists is archaeology, not an exemption."""
    missing = sorted(rel for rel in _ALLOWLIST if not (SRC / rel).exists())
    assert not missing, f"allowlisted modules no longer exist: {missing}"


#: Plain functions that already share a name with a kernel defined elsewhere; the list may shrink, a new entry is a rename waiting to happen.
_KNOWN_NAME_CLASHES = frozenset(
    {
        "feature_selection/filters/_family_maxt_counts_device.py::family_null_max_counts",
        "feature_selection/filters/_internals.py::_probe",
        "feature_selection/filters/_mrmr_fit_impl/_assign_support.py::_probe",
        "feature_selection/filters/composition.py::_score_pairs",
        "feature_selection/general.py::_occupied_bins",
        "metrics/_gpu_metrics.py::_probe",
        "models/rf_proximity.py::_proximity_kernel",
        "training/_polars_native_support.py::_probe",
        "utils/cublas_probe.py::_probe",
    }
)


def _function_names(parsed: ParsedFile) -> "tuple[frozenset[str], frozenset[str]]":
    """The names of a module's parallel kernels, and of its other plain functions."""
    kernels = frozenset(node.name for node in nodes_of(parsed.tree, ast.FunctionDef, ast.AsyncFunctionDef) if is_parallel_kernel(node))
    return kernels, frozenset(node.name for node in nodes_of(parsed.tree, ast.FunctionDef) if not is_parallel_kernel(node))


_functions = add_scan(lambda: [path for path in repo_files(SRC) if not SKIP_DIRS & set(path.relative_to(SRC).parts)], _function_names)


def test_a_plain_function_does_not_take_the_name_of_a_kernel():
    """The scanner resolves calls by name, so a pure-Python function sharing a kernel's name is reported as that kernel.

    A helper named like a kernel in a module on a pool's call path produces a finding for a kernel it never calls, and hides the real paths behind it.
    """
    by_module = _functions()
    kernels = frozenset().union(*(own for own, _ in by_module.values()))
    assert len(kernels) > 100, "hardly any parallel kernel found; the scan itself is broken"
    clashes = {f"{path.relative_to(SRC).as_posix()}::{name}" for path, (_, plain) in by_module.items() for name in plain & kernels}
    new = sorted(clashes - _KNOWN_NAME_CLASHES)
    assert not new, "rename these plain functions, a parallel=True kernel of the same name exists elsewhere:\n  " + "\n  ".join(new)
