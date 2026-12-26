"""A thread fan-out must not let two threads into a numba ``parallel=True`` kernel at once.

numba's default threading layer is not safe to enter concurrently from several Python threads. Linux mostly tolerates it; macOS aborts the process. mlframe's
first three-OS CI run crashed 92 xdist workers with ``Fatal Python error: Aborted``, every faulthandler dump showing multiple pool threads stopped at the same
``parallel=True`` call site in ``per_feature_edges``.

That instance is fixed, and this gate exists because the NEXT one is easy to add by accident: the pattern is ordinary and reads as obviously good -- fan work
out over columns or chunks, and let each worker call the fast kernel. Nothing about it looks wrong until it runs on macOS.

The rule: a module that BOTH starts a thread pool AND can REACH a prange kernel -- transitively, not just by calling one directly -- has to import
``mlframe._numba_parallel_guard``. Transitively matters, and is the whole reason this file is not two lines shorter: the crash that motivated it ran
``per_feature_edges`` -> ``edges_fayyad_irani`` -> ``mdlp_bin_edges`` -> ``_mdlp_recurse_validated_bfs`` -> the kernel, four hops from the pool, and a
same-module check sees none of that. The walk goes six deep rather than four: CI found a fifth-hop path after the first round of guarding, so a depth chosen to
reach the last known bug reaches only the last known bug.

Whether the guard is held at exactly the right call is not something a static check can decide, so this asserts that the author was made to think about it, and
the allowlist records the modules where the answer was "this one cannot race" along with why.
"""

from __future__ import annotations

from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src" / "mlframe"
_SKIP_DIRS = frozenset({"_benchmarks", "legacy", "benchmarks", "profiling", "__pycache__"})

#: Modules that start a pool and reach a prange kernel, but cannot have two threads inside one, with the
#: reason each is safe. A new entry needs that reason, not just a path.
_ALLOWLIST = {
    # Watchdog, not parallelism: the pool has one worker and the CALLING thread blocks on
    # ``_future.result(timeout=...)`` until it finishes, so exactly one thread is ever running work.
    "feature_selection/filters/_mrmr_fe_step/_step_pairmi.py",
}


@pytest.fixture(scope="module")
def package():
    """The parsed call graph, built by the scanner this gate shares its logic with.

    Imported rather than reimplemented: the walk has to know about dispatch tables, guarded modules and how deep to go, and two copies of that would drift. The
    first version of this file DID carry its own copy, and the copies disagreed within a day -- the scanner learned to follow ``{"name": kernel}`` lookup tables
    after CI found a crash through one, and this gate would still have been blind to it.
    """
    from mlframe._nested_parallel_scan import Package

    return Package(SRC)


def test_a_module_that_threads_into_a_prange_kernel_takes_the_guard(package):
    """Starting a pool whose workers can enter a prange kernel is what aborts the process on macOS."""
    offenders = []
    for path, fname in package.pools:
        rel = path.relative_to(SRC).as_posix()
        if rel in _ALLOWLIST:
            continue
        for kernel, trail in sorted(package.reachable_kernels(path, fname).items()):
            offenders.append(f"{rel}::{fname} -> {kernel}  ({trail})")

    assert not offenders, (
        "these start a thread pool and can reach an unguarded numba parallel=True kernel:\n  "
        + "\n  ".join(offenders)
        + "\n\nTwo threads inside one prange region aborts the process on macOS. Hold "
        "parallel_kernel_entry() around the kernel call -- preferably at a shared dispatcher, which covers "
        "every caller -- or add the module to _ALLOWLIST with the reason it cannot race. "
        "`python -m mlframe._nested_parallel_scan` prints these paths outside pytest."
    )


def test_the_allowlist_still_describes_real_modules():
    """An entry for a module that no longer exists is archaeology, not an exemption."""
    missing = sorted(rel for rel in _ALLOWLIST if not (SRC / rel).exists())
    assert not missing, f"allowlisted modules no longer exist: {missing}"


def test_the_guard_serialises_entry(monkeypatch, request):
    """The guard is only worth importing if it actually excludes a second THREAD -- but is reentrant on
    the same thread (nested guards must not deadlock, see the module's own docstring)."""
    import threading

    from mlframe import _numba_parallel_guard as guard
    from mlframe._numba_parallel_guard import parallel_kernel_entry

    # the lock is what protects a threading layer that cannot be entered concurrently (workqueue); under TBB the guard is a no-op by design, so this test pins the locked mode
    monkeypatch.setenv("MLFRAME_NUMBA_PARALLEL_GUARD", "always")
    guard._concurrent_entry_ok.cache_clear()
    request.addfinalizer(guard._concurrent_entry_ok.cache_clear)  # the forced answer must not outlive this test
    lock = parallel_kernel_entry()
    assert lock is parallel_kernel_entry(), "each call handed back a different lock; nothing would be serialised"

    # Same thread: reentrant, must NOT deadlock or fail to acquire.
    with lock:
        assert lock.acquire(blocking=False), "the guard must be reentrant on the SAME thread"
        lock.release()

    # Different thread: must be excluded while the holder is inside.
    other_thread_acquired = threading.Event()
    other_thread_done = threading.Event()

    def _try_from_other_thread():
        """Attempt a non-blocking acquire from a second thread while the main thread holds the lock."""
        if lock.acquire(blocking=False):
            other_thread_acquired.set()
            lock.release()
        other_thread_done.set()

    with lock:
        t = threading.Thread(target=_try_from_other_thread)
        t.start()
        t.join(timeout=5)

    assert other_thread_done.is_set(), "the other thread never finished its attempt"
    assert not other_thread_acquired.is_set(), "a second thread could enter while the first was inside"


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


def test_a_plain_function_does_not_take_the_name_of_a_kernel(package):
    """The scanner resolves calls by name, so a pure-Python function sharing a kernel's name is reported as that kernel.

    A helper named like a kernel in a module on a pool's call path produces a finding for a kernel it never calls, and hides the real paths behind it.
    """
    import ast

    from mlframe._nested_parallel_scan import is_parallel_kernel

    assert package.kernels, "no parallel kernel found; the scan itself is broken"
    clashes = set()
    for path in sorted({p for paths in package.where.values() for p in paths}):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):  # one-parse-ok: re-reads only the files that define a parallel kernel
            if isinstance(node, ast.FunctionDef) and node.name in package.kernels and not is_parallel_kernel(node):
                clashes.add(f"{path.relative_to(SRC).as_posix()}::{node.name}")
    new = sorted(clashes - _KNOWN_NAME_CLASHES)
    assert not new, "rename these plain functions, a parallel=True kernel of the same name exists elsewhere:\n  " + "\n  ".join(new)
