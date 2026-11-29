"""22-F10: a call resolves to the function defined in the caller's own module, even when other modules define the same name first."""

from __future__ import annotations

from mlframe import _nested_parallel_scan as scan


def _write(root, name, body):
    """Write one module of the synthetic package."""
    (root / name).write_text(body, encoding="utf-8")


def test_own_module_definition_is_followed_past_same_named_ones(tmp_path):
    """Three other modules define ``helper`` before the pool module does; the unguarded kernel behind the pool module's own helper is still reported."""
    for i in range(3):
        _write(tmp_path, f"a{i}.py", "def helper():\n    return 1\n")
    _write(
        tmp_path,
        "z.py",
        "from numba import njit, prange\n\n"
        "@njit(parallel=True)\n"
        "def kern(x):\n    for i in prange(3):\n        x[i] = 0\n\n"
        "def helper():\n    kern(None)\n\n"
        "def run():\n    from concurrent.futures import ThreadPoolExecutor\n    ThreadPoolExecutor(2).submit(helper)\n    helper()\n",
    )
    pkg = scan.Package(tmp_path)
    starts = [(p, f) for p, f in pkg.pools if f == "run"]
    assert starts
    found = pkg.reachable_kernels(*starts[0])
    assert "kern" in found
