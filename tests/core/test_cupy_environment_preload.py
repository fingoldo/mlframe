"""mlframe preloads ``cupy._environment`` with a directory-name duplicate check, so ``import cupy`` skips the metadata scan of every installed distribution."""

import os
import subprocess
import sys

import pytest

import mlframe


def _cuda_usable() -> bool:
    """Whether cupy imports and sees a CUDA device here (the subprocess below runs on the same host)."""
    try:
        import cupy

        return int(cupy.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


def test_distribution_names_are_read_from_directory_names(tmp_path, monkeypatch):
    """dist-info and egg-info names of cupy packages are found and normalised; other packages, and cupy-named non-distributions, are not."""
    for name in ("cupy_cuda12x-13.3.0.dist-info", "cupy-12.0.0.egg-info", "cupyx_helper.py", "cupy", "numpy-1.26.0.dist-info", "cupy_rocm_5_0-13.0.0.dist-info"):
        (tmp_path / name).mkdir()
    monkeypatch.setattr(sys, "path", [str(tmp_path)])
    assert mlframe._cupy_distributions_on_path() == {"cupy-cuda12x", "cupy", "cupy-rocm-5-0"}


@pytest.mark.skipif(not _cuda_usable(), reason="no usable CUDA device")
def test_a_fresh_process_preloads_the_environment_and_cupy_still_works():
    """In a new interpreter importing mlframe registers ``cupy._environment`` without importing cupy, and cupy then imports and computes."""
    code = (
        "import sys, mlframe\n"
        "print('pre', 'cupy._environment' in sys.modules)\n"
        "import cupy\n"
        "print('same', sys.modules['cupy._environment'] is cupy._environment)\n"
        "print('sum', int(cupy.arange(4).sum()))\n"
    )
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "pre True" in out.stdout and "same True" in out.stdout and "sum 6" in out.stdout


def test_more_than_one_cupy_distribution_still_runs_cupys_own_check():
    """In a fresh process, the replacement check defers to cupy's original (its metadata scan, which warns on duplicates) only when the directory scan sees two cupy distributions."""
    pytest.importorskip("cupy")
    code = (
        "import sys, importlib.metadata as md, mlframe\n"
        "env = sys.modules['cupy._environment']\n"
        "calls = []\n"
        "real = md.distributions\n"
        "md.distributions = lambda *a, **k: (calls.append(1), real(*a, **k))[1]\n"
        "env._detect_duplicate_installation()\n"
        "print('single', len(calls))\n"
        "mlframe._cupy_distributions_on_path = lambda: {'cupy', 'cupy-cuda12x'}\n"
        "env._detect_duplicate_installation()\n"
        "print('double', len(calls))\n"
    )
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "single 0" in out.stdout, out.stdout
    assert "double 1" in out.stdout, out.stdout
