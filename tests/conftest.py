"""
Root pytest fixtures shared across all test modules.
"""

import gc
import os
import shutil
import sys
import time
import warnings

# A run of the meta-tests alone reads sources and does no numeric work, but every BLAS / OpenMP pool commits memory per core and the CUDA warm-up below
# adds the device context: together about 0.7 GB. Set before anything imports numpy; xdist workers inherit the variables.
_PATH_ARGS = [a.replace("\\", "/") for a in sys.argv[1:] if not a.startswith("-") and a.replace("\\", "/").startswith("tests")]
if _PATH_ARGS and all(a.startswith("tests/test_meta") for a in _PATH_ARGS):
    os.environ["MLFRAME_META_ONLY"] = "1"
if os.environ.get("MLFRAME_META_ONLY") == "1":
    for _name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(_name, "1")
    try:  # pytest-randomly calls every registered seeder, and thinc's one imports torch and cupy: about 0.7 GB for a run that draws no random numbers there
        import pytest_randomly

        pytest_randomly.entrypoint_reseeds = []
    except ImportError:
        pass

if os.environ.get("MLFRAME_META_ONLY") != "1":  # the meta-tests read source: no property is tested there, and the import brings polars and numba
    try:  # the suite's default Hypothesis profile is chosen here, not as a side effect of importing mlframe.testing.parametric
        from mlframe.testing.parametric import load_selected_profile as _load_selected_hypothesis_profile

        _load_selected_hypothesis_profile()
    except ImportError:  # hypothesis is optional
        pass

# Best-effort silence for native-stderr chatter from Intel OpenMP. BLAS xerbla output ("** On entry to DLASCLS parameter number 4 had an illegal value") is
# printed from C via stderr and bypasses OPENBLAS_VERBOSE / MKL_VERBOSE flags;
# filter THOSE at the log boundary instead (PowerShell ``| Where-Object {
# $_ -notmatch '^ \*\* On entry to D[A-Z]+ parameter' } | Tee-Object``).
# KMP_WARNINGS does cleanly silence Intel OpenMP runtime chatter, so keep it.
os.environ.setdefault("KMP_WARNINGS", "off")
# Stream test output line-by-line: by default Python buffers stdout under non-tty pipes (CI tail commands, IDE log panels, tee). Unbuffered output makes `pytest -s` actually-streaming so long-running tests show progress instead of opaque mid-test silence. Operators forcing buffered mode can pre-set the env var to 0.
os.environ.setdefault("PYTHONUNBUFFERED", "1")
# Make CuBLAS pickable under ``torch.use_deterministic_algorithms(True)``. Lightning's ``Trainer(deterministic="warn")`` -- used by the recurrent training path --
# requests deterministic algorithms but PyTorch ≥ CUDA 10.2 needs ``CUBLAS_WORKSPACE_CONFIG`` set BEFORE CuBLAS loads, otherwise every matmul fires a
# "Deterministic behavior was enabled but this operation is not deterministic" UserWarning per backward pass. Set the documented ``:4096:8`` workspace size
# (PyTorch CONTRIBUTING.md + NVIDIA cuBLAS docs). Pre-set by operator wins (the alternative ``:16:8`` slot trades workspace for memory).
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
# Claim torch's CUDA (cuBLAS) context BEFORE any test imports mlframe (which pulls cupy + numba.cuda). On some GPUs (observed: RTX 500 Ada laptop, CUDA 12.8)
# letting cupy AND numba.cuda establish the device context first leaves torch's cublasSgemm raising CUBLAS_STATUS_INVALID_VALUE on EVERY matmul for the rest of
# the process -- a one-way corruption, so a later warm-up cannot recover it. Done at conftest import time (before collection imports mlframe) a tiny matmul claims
# torch's cublas handle first and keeps it healthy regardless of later cupy/numba init order. Guarded so CPU-only runs (CUDA_VISIBLE_DEVICES="") and no-torch /
# no-GPU hosts are unaffected; failures are non-fatal.
if os.environ.get("CUDA_VISIBLE_DEVICES") != "" and os.environ.get("MLFRAME_META_ONLY") != "1":
    try:
        import torch as _torch_warm

        if _torch_warm.cuda.is_available():
            _wm = _torch_warm.randn(8, 8, device="cuda")
            _ = _wm @ _wm
            _torch_warm.cuda.synchronize()
            del _wm
    except Exception:  # nosec B110 -- best-effort cleanup/optional step; failure here never masks this test's own assertions
        pass
# Headless tests MUST use the non-GUI Agg backend. The DSL render path renders each chart in a ThreadPoolExecutor worker (render_and_save); under an interactive
# backend (TkAgg on a desktop) Tk calls from a non-main thread hang ("main thread is not in main loop"), tripping the 60s render-thread timeout so EVERY chart is
# silently dropped -- which made suite-render tests (e.g. test_ensembling_chart_artifacts) flip pass/fail with the ambient backend.
os.environ.setdefault("MPLBACKEND", "Agg")

# Isolate the per-host kernel_tuning_cache from the developer's real ``~/.pyutilz`` cache for the whole test session. Cache-dependent dispatch tests (per_member /
# dtw / cat-perm / batch_pair_mi backend choice) assert the un-tuned FALLBACK behaviour; on a dev box whose real cache was populated by a prior production sweep
# they would instead read the swept ``backend_choice`` (e.g. numpy-wins) and fail. Routing to a per-process tmp dir also stops the suite from polluting the real
# cache. ``load_or_create()`` binds the dir at first construction, so the companion ``_reset_kernel_tuning_singleton`` autouse fixture resets the singleton per
# test so a test's own override takes effect.
import tempfile as _tempfile

_kt_worker = os.environ.get("PYTEST_XDIST_WORKER", "main")
os.environ["PYUTILZ_KERNEL_CACHE_DIR"] = os.path.join(_tempfile.gettempdir(), f"mlframe_test_kt_cache_{os.getpid()}_{_kt_worker}")
# Skip the on-miss auto-sweep during tests: with the cache isolated to an empty tmp dir, every cache-dependent dispatch would otherwise trigger a real
# (multi-second) kernel sweep on first call -- which both slows the suite and times out fallback-path tests. The caller's measurement-backed fallback is what
# those tests assert anyway. Dedicated sweep tests call ``run_*_sweep`` / ``ensure_*_tuning`` directly (unaffected by this gate).
os.environ.setdefault("PYUTILZ_KERNEL_DISABLE_SWEEP", "1")

# Auto-detect CUDA_PATH so cupy's ``_environment`` doesn't warn "CUDA path could not be detected" at import time. CuPy needs CUDA_PATH or CUDA_HOME to locate the
# toolkit DLLs / shared libs (libcudart, libcublas, libcudnn, nvrtc); without it the import succeeds but ``cuda.runtime.getDeviceCount()`` fails -- every
# gpu-marker test then skips with "no CUDA" even though the device + drivers are present. Pre-set by operator always wins. Probe the documented install roots in
# order; first hit becomes ``CUDA_PATH``.
if not (os.environ.get("CUDA_PATH") or os.environ.get("CUDA_HOME")):
    import glob as _cuda_glob_probe

    _cuda_candidates = [
        # Windows installer default
        os.path.join(os.environ.get("ProgramFiles", ""), "NVIDIA GPU Computing Toolkit", "CUDA"),
        # Common operator-relocated install drives (matches the testbed's ``D:\CUDA\v12.9`` layout)
        *(f"{_drive}:{os.sep}CUDA" for _drive in "DE"),
        # POSIX standard locations
        "/usr/local/cuda",
        "/opt/cuda",
    ]
    _cuda_found = None
    for _root in _cuda_candidates:
        if not os.path.isdir(_root):
            continue
        # Direct hit: the candidate IS a versioned CUDA install (``D:\CUDA\v12.9`` already contains ``bin/`` + ``include/``).
        if os.path.isdir(os.path.join(_root, "bin")):
            _cuda_found = _root
            break
        # Two-level hit: ``C:\Program Files\...\CUDA\v12.9``. Pick the highest-versioned subdir so multiple installs prefer the newest.
        _versions = sorted(_cuda_glob_probe.glob(os.path.join(_root, "v*")), reverse=True)
        for _ver in _versions:
            if os.path.isdir(os.path.join(_ver, "bin")):
                _cuda_found = _ver
                break
        if _cuda_found:
            break
    if _cuda_found:
        os.environ["CUDA_PATH"] = _cuda_found
        os.environ.setdefault("CUDA_HOME", _cuda_found)
    del _cuda_glob_probe, _cuda_candidates, _cuda_found
    try:
        del _root, _versions, _ver
    except NameError:
        pass

import pytest

from tests._module_state_reset import _reset_module_state


# ---------------------------------------------------------------------------
# CatBoost: per-pytest-xdist-worker ``train_dir`` so the widget's background thread can't trip ``PermissionError`` on a shared ``catboost_info`` write.
#
# Mechanism: CatBoost's ``_get_train_dir`` reads ``params.get('train_dir', 'catboost_info')`` -- defaulting to a CWD-relative ``catboost_info``. Under
# ``pytest-xdist`` all workers share the project directory as CWD, so they fight over the same ``catboost_info/catboost_training.json`` file. The widget's
# background thread (started when ``plot=True`` reaches a ``plot_wrapper``) reads that file every 1 second; if a sibling worker holds the write lock the read
# raises ``PermissionError`` and the unhandled-thread-exception warning surfaces in the test summary.
#
def _not_loaded_in_a_meta_run(package: str) -> bool:
    """Whether this run is the static meta-tests only and nothing imported *package*: a fixture then has nothing to guard, and must not load it itself
    (torch alone is about 490 MB)."""
    return os.environ.get("MLFRAME_META_ONLY") == "1" and package not in sys.modules


# Surgical autouse fixture that monkeypatches ``catboost.core._get_train_dir`` to default to a per-worker tmp directory when the caller didn't pass ``train_dir``
# explicitly. Worker isolation = no shared file = no race. No made-up env vars (``CATBOOST_NO_WIDGET`` does not exist in CatBoost), no touching prod source.
#
# Scoped to ``function`` (not ``session``) so each test's tmp_path stays unique -- shared session-wide train_dir would still concentrate writes in one directory
# per worker, just shifted off the project root.
# ---------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def _catboost_per_worker_train_dir(tmp_path, monkeypatch):
    """Redirect CatBoost's default ``train_dir`` to a per-test tmp dir so parallel workers don't race on one file."""
    if _not_loaded_in_a_meta_run("catboost"):
        return
    try:
        from catboost import core as _cb_core
    except ImportError:
        return  # CatBoost not installed -- nothing to isolate.
    _orig_get_train_dir = _cb_core._get_train_dir

    def _patched_get_train_dir(params):
        """Return the caller's explicit ``train_dir``, else a fresh per-worker tmp dir."""
        if not isinstance(params, dict) or "train_dir" in params:
            return _orig_get_train_dir(params)
        per_worker = tmp_path / "catboost_info"
        per_worker.mkdir(parents=True, exist_ok=True)
        return str(per_worker)

    monkeypatch.setattr(_cb_core, "_get_train_dir", _patched_get_train_dir)


# Auto-register synthetic-data fixtures from tests.training.synthetic so they're discoverable from tests outside tests/training (cross-package fixture sharing
# without per-test from-imports). Plugins listed here are loaded at conftest import time.
# The meta-tests read source and use none of them.
pytest_plugins = [] if os.environ.get("MLFRAME_META_ONLY") == "1" else ["tests.training.synthetic"]

try:
    import psutil
except ImportError:
    psutil = None


# ---------------------------------------------------------------------------
# Fast-mode support
#
# Enable via `pytest --fast` or `MLFRAME_FAST=1 pytest`.
#
# Parametrized tests that cover many equivalent variants (10 scalers, every dim-reducer, every optimizer) can call `fast_subset(values)` when building their
# `@pytest.mark.parametrize` lists. In fast mode this returns a single representative value, so the whole code path is still exercised but runtime stays short.
# Outside fast mode it's an identity function.
#
# parametrize decorators run at import time (before fixtures), so fast mode is keyed off the env var, not a pytest fixture. The CLI flag just sets the env var in
# pytest_configure.
# ---------------------------------------------------------------------------

_FAST_ENV = "MLFRAME_FAST"


def is_fast_mode() -> bool:
    """Return True when tests should run in reduced-variant fast mode."""
    return os.environ.get(_FAST_ENV, "").strip() not in ("", "0", "false", "False")


# Canonical module-level fast-mode flag. Subdir conftests historically defined their own ``IS_FAST_MODE`` snapshots; they should re-use this one.
IS_FAST_MODE = is_fast_mode()


def fast_subset(values, *, representative=None, keep: int = 1):
    """In fast mode return a single representative; otherwise return values unchanged.

    `values` may be any iterable of parametrize arguments (including `pytest.param(...)` entries). `representative` picks a specific entry when the first element
    isn't the desired one; if None, the first `keep` entries are kept.
    """
    if not is_fast_mode():
        return list(values)
    values = list(values)
    if not values:
        return values
    if representative is not None:
        for v in values:
            candidate = v.values[0] if hasattr(v, "values") else v
            if candidate == representative:
                return [v]
        # fall through if not found
    return values[:keep]


def fast_n_estimators(full: int, *, fast: int = 40, floor: int = 1) -> int:
    """Shrink a boosting/ensemble iteration budget in fast mode, else return ``full``.

    The `--fast` / `fast_subset` machinery only trims parametrize *variants*; it does nothing for the model dimension, so business-value tests that fit real
    LGBM/XGB/CatBoost models with ``n_estimators``/``iterations`` in the 200-300 range still pay full training cost under `--fast`. Wrap that budget in
    ``fast_n_estimators(300)`` to drop it (default 40) in fast mode while keeping the exact same code path exercised. Outside fast mode it is an identity.

    ``fast`` is clamped to ``[floor, full]`` so callers passing a budget already smaller than the fast target keep their (smaller) value.
    """
    if not is_fast_mode():
        return full
    return max(floor, min(fast, full))


def running_under_xdist() -> bool:
    """True when executing inside a pytest-xdist worker that runs alongside others (a ``-n`` run with more than one worker).

    A single worker (``-n 1``, the macOS CI shards) has no parallel load, which is what the ``no_xdist`` tests cannot take;
    treating it as parallel skipped those tests on every CI leg, so they never ran in CI at all.
    """
    if not os.environ.get("PYTEST_XDIST_WORKER"):
        return False
    try:
        return int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", "2")) > 1
    except ValueError:
        return True


def _need_cuda() -> bool:
    """Whether a usable CUDA device is available (used by GPU-marked tests to skip when it is not).

    Shared here so GPU test modules don't each duplicate the same try/except import guard.
    """
    try:
        from pyutilz.core.pythonlib import is_cuda_available

        return is_cuda_available()
    except Exception:
        return False


def _host_cpu_contended(min_other_python_procs: int = 5) -> bool:
    """True when enough OTHER python processes are running that a standalone (non-xdist) wall-clock perf test would flake from host contention.

    This repo runs many independent worktree sessions concurrently on the same physical machine (each running its own pytest process outside this one's control) --
    contention that ``running_under_xdist()`` cannot see because it only detects ``-n`` workers spawned by THIS pytest invocation. Aggregate ``cpu_percent`` is NOT
    a reliable signal here: on a high-core-count box, a dozen bursty sibling fits (numba JIT compiles, short numpy/BLAS calls separated by Python-level bookkeeping)
    can average well under 50% system-wide CPU while still starving any one process's wall-clock scheduling by 2-3x. Process COUNT is the robust signal -- each
    sibling session is a long-lived python.exe regardless of its instantaneous CPU burst state.
    """
    if psutil is None:
        return False
    try:
        this_pid = os.getpid()
        n_other = sum(1 for p in psutil.process_iter(["pid", "name"]) if p.info["pid"] != this_pid and p.info["name"] and "python" in p.info["name"].lower())
        return n_other >= min_other_python_procs
    except Exception:
        return False


def perf_time_budget(base_seconds: float, *, xdist_factor: float = 4.0, contention_factor: float = 4.0, numba_disabled_factor: float = 10.0) -> float:
    """Wall-clock time budgets are unreliable under parallel contention: a 2h full-suite run can starve any one worker for seconds, so a quiet-box budget that is
    correct standalone flakes under load. Multiply the budget when running under xdist, OR when system-wide CPU load indicates other concurrent processes (e.g.
    sibling worktree sessions on this shared machine) are contending for the same cores, so it still trips on a gross (order-of-magnitude) regression without
    flaking on transient scheduler stalls; a genuinely quiet box keeps the tight budget. Use for absolute ``elapsed <= budget`` assertions.

    Also widens under ``NUMBA_DISABLE_JIT=1`` (the nightly numba-coverage.yml job, which disables JIT so coverage.py can see inside @njit bodies): kernel-heavy code
    runs 10-1000x slower interpreted, per that workflow's own comments and ``numba_disabled_timeout``'s docstring above -- a tight budget tuned for the compiled
    path otherwise fails every kernel-heavy perf test on every nightly run regardless of a real regression. Multiplies on top of (not instead of) the
    xdist/contention widening -- both slowdowns are real and independent."""
    budget = base_seconds
    if running_under_xdist():
        budget *= xdist_factor
    elif _host_cpu_contended():
        budget *= contention_factor
    if os.environ.get("NUMBA_DISABLE_JIT") == "1":
        budget *= numba_disabled_factor
    return budget


def numba_disabled_timeout(base_seconds: int, *, factor: int = 4) -> int:
    """Widen a ``@pytest.mark.timeout(...)`` value when running under ``NUMBA_DISABLE_JIT=1``.

    The nightly ``numba-coverage.yml`` job runs these same test files with numba JIT compilation disabled (so coverage.py can see inside ``@njit`` bodies) --
    kernel-heavy tests run 10-1000x slower there than under normal JIT (see that workflow's own comments), so a tight explicit timeout override tuned for the fast
    (JIT-enabled) path can time out a test that is otherwise completely healthy. Evaluated once at collection time (module import), matching how
    ``@pytest.mark.timeout`` itself consumes a module-level constant.
    """
    if os.environ.get("NUMBA_DISABLE_JIT") == "1":
        return base_seconds * factor
    return base_seconds


skip_under_numba_disabled_jit = pytest.mark.skipif(
    os.environ.get("NUMBA_DISABLE_JIT") == "1",
    reason="meaningless under NUMBA_DISABLE_JIT=1: numba-vs-numpy speedup ratios and JIT-cache-artifact "
    "checks have no valid answer once compilation itself is disabled -- widening (perf_time_budget's "
    "own approach for wall-clock budgets) doesn't apply here since there is no amount of extra time "
    "that makes an uncompiled loop faster than numpy or produces a .nbi/.nbc cache file.",
)


skip_scale_test_under_numba_disabled_jit = pytest.mark.skipif(
    os.environ.get("NUMBA_DISABLE_JIT") == "1",
    reason="a SCALE probe cannot run interpreted. Unlike `numba_disabled_timeout`, which widens a budget that "
    "is merely tight, the work here is quadratic in the probe's own point: the pair-MI permutation null at "
    "p=200 is ~21k pairs x 25 shuffles x 4000 rows, ~2e9 inner iterations, which no timeout multiplier makes "
    "reachable in pure Python. Worse, the resulting pytest-timeout kill lands a traceback whose frame carries "
    "`tb_lineno=None`, and pytest's own formatter divides on it -- so the shard died with an INTERNALERROR "
    "before writing any coverage, taking the whole nightly job and its codecov merge down with it. The kernel "
    "these probes exercise is still covered interpreted by the small-p tests in the same run; only the "
    "at-scale no-crash assertion is dropped, and it is exercised at full size in the JIT-enabled CI.",
)


def perf_speedup_floor(base_ratio: float, *, xdist_factor: float = 0.6) -> float:
    """Speedup-ratio floors compress under ``-n`` contention. A ratio is measured from two arms run back-to-back in the same process, so contention hits both and the
    ratio is more load-robust than an absolute time -- but small absolute times still add noise. Relax the floor under xdist so a real win still passes; standalone
    keeps the full ratio. Never drops below 1.0x: a speedup test must still prove the fast path is at least not slower under load.

    Skips the calling test under ``NUMBA_DISABLE_JIT=1`` (the nightly kernel-body coverage run), where the "fast" arm is interpreted.
    """
    if os.environ.get("NUMBA_DISABLE_JIT") == "1":
        pytest.skip("a speedup ratio has no valid answer under NUMBA_DISABLE_JIT=1: the compiled arm runs interpreted")
    if not running_under_xdist():
        return base_ratio
    return max(1.0, base_ratio * xdist_factor)


def skip_if_host_contended(reason: str = "relative-speed assertion is unreliable under detected host contention") -> None:
    """Skip the calling test outright when running under xdist OR when sibling python processes indicate host contention (see ``_host_cpu_contended``).

    ``perf_speedup_floor`` already relaxes a speedup-ratio floor down to 1.0x under contention -- but 1.0x is the mathematical floor for a "must be faster" claim: a
    genuinely reversed ratio (the fast arm measuring SLOWER than the baseline under heavy scheduler noise) has no lower floor left to relax to, and a two-arm
    back-to-back measurement of a small (sub-second) operation is exactly the shape most sensitive to a single scheduling stall landing on one arm and not the
    other. For that class of test, skipping under detected contention (rather than flaking red) is the honest response: the assertion is un-measurable right now,
    not failing. Prefer ``perf_speedup_floor``/``perf_time_budget`` (which still assert, just relaxed) wherever the floor has room left; reach for this only once
    the floor is already pinned at its minimum.
    """
    if running_under_xdist() or _host_cpu_contended():
        pytest.skip(reason)


@pytest.fixture(autouse=True)
def _reset_kernel_tuning_singleton():
    """``KernelTuningCache.load_or_create()`` returns a process singleton that binds its cache dir at first construction, so a per-test ``PYUTILZ_KERNEL_CACHE_DIR``
    override (or the session-default isolation set at the top of this file) is otherwise ignored once any earlier test has constructed it. Reset the module
    singleton around each test so the isolated dir actually takes effect and cache-dependent dispatch tests see a clean per-host cache."""
    if _not_loaded_in_a_meta_run("pyutilz"):
        yield
        return
    try:
        from pyutilz.performance.kernel_tuning import cache as _ktc
    except Exception:
        _ktc = None
    if _ktc is not None:
        _ktc._DEFAULT_INSTANCE = None
    yield
    if _ktc is not None:
        try:
            _ktc._DEFAULT_INSTANCE = None
        except Exception:  # nosec B110 -- best-effort cleanup/optional step; failure here never masks this test's own assertions
            pass


@pytest.fixture(autouse=True)
def _clear_pre_pipeline_cache():
    """Start every test with an empty process-wide pre-pipeline LRU.

    ``_apply_pre_pipeline_transforms`` reuses an already fitted pipeline for identical (train frame, pipeline structure, target) inputs, and
    that cache outlives the suite call. A test that asserts a selector IS fitted therefore passed or failed depending on whether an earlier
    test had fitted the same pipeline on the same synthetic frame (``test_selector_model_is_loaded_not_retrained_on_rerun`` after
    ``test_changed_input_columns_still_invalidate_selector_model``). Only touched when the module is already imported, so light tests pay nothing.
    """
    module = sys.modules.get("mlframe.training.pipeline._pipeline_cache")
    if module is not None:
        module._pre_pipeline_cache_clear()
    yield


@pytest.fixture(autouse=True)
def _snapshot_restore_default_tuning_cache():
    """Snapshot/restore ``pyutilz``'s process-global ``_DEFAULT_CACHE`` singleton around every test.

    ``register_default_cache()`` unconditionally reassigns this module attribute (used by every ``KernelTuningCache.get_or_tune`` call's on-miss ``_fb()`` layer),
    and -- unlike ``_DEFAULT_INSTANCE`` above -- nothing was resetting it between tests. mlframe's own ``_register_default_tuning_cache()`` (module-import-time, see
    ``_kernel_tuning.py``) sets it ONCE per worker process to the real production default; any test that calls ``register_default_cache()`` with test-local data
    (e.g. ``test_gen_default_tuning.py``) was permanently overwriting that production default for every OTHER test sharing the same xdist worker for the rest of the
    process's life -- a genuine "never rebind a module singleton without snapshot/restore" test-pollution bug (this session's own standing rule), not a timing
    flake. Save/restore (not reset-to-None) so tests that don't touch it see no change, and the ambient production default is preserved for everyone else."""
    if _not_loaded_in_a_meta_run("pyutilz"):
        yield
        return
    try:
        from pyutilz.performance.kernel_tuning import cache as _ktc_cache
    except Exception:
        _ktc_cache = None
    _prev = getattr(_ktc_cache, "_DEFAULT_CACHE", None) if _ktc_cache is not None else None
    yield
    if _ktc_cache is not None:
        try:
            _ktc_cache._DEFAULT_CACHE = _prev
        except Exception:  # nosec B110 -- best-effort cleanup/optional step; failure here never masks this test's own assertions
            pass


@pytest.fixture(autouse=True)
def _isolate_reporting_render_overrides(monkeypatch):
    """Start every test with the reporting layer's process-wide render switches unset, and put them back afterwards.

    The per-format-subfolder and inline-display overrides are thread-local, so on an xdist worker they outlive the test that set them. A suite run sets both for its
    duration and restores them at the end; one that raises before the restore leaves them on, and every later chart test on that worker writes to ``png/<name>.png``
    instead of ``<name>.png``. Which test leaks depends on the shard's order, so it showed up only on the macOS shards - three INV-6 chart tests failed there while
    passing everywhere else.
    """
    monkeypatch.delenv("MLFRAME_PLOT_FORMAT_SUBFOLDERS", raising=False)
    _save = sys.modules.get("mlframe.reporting.renderers.save")
    if _save is None:  # nothing imported it yet, so there is nothing to clear; importing it here would load plotly and matplotlib for every test
        yield
        _save = sys.modules.get("mlframe.reporting.renderers.save")
        if _save is not None:
            _save.set_format_subfolders(None)
            _save.set_inline_display_mode(None)
        return
    set_format_subfolders, set_inline_display_mode = _save.set_format_subfolders, _save.set_inline_display_mode
    prior_sub = getattr(_save._SUBFOLDER_OVERRIDE, "value", _save._UNSET)
    prior_inline = getattr(_save._INLINE_OVERRIDE, "value", _save._UNSET)
    set_format_subfolders(None)
    set_inline_display_mode(None)
    yield
    _save._SUBFOLDER_OVERRIDE.value = prior_sub
    _save._INLINE_OVERRIDE.value = prior_inline

@pytest.fixture(autouse=True)
def _reset_log_throttle_counts():
    """Start every test with empty per-call-site log throttle counts, so a test's caplog assertion never meets a site silenced by an earlier test."""
    if _not_loaded_in_a_meta_run("mlframe"):
        yield
        return
    from mlframe.utils.log_throttle import reset_throttle_counts

    reset_throttle_counts()
    yield


@pytest.fixture(autouse=True)
def _clear_pin_memory_env_override(monkeypatch):
    """Clear MLFRAME_MLP_PIN_MEMORY before every test so an operator's ambient shell-level override (set to work around a driver/CUDA-toolkit pinned-memory teardown
    crash during a real -n xdist run) doesn't silently break tests that assert the auto-detected default. A test that wants to exercise the override still sets it
    explicitly via monkeypatch.setenv(...), which runs after this fixture and wins for that test."""
    monkeypatch.delenv("MLFRAME_MLP_PIN_MEMORY", raising=False)


def require_polars_ds():
    """Skip the calling test when ``polars-ds`` is not importable. Single source of truth so the 8x duplicated `pytest.importorskip("polars_ds")` calls in
    `tests/inference/`, `tests/training/test_pipeline.py`, and `tests/training/test_polarsds_pipeline_json_proxy.py` can collapse to one helper invocation. Keeps
    the importorskip reason consistent and centralises the gate when polars-ds gating changes."""
    return pytest.importorskip(
        "polars_ds",
        reason="polars-ds optional extra not installed; tests exercising the polars-native PreprocessingBackendConfig fastpath are skipped",
    )


def pytest_sessionfinish(session, exitstatus):
    """Release persistent GPU buffers (the friend-graph / MI ``_GPU_POOL`` + cupy memory pools) while the CUDA context is still alive, in a controlled order. Freeing
    them during interpreter atexit -- alongside torch's and numba.cuda's own CUDA teardown -- has heap-corrupted the worker (0xc0000374) on this multi-CUDA-library
    host (cupy-cu12 + numba-cuda-12.9 + torch-cu128). Best-effort; never raises."""
    try:
        # A module nobody imported holds no buffers; importing it here at the end of every session (and in every xdist worker) loaded the whole filters stack.
        _gpu = sys.modules.get("mlframe.feature_selection.filters.gpu")
        if _gpu is not None:
            _gpu._GPU_POOL.free()
    except Exception:  # nosec B110 -- best-effort cleanup/optional step; failure here never masks this test's own assertions
        pass
    try:
        _cp = sys.modules.get("cupy")  # without cupy in sys.modules no pool exists
        if _cp is not None:
            _cp.get_default_memory_pool().free_all_blocks()
            _cp.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:  # nosec B110 -- best-effort cleanup/optional step; failure here never masks this test's own assertions
        pass


def pytest_addoption(parser):
    """Register the ``--fast`` / ``--run-fuzz`` / ``--run-biz-transformer`` CLI flags."""
    parser.addoption(
        "--fast",
        action="store_true",
        default=False,
        help=f"Fast mode: parametrized tests run one representative variant per group (also enabled by {_FAST_ENV}=1).",
    )
    parser.addoption(
        "--run-fuzz",
        action="store_true",
        default=False,
        help="Include long-running fuzz-combo tests (test_fuzz_suite, "
        "test_fuzz_3way_suite, ...). They are deselected by default even "
        "without --fast because each runs ~150 combos through the suite.",
    )
    parser.addoption(
        "--run-biz-transformer",
        action="store_true",
        default=False,
        help="Include the feature_engineering/transformer/test_biz_val_*.py "
        "business-value tests. Each fits multiple boostings on real "
        "datasets (kin8nm, mammography, California Housing, ...) and "
        "takes minutes per case; deselected from the default run.",
    )
    parser.addoption(
        "--run-heavy-automl",
        action="store_true",
        default=False,
        help="Include the AutoGluon/LAMA real-training tests in tests/training/test_automl.py "
        "(heavy optional deps, minutes per case); deselected from the default run. Unlike a bare "
        "@pytest.mark.skip, these are collected and explicitly deselected so they're visible/runnable "
        "-- see x_test_suite_architecture.md finding F8.",
    )


_CUDA_ENV_AT_START = {name: os.environ.get(name) for name in ("CUDA_VISIBLE_DEVICES", "MLFRAME_DISABLE_GPU")}


def _restore_gpu_visibility_env() -> None:
    """Put the GPU-visibility variables back to what the process started with.

    Several benchmark modules under ``mlframe.feature_selection._benchmarks`` hide the GPU at import (``os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")``) for their own command-line run, and a test module
    that imports one does it at COLLECTION, so every GPU test of the process then ran with the GPU switched off (``gpu_globally_disabled()``) and the device kernels answered ``None``: 80 GPU tests failed in a
    whole-directory run and passed alone."""
    for name, value in _CUDA_ENV_AT_START.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


_NUMBA_LAYER_REQUESTED = os.environ.get("NUMBA_THREADING_LAYER", "").strip().lower()
_NUMBA_LAYER_PINNABLE = sys.platform == "darwin" and _NUMBA_LAYER_REQUESTED in ("omp", "tbb")


def _load_requested_numba_layer_now() -> None:
    """macOS CI: make numba load the threading layer the job asked for while this process starts, instead of leaving the choice to whichever kernel compiles first.

    Numba picks its threading layer once, inside the first ``parallel=True`` compile, from the environment of THAT moment. Its macOS alternative, ``workqueue``, aborts the whole process when two Python
    threads are inside parallel regions at once ("Concurrent access has been detected"), and macOS CI shards lost pytest workers that way although the job's own diagnostic step (a fresh ``python -``)
    reported the requested ``omp``. Loading the layer here, at conftest import, takes the choice out of the test run: a layer that cannot be loaded raises numba's own "No threading layer could be loaded" at once.
    A no-op on every other platform and on hosts that requested no layer.
    """
    if not _NUMBA_LAYER_PINNABLE:
        return
    from numba.np.ufunc.parallel import _launch_threads

    _launch_threads()


_load_requested_numba_layer_now()


@pytest.fixture(scope="session", autouse=True)
def _numba_runs_the_threading_layer_the_job_asked_for():
    """macOS CI: fail the worker before its first test, naming the layer, when numba runs another threading layer than the job requested.

    A worker on ``workqueue`` used to show up only as a dozen unrelated ``worker 'gwN' crashed`` lines hours into a shard; the message here carries the requested layer, the one numba is on and
    the variables that decide it. Reads the already-chosen layer, so it compiles nothing.
    """
    if _NUMBA_LAYER_PINNABLE:
        import numba

        picked = str(numba.threading_layer())
        if picked != _NUMBA_LAYER_REQUESTED:
            pytest.fail(
                f"numba runs the {picked!r} threading layer in this process although the job requested {_NUMBA_LAYER_REQUESTED!r}; concurrent parallel regions would abort it. "
                f"NUMBA_THREADING_LAYER now={os.environ.get('NUMBA_THREADING_LAYER')!r}, DYLD_LIBRARY_PATH={os.environ.get('DYLD_LIBRARY_PATH')!r}, "
                f"numba.config.THREADING_LAYER={numba.config.THREADING_LAYER!r}, interpreter={sys.executable}",
                pytrace=False,
            )
    yield


def pytest_configure(config):
    """Wire ``--fast`` into the fast-mode env var and register conftest-private markers."""
    if config.getoption("--fast"):
        os.environ[_FAST_ENV] = "1"
    # Markers ``slow_only`` / ``no_xdist`` are registered in pyproject.toml ``[tool.pytest.ini_options].markers``; double-registering here invites silent description
    # drift (audit D2 P2 #18). The conftest only registers markers that are conftest-private (defined and skipped here) or unique to the option-flag pattern that the
    # marker docs in pyproject would not naturally cover.
    config.addinivalue_line(
        "markers",
        "fuzz: long-running fuzz-combo test; deselected unless --run-fuzz is passed.",
    )
    config.addinivalue_line(
        "markers",
        "biz_transformer: feature_engineering/transformer biz_val test (real datasets, multi-boosting); deselected unless --run-biz-transformer is passed.",
    )
    config.addinivalue_line(
        "markers",
        "heavy_automl: real AutoGluon/LAMA training test (heavy optional deps); deselected unless --run-heavy-automl is passed.",
    )
    config.addinivalue_line(
        "markers",
        "tolerates_convergence_warning: ignore sklearn ConvergenceWarning and the lbfgs / 'Objective did not converge' messages for this test; "
        "by default they are reported in the warnings summary so a convergence regression is visible.",
    )
    # pytest-progress defines its pytest_xdist_node_collection_finished hookimpl whenever the xdist PACKAGE is importable, not whether the xdist pytest PLUGIN is
    # registered. Running with an explicit ``-p no:xdist`` leaves xdist installed but unregisters the plugin, so that hookimpl is left with no matching hookspec --
    # pluggy's next check_pending() raises PluginValidationError before collection even starts (crashes the whole run, not just xdist features). Strip
    # pytest-progress's hookimpls in that case so ``-p no:xdist`` alone works; ``--show-progress`` output is simply unavailable without xdist, which is an acceptable
    # degradation versus an unrunnable suite.
    if config.pluginmanager.get_plugin("xdist") is None:
        _progress_plugin = config.pluginmanager.get_plugin("progress")
        if _progress_plugin is not None:
            config.pluginmanager.unregister(_progress_plugin)
    _install_macos_lgb_crash_skip()


def _install_macos_lgb_crash_skip() -> None:
    """On macOS, turn any real LightGBM Dataset construction into a clean pytest skip instead of a crash.

    Upstream libomp bug (audits/ci_review_2026-09-08/_TRACKER.md, X5): LightGBM's Dataset construction crashes the interpreter on macOS CI with EXC_BAD_ACCESS
    inside libomp.dylib's own thread-pool init -- confirmed a genuine libomp defect, not an mlframe or LightGBM bug, reproducing regardless of thread-count config
    (n_jobs, OMP_NUM_THREADS) and across libomp versions. Per-test ``skipif`` markers on the handful of tests found crashing turned out to badly undercount the real
    exposure:
    a repo-wide grep found ``mlframe_models=["lgb"]`` (or a training path that reaches it implicitly) in 39+ test files, any of which can crash the same way, with
    new ones surfacing one CI round at a time as each got exercised. Enumerating them by hand does not converge.

    Instead of gating at the test level, this monkeypatches ``lightgbm.basic.Dataset.construct`` -- the single choke point EVERY LightGBM fit path passes through
    (``Booster.__init__`` calls ``train_set.construct()``, and every sklearn ``.fit()`` / ``lgb.train()`` / mlframe's ``lgb_shim.py`` construct a ``Booster`` to
    actually train) -- so any test that reaches real LightGBM training on macOS gets a clean skip instead of a segfault, with zero risk of missing a future call
    site the way manual per-test marking already did twice.

    ``pytest.skip()`` raises ``_pytest.outcomes.Skipped``, a ``BaseException`` (deliberately NOT an ``Exception`` subclass, precisely so a broad ``except
    Exception:`` deep in application code -- as this repo's own CLAUDE.md flags as a real hazard -- cannot swallow it before it reaches pytest's runner), so it
    propagates cleanly through however many mlframe call frames sit between the test body and this patched method.

    Opt-out: ``MLFRAME_TESTS_ALLOW_MACOS_LGB_FIT=1``, e.g. to verify whether a future libomp/LightGBM release has actually fixed the crash upstream.
    """
    import sys

    if sys.platform != "darwin":
        return
    if os.environ.get("MLFRAME_TESTS_ALLOW_MACOS_LGB_FIT", "").strip() not in ("", "0", "false", "False"):
        return
    try:
        import lightgbm.basic
    except ImportError:
        return

    def _construct_or_skip(self, *args, **kwargs):
        """Skip instead of crashing the interpreter -- see _install_macos_lgb_crash_skip's docstring.

        Clears mlframe.training.lgb_shim's process-wide Dataset cache FIRST: lgb_shim caches the raw Dataset object (keyed on the X/categorical-feature signature)
        before ever calling ``.construct()`` on it (construction happens lazily inside ``lightgbm.train()``), so skipping construct still leaves an unconstructed
        (``_handle=None``) Dataset sitting in that cache -- poisoning every LATER test that happens to build an X of the same shape/dtype, which then hits the cache-HIT
        path and calls ``.num_data()`` on the never-constructed object, raising ``lightgbm.basic.LightGBMError: Cannot get num_data before construct dataset`` instead
        of the clean skip its OWN Dataset construction would have gotten (confirmed live: CI run 34703435856, tests/training/test_lgb_shim_init_score_cache_hit.py and 3
        siblings failed this exact way after an unrelated earlier test in the same shard populated the cache and got skipped here).
        """
        try:
            from mlframe.training.lgb_shim import _lgb_cache_clear

            _lgb_cache_clear()
        except Exception as e:  # nosec B110 - best-effort cache cleanup, must never block the skip itself
            import logging as _logging

            _logging.getLogger(__name__).debug("lgb_shim cache clear before macOS construct-skip failed: %s", e)
        pytest.skip(
            "macOS: LightGBM Dataset construction crashes inside libomp.dylib itself (upstream bug, "
            "not fixable from mlframe/test code -- see audits/ci_review_2026-09-08/_TRACKER.md, X5). "
            "Set MLFRAME_TESTS_ALLOW_MACOS_LGB_FIT=1 to bypass and verify a fixed libomp/LightGBM release."
        )

    # The replaced method stays reachable: tests that check what mlframe's import hook installed on the real native entry points read it back from here.
    _construct_or_skip._mlframe_test_replaced_construct = lightgbm.basic.Dataset.construct  # type: ignore[attr-defined]
    lightgbm.basic.Dataset.construct = _construct_or_skip


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    """Deselect fuzz/biz_transformer-marked items unless their opt-in flags are passed."""
    # Always: deselect ``fuzz``-marked items unless --run-fuzz is given. Applies in BOTH fast and full modes - fuzz combos run hundreds of train_mlframe_models_suite
    # iterations and should never be in the standard CI loop. Opt in explicitly.
    if not config.getoption("--run-fuzz"):
        skip_fuzz = pytest.mark.skip(reason="skipped by default; pass --run-fuzz to include long fuzz-combo tests")
        for item in items:
            if "fuzz" in item.keywords:
                item.add_marker(skip_fuzz)

    # Same opt-in pattern for the feature_engineering/transformer biz_val tests: real-dataset fits across multiple boostings, several minutes per test, not standard
    # CI loop material.
    if not config.getoption("--run-biz-transformer"):
        skip_bt = pytest.mark.skip(reason="skipped by default; pass --run-biz-transformer to include feature_engineering/transformer biz_val tests")
        for item in items:
            if "biz_transformer" in item.keywords:
                item.add_marker(skip_bt)

    # Same opt-in pattern for the AutoGluon/LAMA real-training tests: heavy optional deps, minutes per case. Previously a permanent, un-opt-in-able @pytest.mark.skip
    # (x_test_suite_architecture.md F8); now collected and explicitly deselected, so a maintainer can actually run them.
    if not config.getoption("--run-heavy-automl"):
        skip_automl = pytest.mark.skip(reason="skipped by default; pass --run-heavy-automl to include real AutoGluon/LAMA training tests")
        for item in items:
            if "heavy_automl" in item.keywords:
                item.add_marker(skip_automl)

    # Skip ``no_xdist``-marked items when xdist parallelism is active. Tests that touch shared FS state (numba cache wipe), do heavy in-process composite fits, or
    # rely on a stable cwd will native-crash under load even though they pass in isolation (observed 2026-05-20 on S: with
    # test_stacked_improves_holdout_mae_on_2level_synthetic and test_iter118_year100k_cb_r2_iter102). ``config.option.dist`` reads "no" on each xdist WORKER (only the
    # controller sees the -n value), so check the per-worker PYTEST_XDIST_WORKER env too -- otherwise no_xdist items silently run (and native-crash) on workers.
    _dist_opt = getattr(config.option, "dist", "no")
    _n_workers = getattr(config.option, "numprocesses", None)
    _controller_parallel = _dist_opt != "no" and _n_workers not in (None, 0, 1)
    if _controller_parallel or running_under_xdist():
        skip_xdist = pytest.mark.skip(reason="requires sequential execution; xdist parallelism active")
        for item in items:
            if "no_xdist" in item.keywords:
                item.add_marker(skip_xdist)

    # Pin every GPU test to the SAME xdist worker via xdist_group. Two workers each opening their own CUDA context against one physical device race for driver-level
    # resources (context creation, VRAM allocation) -- observed as flaky "CUDA not available on this host" / dispatch silently falling through to the CPU njit backend
    # even with a real, working GPU, reproducible only under -n>1 and NOT in a standalone or small-slice re-run (the failure needs cross-worker contention, which a
    # 1-2 test re-run can't recreate). Grouping serializes GPU work across workers without disabling xdist parallelism for the rest of the suite. MRMR / ShapProxiedFS
    # and the biz_val suites built on them pick the GPU backend by themselves on a host that has one, without carrying the ``gpu`` marker; a launch failure under
    # cross-worker contention then kills the worker. They join the group only when a GPU is present, so a CPU-only CI host keeps full parallelism.
    _implicit_gpu_dirs = (
        "feature_selection/mrmr/",
        "feature_selection/fe/",
        "feature_selection/biz_val/",
        "feature_selection/shap_proxied/",
        "feature_selection/filters/",
    )
    _gpu_host = shutil.which("nvidia-smi") is not None
    _gpu_group = pytest.mark.xdist_group(name="gpu")
    for item in items:
        _node = item.nodeid.partition("::")[0].replace("\\", "/")  # the file alone: a parameter that names a source path is no GPU test
        if "gpu" in item.keywords or "feature_selection/gpu/" in _node or (_gpu_host and any(d in _node for d in _implicit_gpu_dirs)):
            item.add_marker(_gpu_group)

    if not is_fast_mode():
        return
    skip_slow = pytest.mark.skip(reason="skipped in --fast mode")
    for item in items:
        if "slow_only" in item.keywords or "slow" in item.keywords:
            item.add_marker(skip_slow)


@pytest.fixture
def fast_mode() -> bool:
    """Session-scoped boolean exposing fast-mode state to tests."""
    return is_fast_mode()


# ===========================================================================
# thinc / pytest-randomly seed-overflow compat shim (2026-04-19)
# ===========================================================================
# Root cause: thinc (spacy/explosion.ai dep) ships a ``pytest_randomly.random_seeder`` entry point pointing at ``thinc.util.fix_random_seed``. That function calls
# ``numpy.random.seed(seed)`` WITHOUT the ``% 2**32`` clamp that pytest-randomly itself applies in its own ``_reseed``. pytest-randomly invokes every registered
# random_seeder entry point with ``seed = randomly_seed_option + crc32(nodeid_offset)`` — their sum easily exceeds 2**32. Result: random-order test runs cascade
# ``ValueError: Seed must be between 0 and 2**32 - 1`` from thinc, which fails the fixture setup and trips pytest's downstream ``previous item was not torn down
# properly`` assertion for every subsequent test in the session.
#
# Why module-level not session fixture (2026-04-19 round 11):
# pytest-randomly's ``pytest_runtest_setup`` hook fires BEFORE session-scope autouse fixtures activate on the first test of the session. By the time our fixture
# ran, thinc's bare seeder had already been invoked with the overflowing seed. Module-level patching in conftest.py runs at conftest import time — which is BEFORE
# any pytest hook fires — so by the time pytest-randomly resolves its entry points via ``e.load()``, ``thinc.util.fix_random_seed`` is already our wrapper.
#
# Upstream status (audit checkpoint 2026-05-26): no issue filed against thinc (explosion/thinc) for the missing ``% 2**32`` clamp in ``fix_random_seed``; this
# shim remains the in-repo workaround. Drop the shim once upstream's ``fix_random_seed`` accepts arbitrary 64-bit seeds without raising (verify by removing this
# block and running the suite with ``--randomly-seed=large`` values; if no ``ValueError: Seed must be between 0 and 2**32 - 1`` cascades, the upstream fix has
# landed).
try:
    if os.environ.get("MLFRAME_META_ONLY") == "1":
        raise ModuleNotFoundError("not needed: a run of the meta-tests has no registered seeder, and thinc imports torch and cupy")
    import thinc.util as _thinc_util

    _thinc_original_fix = _thinc_util.fix_random_seed

    def _thinc_clamped_fix_random_seed(seed: int = 0) -> None:
        """Clamp the seed into uint32 range and fall back to python+numpy seeding if cupy's seed call crashes."""
        try:
            return _thinc_original_fix(int(seed) % (2**32))
        except Exception as _seed_err:
            # thinc.util.fix_random_seed transitively calls cupy.random.seed, which crashes hard on boxes where cupy is installed but curand initialisation fails (e.g.
            # driver/runtime mismatch, GPU busy, or missing CUDA at runtime). Pre-fix this killed the entire pytest session before a single test ran. Now we seed Python's
            # random + numpy directly so determinism still holds and skip whatever thinc was trying to do with cupy.
            import random
            import numpy as np

            random.seed(int(seed) % (2**32))
            np.random.seed(int(seed) % (2**32))
            warnings.warn(
                f"thinc.util.fix_random_seed raised {_seed_err!r}; fell back to seeding python+numpy directly. cupy random state is unset for this session.",
                RuntimeWarning,
                stacklevel=2,
            )

    _thinc_util.fix_random_seed = _thinc_clamped_fix_random_seed

    # If pytest-randomly already populated its cache (e.g. another conftest loaded before us), swap in the wrapper.
    try:
        import pytest_randomly as _pr

        if getattr(_pr, "entrypoint_reseeds", None):
            _pr.entrypoint_reseeds = [_thinc_clamped_fix_random_seed if r is _thinc_original_fix else r for r in _pr.entrypoint_reseeds]
    except Exception:  # pragma: no cover  # nosec B110 -- best-effort cleanup/optional step; failure here never masks this test's own assertions
        pass
except ImportError:  # pragma: no cover
    # thinc is an optional dependency; its absence is the normal case here and warrants no warning.
    pass
except (OSError, RuntimeError) as exc:  # pragma: no cover
    # thinc is present but its import side-effects (cupy/CUDA init) failed: surface as a config notice, not a numeric RuntimeWarning.
    warnings.warn(
        f"Skipping optional thinc pytest-randomly seed shim because thinc import failed: {exc}",
        UserWarning,
        stacklevel=2,
    )


# pyutilz.system.tqdmu wraps tqdm.tqdm but does NOT honour any global "disable" env var, so MRMR's per-pair / "getting pairs MIs" / "Interactions order" bars spam
# the test log unconditionally regardless of any verbose flag we pass. Force disable=True by default in the test session; tests that explicitly want a visible bar
# still get one when they pass disable=False themselves.
#
# Same idempotency sentinel guards as the RFECV block above - see that comment for the rationale.
#
# KNOWN ENVIRONMENT BUG (2026-07-14): this import chain (pyutilz.system -> pyutilz.text.strings -> pandas.compat.pyarrow -> pyarrow) is the exact trigger for a
# reproducible Windows access violation (SIGSEGV) with pyarrow==24.0.0's cp314 wheel, but ONLY when the import runs through pytest's assertion-rewrite loader
# (_pytest.assertion.rewrite.exec_module) -- a plain `python -c "import pyarrow"` or `python -c "import pyutilz.system"` does NOT crash. Root-caused via an
# isolated venv A/B (pyarrow 24.0.0 crashed 3/3 runs; 25.0.0 was stable 3/3 runs) -- fixed by pinning pyarrow>=25.0.0 in pyproject.toml. If pytest ever segfaults
# again on this exact import chain with zero output (the crash preempts any test output, easy to mistake for a hang), suspect a pyarrow/cp3xx wheel regression
# first, not GPU/CUDA contention (an earlier hypothesis this session, ruled out: the crash reproduces at LOW machine load and is deterministic per pyarrow
# version, not load-dependent).
try:
    if os.environ.get("MLFRAME_META_ONLY") == "1":
        raise ImportError("not needed: the meta-tests draw no progress bars")
    import pyutilz.system as _pus

    # Inner module holds the LIVE definition; pyutilz.system re-exports via ``from .system import *`` so the two names are separate bindings to the same function
    # object until we rebind one of them.
    import pyutilz.system.system as _pus_inner

    if not getattr(_pus.tqdmu, "_mlframe_test_quieted", False):
        _orig_tqdmu = _pus.tqdmu

        def _quiet_tqdmu(*args, **kwargs):
            """Wrap tqdmu with progress bars disabled by default for quiet test output."""
            kwargs.setdefault("disable", True)
            return _orig_tqdmu(*args, **kwargs)

        _quiet_tqdmu._mlframe_test_quieted = True
        _pus.tqdmu = _quiet_tqdmu
        # Patch the INNER binding too. ``tqdmu_lazy_start`` (also in pyutilz.system.system) does ``bar = tqdmu(iter([]), **kwargs)`` -- the bare ``tqdmu`` name resolves
        # against the inner module's own globals, NOT against pyutilz.system. Without this rebind the ``pre_pipeline`` / ``mlframe model`` bars built via lazy_start keep
        # spamming the test log even after the outer rebind. Observed 2026-05-20 on S: in fuzz_3way output. Once the inner tqdmu is the quiet variant, lazy_start
        # automatically inherits the ``disable=True`` default - no separate wrapper needed.
        _pus_inner.tqdmu = _quiet_tqdmu
        # Re-export to any mlframe module that already imported the symbol at top level. Each refresh is idempotent (we just point at the already-patched _quiet_tqdmu).
        for _mod_path in (
            "mlframe.feature_selection.filters.mrmr",
            "mlframe.feature_selection.filters.feature_engineering",
            "mlframe.feature_selection.wrappers.rfecv",
            "mlframe.feature_selection.filters.screen",
            "mlframe.training.core._phase_train_one_target",
        ):
            # Only a module that is already imported can hold the old binding: one imported later reads the patched ``pyutilz.system.tqdmu``. Importing them here pulled
            # the whole feature-selection and training stack into every pytest process at conftest load.
            _mod = sys.modules.get(_mod_path)
            if _mod is not None and hasattr(_mod, "tqdmu"):
                _mod.tqdmu = _quiet_tqdmu
except (ImportError, OSError, RuntimeError):  # pragma: no cover
    pass


def _pytest_randomly_active() -> bool:
    """True iff pytest-randomly is loaded AND not disabled via ``-p no:randomly``.

    pytest-randomly seeds python/numpy/torch RNGs in its own ``pytest_runtest_setup`` hook BEFORE autouse fixtures run; our reset would then trample that seed and
    collapse cross-test entropy to a single fixed value (defeating the whole point of randomly shuffling test ordering). When randomly is active, defer to it.
    """
    try:
        import pytest_randomly
    except ImportError:
        return False
    # ``-p no:randomly`` makes the plugin importable but not loaded into the session; pytest_randomly sets ``random_seeder`` entry points only when actively loaded.
    # ``sys.modules`` import is not proof; check the pytest plugin manager via the conftest pytestmark route is the strict signal, but cheap heuristic: presence of
    # the env var pytest-randomly sets when it claims a session.
    import os

    return os.environ.get("PYTEST_RANDOMLY_SEED") is not None


@pytest.fixture(autouse=True)
def _reset_global_rng_state(request):
    """Reset python/numpy/torch global RNGs to seed=0 before each test for legacy tests that rely on the global RNG state being deterministic.

    Defers to pytest-randomly when active so the random-ordering plugin's per-test seeds aren't trampled (autouse fixtures fire AFTER pytest-randomly's setup hook).
    A test that truly needs the deterministic seed=0 reset under random-ordering should request the fixture explicitly or seed locally.
    """
    if _pytest_randomly_active():
        yield
        return
    import random as _random

    _random.seed(0)
    if _not_loaded_in_a_meta_run("numpy"):
        yield
        return
    import numpy as _np

    _np.random.seed(0)
    if _not_loaded_in_a_meta_run("torch"):
        yield
        return
    try:
        import torch as _torch

        # ``torch.manual_seed`` calls ``torch.cuda.manual_seed_all`` internally when CUDA is built-in. A prior test that exhausted GPU memory or crashed mid-kernel can
        # leave the CUDA context corrupted -- the next autouse-fixture reseed then raises ``CUDA error: an illegal memory access was encountered`` and POISONS every
        # downstream test's setup phase. The fixture's job is deterministic CPU-side reseed; broaden the catch so a corrupted CUDA context doesn't cascade into ERROR for
        # unrelated tests. The CPU seed (``_random.seed`` + ``_np.random.seed`` above) already fired.
        _torch.manual_seed(0)
    except (ImportError, RuntimeError) as _torch_seed_err:
        # ImportError: torch not installed (CI shards without neural extras).
        # RuntimeError: CUDA context corrupted by a prior test -- the CPU seed branch already ran above; downstream CPU-only tests proceed.
        pass
    yield


def pytest_collection_finish(session):
    """Move everything imports and collection created into the permanent GC generation, once.

    ``cleanup_memory`` runs a full ``gc.collect()`` after every test, and a full pass walks every live object: ~460k after mlframe's imports (0.14 s a pass),
    millions once a module's fixtures load, so the suite's 28k tests spent over an hour walking objects that were never garbage. Frozen objects are skipped by every
    later pass; a test's own garbage, including a cycle holding a large array, is still collected, so the OOM protection is unchanged.
    """
    _restore_gpu_visibility_env()
    gc.collect()
    gc.freeze()


@pytest.fixture(autouse=True)
def cleanup_memory(request):
    """Clean up memory after each test to prevent OOM issues.

    Fast path: when the test does NOT carry ``uses_matplotlib`` / ``uses_torch`` markers, skip psutil sampling + pyarrow/matplotlib/torch cleanup and just
    gc.collect() once. The heavy cleanup paths only matter for tests that exercise those libraries; running them after every micro-test was costly.
    """
    import os

    has_heavy_marker = request.node.get_closest_marker("uses_matplotlib") is not None or request.node.get_closest_marker("uses_torch") is not None
    if not has_heavy_marker:
        yield
        gc.collect()
        return

    is_main_process = os.environ.get("PYTEST_CURRENT_TEST") is not None
    # [MEM] print is opt-in via MLFRAME_TEST_MEM_LOG=1; default off so CI scrollback isn't filled with one line per heavy-marker test.
    _mem_log_enabled = os.environ.get("MLFRAME_TEST_MEM_LOG", "").lower() in ("1", "true", "yes")

    if psutil is not None:
        process = psutil.Process()
        mem_before = process.memory_info().rss / 1024 / 1024  # MB
        if is_main_process and _mem_log_enabled:
            print(f"\n[MEM] Before: {mem_before:.0f} MB")
    else:
        process = None
        mem_before = 0.0

    yield

    # pl.disable_string_cache() removed: per polars 1.x semantics it is a no-op (the global cat StringCache is reset implicitly when no StringCache context is
    # active). Use pl.Enum built from train+val union for deterministic category mapping across fixtures; see memory reference_polars_global_string_cache.

    # PyArrow memory pool: polars to pandas conversions allocate Categorical arrays into pyarrow's default memory pool, which keeps used pages cached across calls.
    # Across fuzz combos with different cat-pool values (e.g. seed=2024 c0009 unicode → c0060 empty), released arrays' bytes can be re-served to a later combo's
    # cat-dictionary allocation, producing pd.Categorical whose ``categories`` array silently contains leaked strings from the previous combo. Force pyarrow to
    # release pool pages so no allocation re-uses bytes from a stale Categorical (seed=2024 c0060 flake).
    try:
        import pyarrow as _pa_cleanup

        try:
            _pa_cleanup.default_memory_pool().release_unused()
        except Exception:  # nosec B110 -- best-effort cleanup/optional step; failure here never masks this test's own assertions
            pass
    except ImportError:
        pass

    # 2026-04-29: matplotlib figure cleanup. Plots accumulate across the fuzz suite (each report_model_perf builds 5+ figures), and the Agg backend's allocator
    # eventually trips ``MemoryError: bad allocation`` deep in C++. ``plt.close('all')`` releases the backend buffers so subsequent combos start clean. Surfaced 3-way
    # fuzz c0024 (29 mins into a 60-combo sweep).
    try:
        import matplotlib.pyplot as _plt

        _plt.close("all")
    except Exception:  # nosec B110 -- best-effort cleanup/optional step; failure here never masks this test's own assertions
        pass

    gc.collect()

    # Clear GPU memory. Distributed process-group teardown is the responsibility of the multigpu tests themselves — tearing it down per test here would race with
    # tests that legitimately share a process group across fixtures.
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except ImportError:
        pass
    except Exception:  # nosec B110 -- best-effort cleanup/optional step; failure here never masks this test's own assertions
        pass

    if psutil is not None and process is not None:
        mem_after = process.memory_info().rss / 1024 / 1024
        if is_main_process and _mem_log_enabled:
            print(f"[MEM] After: {mem_after:.0f} MB (delta: {mem_after - mem_before:+.0f} MB)")


def _neutralize_colorama_init() -> None:
    """Make ``colorama.init()`` a no-op for the whole test session.

    numba builds every ``NumbaWarning`` through ``colorama.init()``, whose first call wraps ``sys.stdout``/``sys.stderr`` for good. In a test process
    that lands inside whichever test compiles first, which is then reported as leaking a stream; which test that is depends on execution order
    (a cacheability check and a screening test both errored at teardown this way). Coloured warning text has no value under pytest, so the call
    is dropped at both names numba and colorama bind it to.
    """
    try:
        import colorama
        import colorama.initialise as _initialise
    except ImportError:
        return

    def _no_init(*args, **kwargs) -> None:
        """Replace ``colorama.init``; leaves the standard streams alone."""

    colorama.init = _initialise.init = _no_init
    if _not_loaded_in_a_meta_run("numba"):
        return
    try:
        import numba.core.errors as _numba_errors
    except ImportError:
        return
    # ``ColorShell.__exit__`` calls ``deinit()``, which sets ``sys.stdout = colorama.initialise.orig_stdout`` whenever ANY earlier
    # ``colorama.init()`` (another library, before this ran) recorded one: the real stream. A NumbaWarning formatted while doctest
    # has swapped in its capture then sends every later example's output to the console ("Expected: True / Got nothing"), in
    # whichever module first compiles a warning-raising kernel, so it depended on test order. ``reinit`` is the matching re-wrap.
    for _name in ("init", "reinit", "deinit"):
        if hasattr(_numba_errors, _name):
            setattr(_numba_errors, _name, _no_init)


_neutralize_colorama_init()


_PREVIOUS_TEST: list = [None]


@pytest.fixture(autouse=True)
def _restore_closed_standard_streams(request):
    """Start every test with usable ``sys.stdout``/``sys.stderr``, and name the test that left one closed.

    A library helper that swaps a standard stream for a devnull or capture object and restores it later can put back an object that is closed by then, typically a
    ``capsys`` CaptureIO from an earlier test on the same xdist worker. After that, every print to the stream raises "I/O operation on closed file"; the hang
    watchdog prints at setup, so every later test on the worker errored before running (13 of 23 in one rerun). The stream is reset to the real one and the test
    that ran before is named, so the leak is visible instead of silently cascading.
    """
    import sys
    import warnings as _warnings

    for _name, _real in (("stdout", sys.__stdout__), ("stderr", sys.__stderr__)):
        _stream = getattr(sys, _name)
        if getattr(_stream, "closed", False) and _real is not None:
            setattr(sys, _name, _real)
            _warnings.warn(f"sys.{_name} was left closed (a {type(_stream).__name__}) after {_PREVIOUS_TEST[0]}; reset to the real stream", stacklevel=1)
    _PREVIOUS_TEST[0] = request.node.nodeid
    from py_ci_shared.resource_leak_checks import restore_state, state_leaks, take_state

    _before = take_state(("streams",))
    yield
    # Set up before any capsys/capfd the test requests, so torn down after they restore the streams: a stream that differs here was left by the test.
    _leaks = state_leaks(_before)
    if _leaks:
        restore_state(_before)
        pytest.fail("test left the standard streams replaced; a helper restored a stale stream or never restored it: " + "; ".join(_leaks), pytrace=False)


@pytest.fixture(autouse=True)
def _hang_watchdog(request, _restore_closed_standard_streams):
    """Arm a stack-dump timer for the duration of each test; see ``tests/_hang_watchdog.py``."""
    from tests import _hang_watchdog

    _hang_watchdog.arm(request.node.nodeid)
    try:
        yield
    finally:
        _hang_watchdog.disarm()


@pytest.fixture(autouse=True)
def suppress_convergence_warnings(request):
    """Ignore sklearn ConvergenceWarning + the lbfgs / "Objective did not converge" pair, only for tests marked ``tolerates_convergence_warning``.

    Unmarked tests leave the warnings visible in the pytest warnings summary, so a model that stops converging shows up instead of being filtered away.
    """
    if _not_loaded_in_a_meta_run("sklearn"):
        yield
        return
    from sklearn.exceptions import ConvergenceWarning

    if request.node.get_closest_marker("tolerates_convergence_warning") is None:
        yield
        return
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        warnings.filterwarnings("ignore", message=".*ConvergenceWarning.*")
        warnings.filterwarnings("ignore", message=".*lbfgs failed to converge.*")
        warnings.filterwarnings("ignore", message=".*Objective did not converge.*")
        yield


@pytest.fixture(scope="session", autouse=True)
def _purge_stale_test_caches():
    """Wipe stale pytest / numba on-disk caches older than 7 days so they don't bleed across sessions.

    Empirically observed: stale ``.pytest_cache/v/cache/nodeids`` from a different pytest binary version makes the next session crash at collection ("KeyError:
    'lastfailed'") or silently lose stepwise / lf state; stale ``.nbc/`` numba dirs from a pre-fastmath kernel rebuild make the next session run the wrong cached
    AOT module until manually wiped. Auto-purge anything older than 7 days at session start so the typical week-old artefact doesn't trip the next dev / CI session.
    Recent caches (under 7 days) stay - that's the active working set.

    Honour ``MLFRAME_KEEP_TEST_CACHES=1`` for the rare debug scenario where the user wants to keep stale caches in place (e.g. bisecting a cache-invalidation bug).
    Failures during purge are non-fatal: a missing dir / a permission-denied on a single file should not block the session."""
    if os.environ.get("MLFRAME_KEEP_TEST_CACHES", "").strip() in ("1", "true", "True"):
        yield
        return
    from pathlib import Path

    cutoff = time.time() - 7 * 24 * 3600
    repo_root = Path(__file__).resolve().parent.parent
    cache_dirs = (
        repo_root / ".pytest_cache",
        repo_root / ".nbc",
        repo_root / ".numba_cache",
        repo_root / "__pycache__" / "test_stragglers",
    )
    for cache_dir in cache_dirs:
        if not cache_dir.exists():
            continue
        try:
            mtime = cache_dir.stat().st_mtime
        except OSError:
            continue
        if mtime >= cutoff:
            continue
        try:
            import shutil

            shutil.rmtree(cache_dir, ignore_errors=True)
        except Exception:  # nosec B110 -- best-effort cleanup/optional step; failure here never masks this test's own assertions
            pass
    yield


@pytest.fixture(autouse=True)
def _restore_reloaded_mlframe_modules():
    """Put the original bindings of any mlframe module a test reloaded back at teardown (see ``tests/_reload_guard.py``)."""
    from tests._reload_guard import reload_guard

    with reload_guard():
        yield


@pytest.fixture(scope="session", autouse=True)
def _clear_stale_numba_caches():
    """Clear the numba disk caches of the FE filters whose callee in another file changed since the last session (numba only tracks a function's own file)."""
    if _not_loaded_in_a_meta_run("numba"):
        yield
        return
    from pathlib import Path

    import mlframe
    from mlframe.utils.numba_cache_guard import invalidate_stale_numba_caches

    import contextlib

    with contextlib.suppress(OSError):  # a read-only checkout or a parallel worker holding the file: the guard is a convenience, never a test failure
        invalidate_stale_numba_caches(Path(mlframe.__file__).parent / "feature_selection" / "filters")
    yield
