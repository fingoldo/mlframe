"""Auxiliary helpers not worth their own modules."""

from __future__ import annotations


import logging
import os
import random
import numpy as np
from pyutilz.numbalib import set_numba_random_seed

from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

logger = logging.getLogger(__name__)


def seed_numba_worker_threads(seed: int = 42, n_threads: "int | None" = None) -> int:
    """Seed numba's thread-local RNG on its own worker threads; returns how many threads were seeded.

    ``numba.np.random`` keeps one state per thread, entropy-seeded on first use, so seeding on the calling thread leaves every njit kernel that draws inside a
    prange worker unseeded. This runs a trivial parallel loop with one iteration per numba thread, each seeding its own state from ``seed + i``.

    Each thread seeds from ``seed + numba.get_thread_id()``, not from the loop index: numba does not contract which thread runs which iteration, and keying on the
    index gave a different stream per run. The loop runs several iterations per thread so every thread is reached; a thread seeding twice writes the same value.

    Without this a permutation test's p-values move from run to run with nothing reporting it.
    """
    try:
        import numba
        from numba import get_thread_id, njit, prange
    except ImportError as e:
        logger.debug("numba unavailable, worker-thread RNG left unseeded: %s", e)
        return 0

    n = int(n_threads if n_threads is not None else numba.get_num_threads())
    if n <= 0:
        return 0

    @njit(parallel=True, cache=True)
    def _seed_each_thread(base: np.int64, count: np.int64) -> None:  # pragma: no cover - trivial kernel body
        """Seed every worker thread's own state, keyed on the thread's id rather than on the iteration index."""
        for _i in prange(count):
            np.random.seed(base + get_thread_id())

    _seed_each_thread(np.int64(seed), np.int64(n * 8))
    return n


def seed_numba_in_this_thread(seed: int = 42) -> None:
    """Seed numba's RNG for the CURRENT thread, for use as a joblib ``backend="threading"`` worker's first call.

    A threading worker is an ordinary Python thread with its own numba RNG state, which nothing else seeds.
    """
    try:
        from numba import njit
    except ImportError as e:
        logger.debug("numba unavailable, thread RNG left unseeded: %s", e)
        return

    @njit(cache=True)
    def _seed(s: np.int64) -> None:  # pragma: no cover - trivial kernel body  # audit-exempt: duplicate_function_body -- per-module hook of the twin and tuning-cache pattern over that module's own source, function and cache; the shared work lives in the helper it calls
        """Seed this thread's numba RNG."""
        np.random.seed(s)

    _seed(np.int64(seed))


def set_random_seed(seed: int = 42, set_hash_seed: bool = False, set_torch_seed: bool = False) -> None:
    """Seed everything ml-related.

    This function INTENTIONALLY mutates the process-global RNG state across random / numpy / cupy / numba / torch. It is ONLY for use at top-of-script / notebook
    setup. NEVER call this from inside fit(), predict(), or any library code path -- it will break determinism for sibling code in the same process that already
    seeded its own local Generator.

    For library use, prefer ``np.random.default_rng(seed)`` / ``random.Random(seed)`` / ``torch.Generator().manual_seed(seed)`` to keep RNG state local.
    """
    random.seed(seed)

    try:
        # Legacy numpy seeding needs 0 <= seed < 2**32; fold larger / negative seeds instead of leaving the global RNG unseeded (53-F10).
        np.random.seed(int(seed) & 0xFFFFFFFF)
    except (TypeError, ValueError) as e:
        logger.warning("set_random_seed: np.random.seed(%r) failed (%s: %s); the numpy global RNG is UNSEEDED.", seed, type(e).__name__, e)
    try:
        import cupy as cp

        cp.random.seed(seed)
    except (ImportError, ModuleNotFoundError):
        pass
    except Exception as e:  # nosec B110 - non-trivial body; best-effort/optional path, no module logger
        # cupy installed but CUDA backend unusable on this host -- e.g. ``CURAND_STATUS_INITIALIZATION_FAILED`` when libcurand can't be opened (missing CUDA libs, GPU
        # contention, container without ``/dev/nvidia*``), or ``CUDARuntimeError`` on driver mismatch. The CPU half of the seed pair (random / numpy / numba above) is
        # already set; silently degrade rather than poison every downstream estimator that just wants reproducible CPU paths. WARNING, not debug. `ImportError` is already
        # split out above, so reaching here means cupy IS installed and its RNG backend is unusable -- and this function's entire purpose is determinism. A caller who
        # invoked `set_random_seed(...)` and saw nothing reasonably believes the run is reproducible; every cupy-backed stochastic path in the process is not.
        logger.warning(
            "set_random_seed: cupy.random.seed() failed (%s: %s). The CUDA RNG is UNSEEDED, so any cupy-backed "
            "stochastic path in this process is NOT reproducible; the CPU seeds (random / numpy / numba) are set.",
            type(e).__name__,
            e,
        )
    try:
        set_numba_random_seed(seed)
        seed_numba_in_this_thread(seed)  # the calling thread, through the same kernel the worker threads use
        # numba's RNG state is THREAD-LOCAL and entropy-seeded per thread, so the call above seeds only the calling thread: an njit kernel drawing from it inside a numba
        # prange worker, or inside a joblib backend="threading" worker, produced a different stream on every run while the main thread's draws were byte-identical.
        seed_numba_worker_threads(seed)
    except (TypeError, ValueError, RuntimeError) as e:
        logger.warning("set_random_seed: numba RNG seeding failed (%s: %s); numba kernels may be UNSEEDED.", type(e).__name__, e)

    if set_hash_seed:
        # PYTHONHASHSEED is read once, when the interpreter starts: setting it here does not change string hashing in THIS process. It
        # reaches child processes started afterwards, and that is all it can do (audit 29-F9).
        os.environ["PYTHONHASHSEED"] = str(seed)
        logger.warning("set_random_seed: PYTHONHASHSEED=%s only affects child processes started from now on; set/dict order of strings in this process is unchanged.", seed)

    if set_torch_seed:

        try:
            import torch  # pylint: disable=import-outside-toplevel

            torch.manual_seed(seed)
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
        except (ImportError, ModuleNotFoundError, RuntimeError):
            pass


import contextlib
import functools


def rng_hygienic_fit(fit_method: Callable) -> Callable:
    """Decorator wrapping a selector ``fit`` so it does not leave the caller's process-global ``numpy`` / ``random`` RNG mutated. Within-fit determinism is
    bit-identical (any internal seeding still runs); the global stream is restored on return. Apply to selectors whose fit internally seeds or draws from the global
    RNG (the FS global-``np.random`` bug class)."""
    @functools.wraps(fit_method)
    def _wrapped(self, *args, **kwargs):
        """Run the wrapped ``fit`` inside ``preserve_global_rng`` so any global RNG mutation it performs is invisible to the caller."""
        with preserve_global_rng():
            return fit_method(self, *args, **kwargs)
    return _wrapped


def _restore_caller_frame_columns(X, original_cols):
    """Drop any columns a fit added to the caller's pandas DataFrame in place.

    Mutate-and-restore (CLAUDE.md RAM rule): a fit that temporarily materialises engineered columns (hinge legs, cat crosses, target-prefix probes) into the working
    frame must NOT leave them in the caller's reference -- on a 100 GB frame the leaked columns are both a memory leak and a silent schema corruption that breaks
    every downstream consumer iterating ``X.columns``. We restore by NAME-SET so a fit that legitimately reorders is untouched; only ADDED columns are dropped. No
    ``X.copy()`` -- we mutate the same reference back to its entry schema.
    """
    if original_cols is None:
        return
    try:
        try:
            _known = set(original_cols)  # a list made the diff quadratic: 10^8 comparisons, about 1 s, for a 10000-column frame
        except TypeError:  # an unhashable name: the list test still answers
            _known = original_cols
        added = [c for c in X.columns if c not in _known]
    except Exception as exc:
        logger.warning("_restore_caller_frame_columns: column diff failed, leaving frame untouched: %s", exc)
        return
    if not added:
        return
    try:
        X.drop(columns=added, inplace=True)
    except TypeError:
        # polars DataFrame: `.drop()` has no inplace= kwarg (always returns a NEW frame). Pre-fix, `_restore_caller_frame_columns` was only ever CALLED for a pandas
        # DataFrame (the isinstance guard at its call site), so a bare polars DataFrame -- reachable when a caller invokes a hygienic_fit-decorated selector directly on
        # polars data, bypassing MRMR's internal Arrow-backed pandas bridge -- never even reached this far. A wrapped fit CAN genuinely mutate a polars frame in place via
        # `DataFrame.hstack(..., in_place=True)` (confirmed: polars has no public in-place drop, so swapping the internal `_df` handle -- the same object every alias of X
        # shares -- is the only way to remove columns with the SAME "caller's reference now reflects the restored schema" semantics pandas' inplace=True gives).
        try:
            X._df = X.drop(added)._df
        except Exception as e:  # nosec B110 - best-effort path; a future polars version could drop the private _df handle
            logger.debug("X._df private-handle drop failed: %s", e)
    except Exception as e:  # nosec B110 - best-effort path
        logger.debug("in-place column drop via ._df failed: %s", e)


def hygienic_fit(fit_method: Callable[..., Any]) -> Callable[..., Any]:
    """Decorator wrapping a selector ``fit`` so it leaves the caller's environment
    untouched: (1) global numpy/random RNG restored (see :func:`rng_hygienic_fit`),
    (2) the caller's input pandas DataFrame restored to its entry column schema
    (any columns the fit materialised in place are dropped on return), and (3) no silent background kernel-tuning sweep competes with the fit (see
    ``mlframe.system.kernel_tuning_cache.kernel_tuning_fit_policy``). Apply to selectors whose fit engineers columns into the working frame (MRMR's hinge /
    cat-cross / target-prefix FE), so ``X`` in == ``X`` out."""
    @functools.wraps(fit_method)
    def _wrapped(self, X, *args, **kwargs):
        """Run the wrapped ``fit`` with global-RNG isolation, then drop any columns it materialised into ``X`` in place, regardless of success or exception."""
        original_cols = None
        try:
            import pandas as _pd
            if isinstance(X, _pd.DataFrame):
                original_cols = list(X.columns)
            else:
                # A bare polars DataFrame passed directly (bypassing MRMR's internal pandas bridge).
                import polars as _pl
                if isinstance(X, _pl.DataFrame):
                    original_cols = list(X.columns)
        except Exception as e:
            logger.warning("capturing original polars column order failed: %s", e)
            original_cols = None
        from mlframe.system.kernel_tuning_cache import kernel_tuning_fit_policy

        with preserve_global_rng(), kernel_tuning_fit_policy():
            try:
                return fit_method(self, X, *args, **kwargs)
            finally:
                _restore_caller_frame_columns(X, original_cols)
    return _wrapped


@contextlib.contextmanager
def preserve_global_rng() -> Iterator[None]:
    """Snapshot the process-global ``numpy`` + ``random`` RNG state on entry and restore it on exit (success OR exception).

    Library fit paths that internally call :func:`set_random_seed` (to make any sub-estimator with ``random_state=None`` reproducible WITHIN the fit) must not leave
    the caller's global RNG clobbered afterwards -- that is the exact hygiene violation ``set_random_seed``'s own docstring warns against. Wrap the fit body in this
    context manager: the internal seeding still runs (so the selection output is bit-identical), but the caller's ``np.random`` / ``random`` stream resumes
    untouched. numpy + random cover essentially all sibling-code RNG sharing; cupy/numba/torch global state is not restored here (rarely shared cross-library, and
    snapshotting it is disproportionately costly).
    """
    np_state = np.random.get_state()
    py_state = random.getstate()
    try:
        yield
    finally:
        np.random.set_state(np_state)
        random.setstate(py_state)


def get_pipeline_last_element(clf: Any) -> object:
    """Return the last step's estimator from a fitted sklearn ``Pipeline``."""
    steps = list(clf.named_steps.values())
    if not steps:
        # An empty Pipeline (a caller building one with a variable step list that ends up empty after
        # filtering) previously left `elem` unbound, raising an opaque UnboundLocalError/NameError.
        raise ValueError("get_pipeline_last_element: clf.named_steps is empty.")
    return steps[-1]


def get_full_classifier_name(clf: Any) -> str:
    """Build a human-readable name for ``clf``, unwrapping ``TransformedTargetRegressor``/``Pipeline``/``MultiOutputRegressor``/``Dummy*`` wrappers to include their inner estimator."""
    clf_name = type(clf).__name__
    if clf_name == "TransformedTargetRegressor":
        regressor_name = get_full_classifier_name(clf.regressor)
        if clf.transformer:
            transformer_name = type(clf.transformer).__name__
            try:
                transformer_name += " " + clf.transformer.method
            except AttributeError:
                pass
            try:
                transformer_name += " " + clf.transformer.output_distribution  # QuantileTransformer
            except AttributeError:
                pass
        else:
            try:
                transformer_name = clf.func.__name__
            except AttributeError:
                transformer_name = "func"

        full_clf_name = " -> ".join([regressor_name, transformer_name])
    elif clf_name == "Pipeline":
        elem = get_pipeline_last_element(clf)
        return f"pipe[{get_full_classifier_name(elem)}]"
    elif clf_name == "MultiOutputRegressor":
        return f"MultiOutputRegressor[{get_full_classifier_name(clf.estimator)}]"

    else:
        if "Dummy" in clf_name:
            full_clf_name = clf_name + "[" + clf.strategy + "]"
        else:
            full_clf_name = clf_name

    return full_clf_name


def is_cuda_available() -> bool:
    """Whether numba can see a usable CUDA device."""
    from numba import cuda

    return bool(cuda.is_available())


def check_cpu_flag(flag: str = "avx2") -> bool:
    """Whether the host CPU reports ``flag`` (e.g. ``"avx2"``) in its feature set."""
    import cpuinfo

    info = cpuinfo.get_cpu_info()
    # macOS / ARM builds of py-cpuinfo can omit the "flags" key entirely (x86 feature flags are not the right abstraction on Apple Silicon or macOS hosts where
    # cpuinfo cannot read /proc/cpuinfo). Treat a missing flag list as "feature not present" rather than raising KeyError.
    return flag in info.get("flags", [])
