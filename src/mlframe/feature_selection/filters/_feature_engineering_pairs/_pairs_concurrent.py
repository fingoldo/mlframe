"""Concurrent scoring of the prospective pairs of one ``check_prospective_fe_pairs`` call, with results identical to the serial loop.

``MLFRAME_FE_PAIR_WORKERS`` (default 1 = the serial loop) sets how many threads score pairs at once. What the serial loop shares across pairs is made
order-independent here:

* the external-validation RNG is drawn in pair order: a pair draws only after every earlier pair has drawn or finished without drawing (:class:`PairDrawTicket`);
* each worker scores into its own copy of the per-pair candidate buffer (``final_transformed_vals_shared``);
* a chunk of the cross-pair batch is loaded by the main thread, and all of its pairs finish before the next chunk is loaded (its buffer slot is then reused by
  the prefetch of the chunk after), so the double-buffer pipeline keeps its depth-1 invariant;
* the rejection records of each pair go to private lists, merged into the shared ledgers in pair order, and the result dict is filled by the same
  ``part9`` call, in pair order, on the main thread;
* workers run inside the caller's fit context, FE deadline and CUDA device scope, and use the serial ``nogil`` kernels (``serial_main_thread=False``);
* the operand marginal MI is computed for every operand on the main thread before the fan-out, so its fail-closed ``+inf`` cache cannot depend on timing.
"""

from __future__ import annotations

import logging
import os
import queue
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np

logger = logging.getLogger(__name__)

PAIR_WORKERS_ENV = "MLFRAME_FE_PAIR_WORKERS"
_MAX_PAIR_WORKERS = 8


#: Pair-scoring threads used without ``MLFRAME_FE_PAIR_WORKERS`` on a frame of at most ``_AUTO_MAX_CELLS`` cells (rows x columns), when the host has ``_AUTO_MIN_CORES`` cores. OFF by default (1): three workers took
#: 100000 x 100 from 43.2 s to 39.7 s (mean of five runs each), but on a 112000-row frame in the unary-credit tests the three workers stopped in ``cp.asnumpy`` of the family gate for ten minutes (a hang on the
#: shared card), and at 500000 x 1000 they exhausted the pool limit and slowed the stage 87 -> 103 s. The setting stays available through the environment variable; a default needs the GPU copies of the
#: workers serialised first.
_AUTO_WORKERS = 1
_AUTO_MAX_CELLS = 30_000_000
_AUTO_MIN_CORES = 6


def requested_pair_workers(n_rows: "int | None" = None, n_cols: "int | None" = None) -> int:
    """Pair-scoring threads: ``MLFRAME_FE_PAIR_WORKERS`` when set (1 when unparsable), else ``_AUTO_WORKERS`` for a frame of known size up to ``_AUTO_MAX_CELLS`` cells on a host of at least ``_AUTO_MIN_CORES`` cores, else 1."""
    raw = os.environ.get(PAIR_WORKERS_ENV, "").strip()
    if not raw:
        if n_rows is None or n_cols is None or int(n_rows) * int(n_cols) > _AUTO_MAX_CELLS or (os.cpu_count() or 1) < _AUTO_MIN_CORES:
            return 1
        return _AUTO_WORKERS
    try:
        return max(1, min(_MAX_PAIR_WORKERS, int(raw)))
    except ValueError:
        logger.warning("%s=%r is not an integer; scoring pairs serially", PAIR_WORKERS_ENV, raw)
        return 1


class PairDrawTicket:
    """Admits the external-validation RNG draws of concurrently scored pairs in pair order.

    Pair ``k`` may draw once every pair ``< k`` has either drawn or finished without drawing. Pairs start in submission (pair) order, so the smallest
    unresolved pair is always running and never waits: no deadlock. :meth:`abort` releases every waiter (used when the sweep fails, so no worker hangs).
    """

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._next = 0
        self._resolved: set[int] = set()
        self._aborted = False

    def __getstate__(self) -> "dict[str, Any]":
        """Everything but the condition (a live resource that cannot be pickled)."""
        return {k: v for k, v in self.__dict__.items() if k != "_cond"}

    def __setstate__(self, state: "dict[str, Any]") -> None:
        """Restore the saved fields with a fresh condition."""
        self.__dict__.update(state)
        self._cond = threading.Condition()

    def wait_turn(self, k: int) -> None:
        """Block until pair ``k`` is the smallest unresolved pair (or the ticket was aborted)."""
        with self._cond:
            while self._next != k and not self._aborted:
                self._cond.wait()

    def resolve(self, k: int) -> None:
        """Mark pair ``k`` as done with the RNG (drew, or finished without drawing); idempotent."""
        with self._cond:
            if k < self._next or k in self._resolved:
                return
            self._resolved.add(k)
            while self._next in self._resolved:
                self._resolved.discard(self._next)
                self._next += 1
            self._cond.notify_all()

    def abort(self) -> None:
        """Release every waiter: the sweep failed and its results are discarded."""
        with self._cond:
            self._aborted = True
            self._cond.notify_all()


class OrderedRng:
    """The ``_rng_extval`` seen by pair ``k``: its draw waits for its turn on the ticket, then resolves the pair.

    The emit step draws at most once per pair (one validation-factor subset per pair); a second draw would no longer be ordered, so it raises.
    """

    def __init__(self, rng: np.random.Generator, ticket: PairDrawTicket, k: int) -> None:
        self._rng = rng
        self._ticket = ticket
        self._k = k
        self._drawn = False

    def choice(self, *args: Any, **kwargs: Any) -> Any:
        """``Generator.choice`` drawn in pair order."""
        if self._drawn:
            raise RuntimeError("concurrent FE pair scoring: a pair drew the external-validation RNG twice; the draw order is only defined for one draw per pair")
        self._ticket.wait_turn(self._k)
        try:
            return self._rng.choice(*args, **kwargs)
        finally:
            self._drawn = True
            self._ticket.resolve(self._k)


def plan_worker_buffers(requested: int, shared: "np.ndarray | None", n_workers: int, can_hoist: Callable[..., Any]) -> "tuple[int, list]":
    """Workers to use and one candidate buffer per worker. The extra copies of ``shared`` must fit the same RAM budget the first one passed
    (``can_hoist`` with the caller's ``n_workers``); the worker count shrinks until they do, down to 1 (the serial loop)."""
    workers = max(1, int(requested))
    if shared is None:
        return workers, [None] * workers
    while workers > 1:
        try:
            ok = bool(can_hoist(int(shared.nbytes) * (workers - 1), n_workers=n_workers)[0])
        except Exception as e:
            logger.warning("concurrent FE pair scoring: buffer budget check failed (%s); scoring serially", e)
            return 1, [shared]
        if ok:
            try:
                return workers, [shared] + [np.empty_like(shared) for _ in range(workers - 1)]
            except MemoryError:
                pass
        workers -= 1
    return 1, [shared]


def _preload_chunk(pair: Any, common: dict, serial_main_thread: bool) -> None:
    """Load the chunk of ``pair`` on the calling (main) thread exactly as the serial loop's first pair of that chunk does, then build the chunk's lazy
    device caches (operand table, index arrays) so the workers only read them."""
    from ._pairs_score_steps import _score_one_pair_step1_reads_buffer_have

    c = common
    chunk_state = c["chunk_state"]
    _score_one_pair_step1_reads_buffer_have(
        c["_chunk_global_batch"], c["_chunk_buffer"], c["_pair_to_chunk"], pair, chunk_state, c["_fe_chunks"], c["_pair_valid_combs"],
        c["vars_transformations"], c["transformed_vars"], c["binary_transformations"], c["quantization_nbins"], c["quantization_dtype"], c["classes_y"],
        c["classes_y_safe"], c["freqs_y"], c["fe_npermutations"], c["fe_min_nonzero_confidence"], c["batch_mi_with_noise_gate"], c["use_su_normalization"],
        c["_PREWARP_UNARY"], c["discretize_2d_quantile_batch"], serial_main_thread, c["_fe_defer_float"], c["_op_code_arr_all"], c["_gpu_mat_on"],
        c["_fe_env_gate"], SimpleNamespace(_chunk_entry=None),
    )
    if chunk_state.get("float_deferred") and chunk_state.get("defer_meta") is not None:
        try:
            import cupy as cp
            from mlframe.feature_selection.filters._gpu_resident_fe import _resident_operand_table

            if chunk_state["tv_gpu"] is None:
                chunk_state["tv_gpu"] = _resident_operand_table(cp, c["transformed_vars"])
            meta = chunk_state["defer_meta"]
            if chunk_state.get("defer_meta_dev_src") is not meta:
                chunk_state["defer_meta_dev"] = (cp.asarray(meta[0]), cp.asarray(meta[1]), cp.asarray(meta[2]))
                chunk_state["defer_meta_dev_src"] = meta
        except Exception as e:  # the workers then build them on first use, as the serial loop does
            logger.debug("concurrent FE pair scoring: chunk device caches not prebuilt: %s", e)


def score_pairs_concurrently(
    *,
    workers: int,
    buffers: list,
    items: Any,
    common: dict,
    score_one_pair: Callable[..., Any],
    consume: Callable[[Any, Any, Any, Any, Any], None],
    st: Any,
    rejection_ledger_out: "list | None",
    serial_main_thread: bool,
    operand_marginal_mi: Callable[[Any], float],
) -> None:
    """Score ``items`` (``((raw_vars_pair, pair_mi), uplift)`` in pair order) on ``workers`` threads; ``consume(pair, pair_mi, entry, best_config, best_mi)``
    is called on this thread in pair order, after the pair's private rejection records were appended to the shared ledgers."""
    from .._edge_pool import _capture_device_scope
    from .._fe_deadline import _state as _deadline_state, fe_deadline_scope
    from .._fit_context import capture_fit_context, fit_context_scope

    for var in sorted(st.unique_vars):
        operand_marginal_mi(var)

    deadline = getattr(_deadline_state, "deadline", None)
    context = capture_fit_context()
    device_scope = _capture_device_scope()
    ticket = PairDrawTicket()
    pool: "queue.SimpleQueue[Any]" = queue.SimpleQueue()
    for buf in buffers:
        pool.put(buf)
    worker_budget = int(st._n_workers) * int(workers)

    def _task(k: int, pair: Any, pair_mi: Any) -> tuple:
        """Score pair ``k`` on a worker thread with private ledgers, its own buffer and the ordered RNG."""
        buf = pool.get()
        recs: list = []
        ledger: "list | None" = [] if rejection_ledger_out is not None else None
        try:
            with fe_deadline_scope(deadline), fit_context_scope(context), device_scope():
                entry, best_config, best_mi = score_one_pair(
                    raw_vars_pair=pair, pair_mi=pair_mi, rejection_records=recs, rejection_ledger_out=ledger, final_transformed_vals_shared=buf,
                    _rng_extval=OrderedRng(st._rng_extval, ticket, k), _n_workers=worker_budget, serial_main_thread=False, **common,
                )
            return entry, best_config, best_mi, recs, ledger
        finally:
            ticket.resolve(k)
            pool.put(buf)

    pending: "list[tuple[Any, Any, Future]]" = []

    def _consume_head() -> None:
        """Wait for the oldest pending pair, merge its private records into the shared ledgers and hand its result on, in pair order."""
        pair, pair_mi, fut = pending.pop(0)
        entry, best_config, best_mi, recs, ledger = fut.result()
        st._rejection_records.extend(recs)
        if rejection_ledger_out is not None and ledger:
            rejection_ledger_out.extend(ledger)
        consume(pair, pair_mi, entry, best_config, best_mi)

    chunk_state = common["chunk_state"]
    chunked = bool(common["_chunk_global_batch"]) and common["_chunk_buffer"] is not None
    pair_to_chunk = common["_pair_to_chunk"]
    max_in_flight = 2 * int(workers)
    ex = ThreadPoolExecutor(max_workers=int(workers), thread_name_prefix="fe-pair")
    try:
        for k, ((pair, pair_mi), _uplift) in enumerate(items):
            if chunked:
                my_chunk = pair_to_chunk.get(pair)
                if my_chunk is not None and my_chunk != chunk_state["loaded_idx"]:
                    while pending:  # every pair of the loaded chunk finishes before its buffer slot can be refilled
                        _consume_head()
                    _preload_chunk(pair, common, serial_main_thread)
            pending.append((pair, pair_mi, ex.submit(_task, k, pair, pair_mi)))
            while pending and (len(pending) >= max_in_flight or pending[0][2].done()):
                _consume_head()
        while pending:
            _consume_head()
    except BaseException:
        ticket.abort()
        for _p, _m, fut in pending:
            fut.cancel()
        raise
    finally:
        ex.shutdown(wait=True)
