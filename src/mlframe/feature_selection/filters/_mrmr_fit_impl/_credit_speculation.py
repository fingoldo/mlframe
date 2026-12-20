"""The unary credit started on the plain target while the target-link choice still decides which target it runs on.

The tail of a fit runs the target transform search, the choice between the target and its link (two dry credit runs) and then the real credit on the chosen target, one after the other: the real run
starts only after the choice. When the choice keeps the plain target (the common answer) the real run is the one that could have started with the dry runs, and the machine is mostly idle meanwhile (the GPU a
tenth busy, two of eight cores). The run is therefore started on a worker thread beside the choice, on an overlay of the estimator (it reads the estimator and writes five attributes, which the overlay holds
apart); when the choice agrees its result and attributes are adopted, otherwise the speculative run is waited for, dropped, and the credit runs on the linked target as before.

The result is the one of the serial order: ``credit_unary_forms`` is deterministic in its inputs (its own seeded generators, content-keyed memos), and the dry runs work on scratch estimators of their own.
``MLFRAME_CREDIT_SPECULATE=0`` turns the overlap off.
"""

from __future__ import annotations

import logging
import os
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

logger = logging.getLogger(__name__)


def speculation_enabled() -> bool:
    """On unless ``MLFRAME_CREDIT_SPECULATE`` is set to a false spelling."""
    return os.environ.get("MLFRAME_CREDIT_SPECULATE", "1").strip().lower() not in ("0", "false", "off", "no")


def _note(outcome: str) -> None:
    """Record in the execution log whether the speculative credit was adopted or discarded (a zero-length interval named for it, on the calling thread)."""
    from mlframe.feature_selection.filters._fe_family_timing import fe_family_timer

    with fe_family_timer(f"stage:unary_credit_speculation_{outcome}"):
        pass


class _Overlay:
    """The estimator seen through a layer that keeps what is written to it: reads fall through to the estimator, writes stay in the layer (``written``)."""

    def __init__(self, base: Any) -> None:
        object.__setattr__(self, "_base", base)
        object.__setattr__(self, "written", {})

    def __getattr__(self, name: str) -> Any:
        """The attribute the layer holds, else the estimator's (an absent one raises ``AttributeError`` as on the estimator, so ``getattr`` defaults work)."""
        written = object.__getattribute__(self, "written")
        if name in written:
            return written[name]
        return getattr(object.__getattribute__(self, "_base"), name)

    def __setattr__(self, name: str, value: Any) -> None:
        """Keep the value in the layer."""
        self.written[name] = value


class SpeculativeCredit:
    """One credit run in flight on a worker thread, on an overlay of ``mrmr``."""

    def __init__(self, mrmr: Any, X: Any, y: Any, names: "list[str]", seed: int, verbose: int) -> None:
        from mlframe.feature_selection.filters._fe_unary_credit import credit_unary_forms

        from mlframe.feature_selection.filters._fe_family_timing import fe_family_timer
        from mlframe.feature_selection.filters.engineered_recipes import current_replay_scope, joined_replay_scope

        scope = current_replay_scope()  # the run replays the engineered columns the choice beside it replays: on the starter's replay scope they are read back once

        def run() -> Any:
            """The credit on the worker thread, timed as its own interval so the execution log shows the overlap (the adopted or discarded run)."""
            with joined_replay_scope(scope), fe_family_timer("stage:unary_credit_speculative"):
                return credit_unary_forms(self._overlay, X, y, names, seed=seed, verbose=verbose)

        self._overlay = _Overlay(mrmr)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="credit-spec")
        self._future: "Future[Any]" = self._pool.submit(run)

    def adopt(self, mrmr: Any) -> Any:
        """The result of the run, with the attributes it wrote copied onto ``mrmr``; raises what the run raised (the caller then runs the credit itself)."""
        try:
            out = self._future.result()
        finally:
            self._pool.shutdown(wait=False)
        _note("adopted")
        for name, value in self._overlay.written.items():
            setattr(mrmr, name, value)
        return out

    def discard(self) -> None:
        """Wait for the run to end and drop its result: it must not keep the card and the interpreter busy beside what runs next."""
        _note("discarded")
        try:
            self._future.result()
        except Exception as exc:  # best-effort: a failed speculative run is simply not used
            logger.debug("speculative credit run dropped after a failure (%s: %s)", type(exc).__name__, exc)
        finally:
            self._pool.shutdown(wait=False)


__all__ = ["SpeculativeCredit", "speculation_enabled"]
