"""Ledger of the device-placement decisions of a fit: what was put on the card, what was refused, what was evicted and what had to be uploaded again because it was.

The fit places arrays on the card in several caches (the frame store, the resident operands, the candidate code pool), each with a budget of its own. This module only records: a site calls :func:`note` with
what it did and how many bytes, and :func:`note_evicted` / :func:`was_evicted` pair an eviction with the upload that later has to bring the same array back (the cost of the eviction, in bytes). The tally is
read by ``snapshot`` / ``lines`` (``fit_transfers.py`` prints it) and cleared by ``reset``.

A refusal and a re-upload after eviction are warnings (throttled per site and action): they mean the budget of that cache did not hold what the fit asked of it.
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from typing import Any, Hashable

from mlframe.utils.log_throttle import log_throttle

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_TALLY: "dict[tuple[str, str], list[int]]" = {}  # (site, action) -> [events, bytes]
_EVICTED: "OrderedDict[tuple[str, Hashable], int]" = OrderedDict()  # (site, key) -> bytes of an evicted array not yet uploaded again
_EVICTED_KEYS_MAX = 8192  # the oldest records go first; a re-upload after that is not paired

#: The actions that mean the cache did not hold what was asked of it (they log a warning).
WARN_ACTIONS = ("refused", "reupload_after_evict")


def note(site: str, action: str, nbytes: int, events: int = 1) -> None:
    """Record ``events`` placement events of ``action`` at ``site`` totalling ``nbytes`` (a warning for a refusal or a re-upload after eviction)."""
    with _LOCK:
        tally = _TALLY.setdefault((site, action), [0, 0])
        tally[0] += int(events)
        tally[1] += int(nbytes)
        total = tally[1]
    if action in WARN_ACTIONS:
        log_throttle(logger, f"placement.{site}.{action}", logging.WARNING, "device placement at %s: %s (%d MB so far); the cache's budget did not hold what the fit asked of it", site, action, total >> 20)


def note_evicted(site: str, key: Hashable, nbytes: int) -> None:
    """Record that the array ``key`` of ``nbytes`` was evicted from ``site``'s cache, and remember it for :func:`was_evicted`."""
    note(site, "evicted", nbytes)
    with _LOCK:
        _EVICTED[(site, key)] = int(nbytes)
        while len(_EVICTED) > _EVICTED_KEYS_MAX:
            _EVICTED.popitem(last=False)  # evict-ok: the ledger only remembers which keys were evicted (for was_evicted); losing the oldest note changes a statistic, never a result


def was_evicted(site: str, key: Hashable) -> bool:
    """Whether ``key`` was evicted from ``site`` and not uploaded again since (the record is consumed)."""
    with _LOCK:
        return _EVICTED.pop((site, key), None) is not None


def snapshot() -> "dict[tuple[str, str], tuple[int, int]]":
    """``{(site, action): (events, bytes)}`` of everything recorded since the last :func:`reset`."""
    with _LOCK:
        return {k: (v[0], v[1]) for k, v in _TALLY.items()}


def lines() -> "list[str]":
    """One printable line per (site, action), the largest byte count first."""
    return [f"PLACEMENT {site:<24} {action:<22} {events:>8} events {nbytes / 1e6:>10.1f} MB" for (site, action), (events, nbytes) in sorted(snapshot().items(), key=lambda kv: -kv[1][1])]


def reset() -> None:
    """Forget everything recorded."""
    with _LOCK:
        _TALLY.clear()
        _EVICTED.clear()


def as_dict() -> "dict[str, Any]":
    """The tally as a JSON-friendly dict (``"site|action" -> [events, bytes]``)."""
    return {f"{s}|{a}": list(v) for (s, a), v in snapshot().items()}


__all__ = ["WARN_ACTIONS", "as_dict", "lines", "note", "note_evicted", "reset", "snapshot", "was_evicted"]
