"""Which host paths does one MRMR fit take where a device path exists? Three counts from one fit at a given scale.

1. KTC choices: every ``ktc_device_chooser`` decision, per kernel label: how many calls and how much work went to the host and to the device (a host choice at large work is a candidate for a tuning sweep).
2. Declines and fallbacks: every log record that says a path was declined, fell back, or failed (``declin`` / ``fall`` / ``fallback`` / ``recompute`` / ``failed``), counted per message shape.
3. Host fills of resident codes: how often, how many bytes and from which caller the device codes of a pair-search block were copied to the host (a block whose codes are only read by the device gates should show none).

Usage:  python -m mlframe.feature_selection._benchmarks.profiling.host_path_census [--n 100000] [--p 100] [--target binary|continuous]
"""

from __future__ import annotations

import argparse
import collections
import logging
import os
import re
import traceback
import warnings
from typing import Any, Callable

import numpy as np

_STRICT_ENV = {"MLFRAME_FE_GPU_STRICT": "1", "MLFRAME_CMI_GPU": "1", "MLFRAME_FE_VRAM_F32": "1", "MLFRAME_FE_GPU_DISCRETIZE": "1", "MLFRAME_FE_GPU_BINNING": "1"}
_FALLBACK_WORDS = re.compile(r"declin|fall|fallback|recompute|failed", re.IGNORECASE)


class _FallbackLog(logging.Handler):
    """Counts the records whose message names a decline, a fallback or a failure, keyed by the logger and the message with its numbers masked."""

    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.counts: collections.Counter = collections.Counter()
        self.example: dict = {}

    def emit(self, record: logging.LogRecord) -> None:
        """Count one matching record."""
        message = record.getMessage()
        if _FALLBACK_WORDS.search(message):
            key = (record.name.split(".")[-1], re.sub(r"[0-9]+(\.[0-9]+)?", "#", message)[:140])
            self.counts[key] += 1
            self.example.setdefault(key, message[:240])


def _install_ktc_counter() -> "dict[str, list]":
    """Wrap ``ktc_device_chooser`` so that every decision is recorded as ``label -> [host calls, device calls, host work, device work]``; call before the kernel modules are imported."""
    from mlframe.feature_selection.filters import _ktc_fallback

    record: dict = collections.defaultdict(lambda: [0, 0, 0, 0])
    original = _ktc_fallback.ktc_device_chooser

    def wrapped(owner: str, label: str, **kwargs: Any) -> Callable[..., bool]:
        """The chooser of ``original`` that also counts what it answers."""
        chooser = original(owner, label, **kwargs)

        def counting(*args: Any, **kw: Any) -> bool:
            """One decision, recorded with its work (the product of the first two integer arguments)."""
            answer = bool(chooser(*args, **kw))
            work = 1
            for value in args[:2]:
                try:
                    work *= int(value)
                except (TypeError, ValueError):
                    pass
            row = record[label]
            row[1 if answer else 0] += 1
            row[3 if answer else 2] += work
            return answer

        return counting

    _ktc_fallback.ktc_device_chooser = wrapped
    return record


def _install_fill_counter() -> "dict[tuple, list]":
    """Record the host copies of resident pair-search codes: ``(kind, caller) -> [calls, bytes]``."""
    from mlframe.feature_selection.filters._feature_engineering_pairs import _pairs_chunk_codes as chunk_codes

    record: dict = collections.defaultdict(lambda: [0, 0])

    def caller() -> str:
        """The nearest mlframe frames above the copy."""
        frames = [f for f in traceback.extract_stack(limit=40)[:-3] if "mlframe" in f.filename and "host_path_census" not in f.filename and "_pairs_chunk_codes" not in f.filename]
        return " < ".join(f"{os.path.basename(f.filename)}:{f.name}:{f.lineno}" for f in reversed(frames[-3:]))

    for method in ("columns", "columns_t", "full_host"):
        original = getattr(chunk_codes.ChunkCodes, method)

        def make(name: str, inner: Callable[..., Any]) -> Callable[..., Any]:
            """``inner`` with the copy counted."""

            def counting(self: Any, *args: Any, **kwargs: Any) -> Any:
                """The real copy, recorded."""
                out = inner(self, *args, **kwargs)
                row = record[(name, caller())]
                row[0] += 1
                row[1] += int(getattr(out, "nbytes", 0))
                return out

            return counting

        setattr(chunk_codes.ChunkCodes, method, make(method, original))
    return record


def main() -> None:
    """Fit once at the requested scale (after a small warm-up) and print the three censuses."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=100_000)
    parser.add_argument("--p", type=int, default=100)
    parser.add_argument("--target", choices=("binary", "continuous"), default="binary")
    args = parser.parse_args()
    warnings.simplefilter("ignore", category=FutureWarning)
    warnings.simplefilter("ignore", category=DeprecationWarning)
    for key, value in _STRICT_ENV.items():
        os.environ.setdefault(key, value)
    ktc = _install_ktc_counter()
    fills = _install_fill_counter()
    handler = _FallbackLog()
    logging.getLogger().addHandler(handler)
    logging.getLogger().setLevel(logging.DEBUG)
    for noisy in ("numba", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    from mlframe.feature_selection._benchmarks.profiling import family_scale
    from mlframe.feature_selection.filters.mrmr import MRMR

    kwargs = family_scale.all_families_kwargs()
    kwargs["binning_scheme"] = "mdlp"
    MRMR(verbose=0, random_seed=0, n_jobs=1, **kwargs).fit(*family_scale._make(20_000, 30, 0)[:2])
    ktc.clear()
    fills.clear()
    handler.counts.clear()
    make = family_scale._make_regression if args.target == "continuous" else family_scale._make
    MRMR(verbose=0, random_seed=0, n_jobs=1, **kwargs).fit(*make(args.n, args.p, 0)[:2])
    print("== KTC choices (host calls / work, device calls / work)")
    for label, (n_host, n_dev, work_host, work_dev) in sorted(ktc.items(), key=lambda kv: -kv[1][2]):
        print(f"  {label[:44]:44s} host {n_host:5d} ({work_host:.3g})  device {n_dev:5d} ({work_dev:.3g})")
    print("== declines / fallbacks / failures in the log")
    for key, count in handler.counts.most_common(30):
        print(f"  {count:4d} {key[0]}: {handler.example[key]}")
    print("== host copies of resident pair-search codes")
    for (kind, where), (calls, size) in sorted(fills.items(), key=lambda kv: -kv[1][1])[:20]:
        print(f"  {kind:10s} calls {calls:4d}  {np.float64(size) / 2**20:9.1f} MB  {where[:150]}")


if __name__ == "__main__":
    main()
