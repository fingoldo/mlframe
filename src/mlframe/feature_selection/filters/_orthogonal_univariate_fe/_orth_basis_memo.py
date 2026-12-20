"""Content-keyed memo for the univariate basis expansion, shared by every scorer of one fit.

Carved out of the package ``__init__`` for file size; the package re-exports every name defined here.
"""
from __future__ import annotations

from mlframe.feature_selection.filters._fe_frame_ops import fe_column_is_numeric, fe_column_values
import logging
import threading
from typing import Any, Callable

import numpy as np
import pandas as pd

from .._cache_release import register_cache_releaser
from mlframe.utils.log_throttle import log_throttle

logger = logging.getLogger(__name__)

_BASIS_MEMO_LOCK = threading.Lock()
_BASIS_MEMO: "dict[tuple, pd.DataFrame]" = {}  # content key -> the generated columns; one fit asks for the same expansion of the same columns from many scorers
_BASIS_MEMO_MAX_ENTRIES = 6
_BASIS_MEMO_MAX_BYTES = 768 * 1024 * 1024


def _release_basis_memo() -> int:
    """Drop the memoised basis expansions (registered for release under memory pressure); returns the bytes freed."""
    with _BASIS_MEMO_LOCK:
        freed = sum(int(df.memory_usage(index=False).sum()) for df in _BASIS_MEMO.values())
        _BASIS_MEMO.clear()
    return freed


register_cache_releaser(_release_basis_memo, rebuild_cost=2)  # a rebuild is a device pass over every source column and its read-back


def _basis_memo_key(X: pd.DataFrame, cols: Any, degrees: Any, basis: str, dedup: bool, thr: float, y: Any, routing: str) -> "tuple | None":
    """Content key of one call: the numeric source columns it can read, ``y`` and every parameter (``None`` when the inputs cannot be hashed)."""
    import hashlib

    new_hash: Callable[..., Any]
    try:
        import xxhash

        new_hash = xxhash.xxh3_128  # several times faster than blake2b on the ~1 GB a 100000 x 600 frame hashes per call
    except ImportError:

        def new_hash(data: Any = b"") -> Any:
            """blake2b stand-in when xxhash is not installed."""
            return hashlib.blake2b(data, digest_size=16)

    try:
        names = list(cols) if cols is not None else [c for c in X.columns if fe_column_is_numeric(X, c)]
        from .._column_content_hash import frame_column_hashes

        floats = [c for c in names if c in X.columns and X[c].dtype.kind == "f"] if X.columns.is_unique else []
        col_hashes = frame_column_hashes(X, floats) if floats else None  # on the device when the frame store holds the columns
        by_name = {} if col_hashes is None else dict(zip(floats, col_hashes))
        h = new_hash()
        for c in names:
            h.update(str(c).encode())
            if c in by_name:
                h.update(b"col128")
                h.update(np.ascontiguousarray(by_name[c]).view(np.uint8).data)
                continue
            arr = np.ascontiguousarray(fe_column_values(X, c))
            if arr.dtype == object or arr.dtype.kind not in "biufc":
                # A categorical / string / object column has no byte view (it made the whole key fail, so a call whose ``cols`` listed one never reached the memo): hash its values.
                h.update(np.ascontiguousarray(pd.util.hash_pandas_object(X[c], index=False).to_numpy()).view(np.uint8).data)
            else:
                h.update(arr.view(np.uint8).data)
        hy = None
        if y is not None:
            hy = new_hash(np.ascontiguousarray(np.asarray(y)).view(np.uint8).data).hexdigest()
        return (h.hexdigest(), tuple(map(str, names)), tuple(int(d) for d in degrees), str(basis), bool(dedup), float(thr), hy, str(routing), len(X))
    except Exception as exc:
        log_throttle(logger, "_orth_basis_memo.except_65", logging.WARNING, "basis memo key failed (%s); computing without the memo", exc)
        return None
