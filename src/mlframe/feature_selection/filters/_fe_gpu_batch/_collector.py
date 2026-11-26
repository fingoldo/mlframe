"""Cross-family candidate collector for the GPU FE batcher.

Many FE families each emit a SMALL candidate matrix (tens-hundreds of columns on a low-cardinality target).
Scoring them one family at a time issues many small-grid GPU launches that under-occupy a weak card and pay
per-call overhead (H2D + radix-edge + MI launch) each time. This collector concatenates several families'
candidate columns into ONE (n, sum_K) matrix and scores them in ONE batched MI call, amortising the
per-call overhead and raising GPU occupancy (the bigger grid fills more SMs).

Measured on a GTX 1050 Ti (F=20 families x 30 cols, batched vs separate), DEFAULT-ACTIVE on both backends:
  * CPU (the dispatcher's default on this card): ~1.44-1.57x - batching N small njit prange calls into one
    amortises per-call dispatch + fills the cores better (the win this card actually realises by default).
  * GPU f32: ~1.32x - amortises the per-call H2D + launch overhead (nsys: 20 H2D + 20 launch-sets -> 1).
The win grows with the number of small families. (A column-major MI kernel to "coalesce" the big batched read
was tried and REJECTED: the transpose costs more than it saves, 0.38x.) Per-column MI is independent, so the
batched result is BIT-IDENTICAL to the per-family results (just reassembled by column offset) - the collector
never changes selection.
"""
from __future__ import annotations

from .._fast_host_ops import stack_columns

from typing import Any, Sequence

import numpy as np


def collect_and_score(matrices: Sequence[Any], y_codes: np.ndarray, nbins: int = 10) -> list[np.ndarray]:
    """Score a list of per-family candidate matrices (each (n, k_f), same n) in ONE batched MI call via the
    dispatcher (CPU/GPU by flags+hardware). Returns a list of per-family (k_f,) double MI arrays in input
    order - bit-identical to scoring each separately (per-column MI is independent), just reassembled by
    column offset. None / empty matrices map to empty results."""
    sizes = []
    valid = []
    for m in matrices:
        if m is None:
            sizes.append(0)
            continue
        a = np.asarray(m)
        if a.size == 0:
            sizes.append(0)
            continue
        if a.ndim == 1:
            a = a.reshape(-1, 1)
        sizes.append(int(a.shape[1]))
        valid.append(a)
    if not valid:
        return [np.zeros(0, dtype=np.float64) for _ in matrices]  # Intentional float64: empty MI statistic output (dtype matches non-empty path)

    # Keep the families' own float32 columns float32: a blanket upcast to double precision doubled the host copy, the stacked matrix and (when the scorer then re-cast it) the host-side conversion
    # (100000 x 500: 83 ms of host cast plus 49 ms of upload of the 170 ms call); a mix with any wider or non-float column is promoted to double precision as before.
    # Intentional float64: promotion target for a mix that holds a wide or non-float column
    target = np.float32 if all(v.dtype == np.float32 for v in valid) else np.float64
    big = stack_columns([v if v.dtype == target else v.astype(target) for v in valid])
    from .._fe_batch_dispatch import fe_batch_mi
    mi = np.asarray(fe_batch_mi(big, y_codes, nbins))

    out, off = [], 0
    for s in sizes:
        if s == 0:
            out.append(np.zeros(0, dtype=np.float64))  # Intentional float64: empty MI statistic output (dtype matches non-empty path)
        else:
            out.append(mi[off : off + s])
            off += s
    return out
