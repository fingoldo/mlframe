"""Device-side counterpart of ``_gpu_bitonic_rank.pad_rows`` for rows that already live on the device (equal-length rows, no host round trip)."""

from __future__ import annotations

from typing import Any


def pad_device_rows(cp: Any, rows: Any) -> tuple:
    """``(matrix, lens, N)`` of a device ``(R, m)`` matrix: the rows as a device ``(R, N)`` double matrix with +inf padding, the device lengths and the power-of-two width ``N``."""
    R, m = int(rows.shape[0]), int(rows.shape[1])
    N = 2
    while N < m:
        N *= 2
    M = cp.full((R, N), cp.inf, dtype=cp.float64)  # Intentional float64: the statistic runs in double precision, as the host reference
    M[:, :m] = rows
    return M, cp.full(R, m, dtype=cp.int32), N
