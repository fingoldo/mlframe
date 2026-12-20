"""The order-1 maxT floor's scaled codes and bin counts from a one-byte code matrix, in tiles of rows and candidates.

``_permutation_null._order1_scaled_flat_njit`` walks every row of a 64-candidate tile writing one byte to each of the 64 output segments, and keeps a running minimum and
maximum per element for the range check: 0.35 s for 2800 candidates of a 100000-row int8 matrix. Here a tile goes through 64 rows at a time, each candidate's 64 codes
written as one run, the codes counted by their byte value in a tile-local table and checked against the bin count once per tile: 0.20 s, the same codes and counts.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

_TILE = 64  # candidates a parallel task: neighbouring columns of a row share its cache lines
_ROWS = 64  # rows a pass of the tile: its lines stay in L1 while each candidate's run of codes is written


@njit(cache=True, nogil=True, parallel=True)
def order1_scaled_bytes_njit(
    factors_data: np.ndarray, cols: np.ndarray, nbs: np.ndarray, nbins_y: int, limit: int, out: np.ndarray, counts: np.ndarray, bad: np.ndarray
) -> None:
    """``out[j*n:(j+1)*n] = code * nbins_y`` of column ``cols[j]`` of the one-byte ``factors_data``, its bin counts added into ``counts[j]``, and ``bad[j]`` set when a code
    lies outside ``[0, nbs[j])``. ``limit``: 128 for signed bytes (byte values from 128 up are negative codes), 256 for unsigned."""
    n = factors_data.shape[0]
    k = cols.shape[0]
    n_tiles = (k + _TILE - 1) // _TILE
    for t in prange(n_tiles):
        j0 = t * _TILE
        j1 = min(k, j0 + _TILE)
        loc = np.zeros((_TILE, 256), dtype=np.int64)
        for i0 in range(0, n, _ROWS):
            i1 = min(n, i0 + _ROWS)
            for j in range(j0, j1):
                c = cols[j]
                base = j * n
                lj = loc[j - j0]
                for i in range(i0, i1):
                    v = np.int64(factors_data[i, c])
                    out[base + i] = v * nbins_y
                    lj[v & 255] += 1
        for j in range(j0, j1):
            nb = nbs[j]
            for b in range(256):
                cnt = loc[j - j0, b]
                if cnt:
                    if b < nb and b < limit:
                        counts[j, b] += cnt
                    else:
                        bad[j] = True
