"""The draws of numba's ``np.random.seed(s)`` / ``np.random.randint(0, n)`` from a Mersenne Twister state held in a local array.

numba reaches its generator through a thread-local state pointer on every draw, which made a 25000-atom Fisher-Yates shuffle cost 24 ns a swap; with the state in a local array the
compiler keeps the index in a register and the twist is the only call. The stream is numba's (``_random.c``: ``numba_rnd_init`` is ``init_genrand`` of the seed's low 32 bits,
``numba_rnd_shuffle`` the reference twist; ``randomimpl._randrange_impl``: the low ``bit_length(n - 1)`` bits of one tempered word, redrawn while ``>= n``, no draw for ``n == 1``), so a kernel
switching to it makes the same swaps (``test_local_generator_draws_numbas_stream`` compares the two). Bounds wider than 32 bits are not modelled: callers draw below the atom count of one node.
"""

from __future__ import annotations

import numpy as np
from numba import njit

MT_N = 624
_MT_M = 397
_MATRIX_A = 0x9908B0DF
_UPPER = 0x80000000
_LOWER = 0x7FFFFFFF
_MASK32 = 0xFFFFFFFF


@njit(nogil=True, cache=True, inline="always")
def mt_seed(mt: np.ndarray, seed: int) -> int:
    """Fill ``mt`` (``MT_N`` int64 words) as ``np.random.seed(seed)`` does inside numba; returns the word index to continue from (``MT_N``: the first draw twists)."""
    s = seed & _MASK32
    for pos in range(MT_N):
        mt[pos] = s
        s = (1812433253 * (s ^ (s >> 30)) + pos + 1) & _MASK32
    return MT_N


@njit(nogil=True, cache=True)
def mt_twist(mt: np.ndarray) -> None:
    """Regenerate the ``MT_N`` words of ``mt`` (``numba_rnd_shuffle``)."""
    for i in range(MT_N - _MT_M):
        y = (mt[i] & _UPPER) | (mt[i + 1] & _LOWER)
        mt[i] = mt[i + _MT_M] ^ (y >> 1) ^ (_MATRIX_A if (y & 1) else 0)
    for i in range(MT_N - _MT_M, MT_N - 1):
        y = (mt[i] & _UPPER) | (mt[i + 1] & _LOWER)
        mt[i] = mt[i + _MT_M - MT_N] ^ (y >> 1) ^ (_MATRIX_A if (y & 1) else 0)
    y = (mt[MT_N - 1] & _UPPER) | (mt[0] & _LOWER)
    mt[MT_N - 1] = mt[_MT_M - 1] ^ (y >> 1) ^ (_MATRIX_A if (y & 1) else 0)


@njit(nogil=True, cache=True, inline="always")
def _tempered(y: int) -> int:
    """The tempering of one state word."""
    y ^= y >> 11
    y ^= (y << 7) & 0x9D2C5680
    y ^= (y << 15) & 0xEFC60000
    y ^= y >> 18
    return y & _MASK32


@njit(nogil=True, cache=True, inline="always")
def bits_mask(m: int) -> int:
    """``2 ** bit_length(m) - 1``: the mask of the draw below ``m + 1``."""
    mask = 0
    while mask < m:
        mask = (mask << 1) | 1
    return mask


@njit(nogil=True, cache=True)
def mt_shuffle_range(work: np.ndarray, lo: int, hi: int, mt: np.ndarray, idx: int) -> int:
    """Fisher-Yates over ``work[lo:hi]`` with the swaps of ``for i in range(hi - 1, lo, -1): j = lo + np.random.randint(0, i - lo + 1)``; returns the word index after the last draw."""
    if hi - lo < 2:
        return idx
    mask = bits_mask(hi - 1 - lo)
    for i in range(hi - 1, lo, -1):
        m = i - lo  # the draw is below m + 1 >= 2
        while (mask >> 1) >= m:
            mask >>= 1
        while True:
            if idx >= MT_N:
                mt_twist(mt)
                idx = 0
            r = _tempered(mt[idx]) & mask
            idx += 1
            if r <= m:
                break
        j = lo + r
        tmp = work[i]
        work[i] = work[j]
        work[j] = tmp
    return idx
