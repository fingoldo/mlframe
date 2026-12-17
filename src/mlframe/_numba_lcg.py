"""Wrapping 64-bit multiply-add for the permutation LCGs, warning-free in compiled and interpreted runs alike.

The permutation kernels seed and step a 64-bit LCG (``state * A + C``) and rely on unsigned wraparound modulo 2**64. Compiled by numba that is plain machine
arithmetic. Under ``NUMBA_DISABLE_JIT=1`` (the nightly kernel-body coverage run) the same expression runs on numpy ``uint64`` scalars, which wrap identically but
emit ``RuntimeWarning: overflow encountered in scalar multiply/add`` on every step. The interpreted form here does the arithmetic on Python integers and masks it to
64 bits, so both modes return the same state with no warning.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import config as numba_config
from numba import njit

_MASK64 = (1 << 64) - 1

if numba_config.DISABLE_JIT:

    def umuladd(a: Any, b: Any, c: Any) -> Any:
        """``(a * b + c) mod 2**64`` as ``np.uint64``, computed on Python integers so no overflow warning fires."""
        return np.uint64((int(a) * int(b) + int(c)) & _MASK64)

else:

    @njit(inline="always", cache=True, nogil=True)
    def umuladd(a: Any, b: Any, c: Any) -> Any:
        """``(a * b + c) mod 2**64`` as ``np.uint64``: unsigned machine arithmetic, which wraps."""
        return np.uint64(a) * np.uint64(b) + np.uint64(c)


__all__ = ["umuladd"]
