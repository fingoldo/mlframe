"""Operand arrays for every unordered pair of a variable list, built without the C(k, 2) index arrays."""

from __future__ import annotations

import numpy as np

# Pairs converted to Python ints per chunk when a per-pair dict is filled from the operand arrays.
_DICT_FILL_CHUNK = 1_000_000


def pair_operand_arrays(k_vars: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(pair_a, pair_b)`` for every ``i < j`` over ``k_vars``, in ``itertools.combinations`` order.

    Equal to ``k_vars[np.triu_indices(k, 1)]`` for both halves, but written row by row into the two outputs, so the two C(k, 2)
    int64 index arrays ``np.triu_indices`` returns are never allocated (at k=5000 those alone are 200 MB).
    """
    from ._pair_operand_arrays_ktc import pair_operand_arrays_auto

    return pair_operand_arrays_auto(k_vars)


#: Widest column index the dense twin of a :class:`PairBiasMap` covers (a 3000 x 3000 double matrix is 72 MB); a wider map keeps the dict alone.
_DENSE_BIAS_MAX_WIDTH = 3000


class PairBiasMap(dict):
    """``{(lo, hi): bias}`` of unordered column pairs with a dense ``(W, W)`` double twin, so a batch of pairs is looked up with one gather instead of a dict probe per pair (0.35 s for 350000 pairs).

    The twin is filled only by :meth:`fill`; any other mutation marks it stale and :meth:`lookup` then returns ``None`` (the caller probes the dict). An absent pair reads 0.0 in both.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._dense: "np.ndarray | None" = None
        self._stale = bool(self)

    def _mark_stale(self) -> None:
        """Forget the twin after a mutation it did not see."""
        self._stale = True
        self._dense = None

    def __setitem__(self, key, value):
        self._mark_stale()
        super().__setitem__(key, value)

    def __delitem__(self, key):
        self._mark_stale()
        super().__delitem__(key)

    def update(self, *args, **kwargs):
        """``dict.update``; the twin goes stale."""
        self._mark_stale()
        super().update(*args, **kwargs)

    def setdefault(self, key, default=None):
        """``dict.setdefault``; the twin goes stale."""
        self._mark_stale()
        return super().setdefault(key, default)

    def pop(self, *args):
        """``dict.pop``; the twin goes stale."""
        self._mark_stale()
        return super().pop(*args)

    def popitem(self):
        """``dict.popitem``; the twin goes stale."""
        self._mark_stale()
        return super().popitem()

    def clear(self):
        """``dict.clear``; an empty map has an empty, valid twin."""
        super().clear()
        self._dense = None
        self._stale = False

    def __reduce__(self):
        """Pickle as a plain mapping of the items (the twin is rebuilt by the next :meth:`fill`, and goes stale until then)."""
        return (self.__class__, (dict(self),))

    def fill(self, pair_a: np.ndarray, pair_b: np.ndarray, bias: np.ndarray) -> None:
        """Set ``self[(min, max)] = float(bias[p])`` for every pair ``p`` and the same cells of the dense twin."""
        a = np.asarray(pair_a, dtype=np.int64)
        b = np.asarray(pair_b, dtype=np.int64)
        v = np.asarray(bias, dtype=np.float64)  # Intentional float64: the biases are kept in double, as the dict's Python floats
        lo = np.minimum(a, b)
        hi = np.maximum(a, b)
        for start in range(0, int(lo.shape[0]), _DICT_FILL_CHUNK):
            stop = min(int(lo.shape[0]), start + _DICT_FILL_CHUNK)
            dict.update(self, zip(zip(lo[start:stop].tolist(), hi[start:stop].tolist()), v[start:stop].tolist()))
        if self._stale or lo.size == 0:
            return
        if int(lo.min()) < 0:
            self._mark_stale()
            return
        width = int(hi.max()) + 1
        if width > _DENSE_BIAS_MAX_WIDTH:
            self._mark_stale()
            return
        if self._dense is None or self._dense.shape[0] < width:
            grown = np.zeros((width, width), dtype=np.float64)  # Intentional float64: the twin holds the dict's double values exactly
            if self._dense is not None:
                k = self._dense.shape[0]
                grown[:k, :k] = self._dense
            self._dense = grown
        self._dense[lo, hi] = v

    def lookup(self, pair_a: np.ndarray, pair_b: np.ndarray) -> "np.ndarray | None":
        """``[self.get((min, max), 0.0)]`` for the pairs, from the dense twin; ``None`` when the twin is stale."""
        if self._stale:
            return None
        a = np.asarray(pair_a, dtype=np.int64)
        b = np.asarray(pair_b, dtype=np.int64)
        out = np.zeros(a.shape[0], dtype=np.float64)  # Intentional float64: the biases are kept in double
        if self._dense is None or a.size == 0:
            return out
        lo = np.minimum(a, b)
        hi = np.maximum(a, b)
        inside = (lo >= 0) & (hi < self._dense.shape[0])
        out[inside] = self._dense[lo[inside], hi[inside]]
        return out


def fill_pair_bias(target: dict, pair_a: np.ndarray, pair_b: np.ndarray, bias: np.ndarray) -> None:
    """Set ``target[(min, max)] = float(bias[p])`` for every pair ``p``, converting at most ``_DICT_FILL_CHUNK`` pairs to Python at once."""
    n = int(pair_a.shape[0])
    if int(pair_b.shape[0]) != n or int(bias.shape[0]) != n:
        raise ValueError(f"pair_a, pair_b and bias must have equal lengths, got {n}, {int(pair_b.shape[0])}, {int(bias.shape[0])}")
    if isinstance(target, PairBiasMap):
        target.fill(pair_a, pair_b, bias)
        return
    for start in range(0, n, _DICT_FILL_CHUNK):
        stop = min(n, start + _DICT_FILL_CHUNK)
        for a, b, v in zip(pair_a[start:stop].tolist(), pair_b[start:stop].tolist(), bias[start:stop].tolist()):
            target[(a, b) if a <= b else (b, a)] = float(v)
