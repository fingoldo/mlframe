"""NumPy twin of ``info_theory.batch_pair_mi_perm_batched`` for a process that runs with ``NUMBA_DISABLE_JIT=1``.

The compiled kernel counts the ``(pair joint, permuted target)`` table of every pair and shuffle in a scalar loop; run as plain Python that loop is a billion interpreter steps for a pool of a few thousand pairs. Here the K shuffles of one pair
are counted by ONE ``bincount`` over ``K x n`` flat cell indices and the plug-in MI ``sum jf * log(jf / (px * py))`` is a vectorised sum over the occupied cells, so the cost is that of a few array passes per pair. The counts are the same exact
integers; the final sum adds the cells in numpy's pairwise order instead of the kernel's sequential order, so the values agree to float rounding (~1e-15 relative), not bit for bit.
"""

from __future__ import annotations

import numpy as np

#: Cells of the flat ``(shuffle, row)`` index array built at once: ``K`` is processed in blocks so a long frame or a large K does not allocate ``K x n`` int64s.
_BLOCK_ELEMENTS = 1 << 22


def batch_pair_mi_perm_numpy(
    factors_data: np.ndarray, pair_a: np.ndarray, pair_b: np.ndarray, nbins: np.ndarray, y_perms: np.ndarray, freqs_y: np.ndarray, cap: int
) -> np.ndarray:
    """``(K, n_pairs)`` plug-in MI of every pair against each of the ``K`` permuted targets of ``y_perms``; a pair whose dense table would exceed ``cap`` cells scores 0, as in the compiled kernel."""
    n = int(factors_data.shape[0])
    n_pairs = int(pair_a.shape[0])
    k_total = int(y_perms.shape[0])
    k_y = int(freqs_y.shape[0])
    out = np.zeros((k_total, n_pairs), dtype=np.float64)  # Intentional float64: statistic vector (MI), exact permutation ties
    if n == 0 or k_y <= 0:
        return out
    inv_n = 1.0 / n
    p_y = np.asarray(freqs_y, dtype=np.float64)  # Intentional float64: class prior of the statistic
    y_ok = (p_y > 0.0)[None, None, :]
    ys = np.ascontiguousarray(y_perms, dtype=np.int64)
    block = int(max(1, min(k_total, _BLOCK_ELEMENTS // max(1, n))))
    for p in range(n_pairs):
        a, b = int(pair_a[p]), int(pair_b[p])
        nb_a, nb_b = int(nbins[a]), int(nbins[b])
        if nb_a <= 0 or nb_b <= 0 or nb_b > cap // k_y or nb_a > cap // (nb_b * k_y):
            continue
        card = nb_a * nb_b
        cls_x = factors_data[:, a].astype(np.int64) * nb_b + factors_data[:, b].astype(np.int64)
        p_x = np.bincount(cls_x, minlength=card).astype(np.float64) * inv_n  # Intentional float64: marginal probabilities of the statistic
        for k0 in range(0, k_total, block):
            k1 = min(k_total, k0 + block)
            width = k1 - k0
            flat = (np.arange(width, dtype=np.int64)[:, None] * card + cls_x[None, :]) * k_y + ys[k0:k1]
            counts = np.bincount(flat.ravel(), minlength=width * card * k_y).reshape(width, card, k_y)
            joint = counts * inv_n
            occupied = (counts > 0) & y_ok
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(occupied, joint / (p_x[None, :, None] * p_y[None, None, :]), 1.0)
            out[k0:k1, p] = np.where(occupied, joint * np.log(ratio), 0.0).sum(axis=(1, 2))
    return out
