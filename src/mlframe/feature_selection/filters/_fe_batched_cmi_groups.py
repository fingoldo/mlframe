"""The batched CMI of SEVERAL conditioning codes in one device workload and one read.

``batched_cmi_gpu`` scores the columns of one candidate matrix against one conditioning code ``z``: about a dozen blocking reads per call (widths, range guards, the entropies and cell counts of ``z`` and of
``(y, z)``, the result). A caller with many groups of candidates, each group with its own ``z`` (the statistics of one (group column, aggregate) pair share their ``z``), paid those reads once per group.
Here every group keeps its entropies and cell counts on the device, the CMI of the group is assembled there, and one read returns the values of all groups, in the order of the groups and of the columns.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def _entropy_and_cells(cp: Any, codes: Any, by: Any, k_codes: int, k_by: int, inv_n: float) -> "tuple[Any, Any]":
    """``(entropy, occupied cells)`` of the joint of each column of ``codes`` ``(n, K)`` with the single code ``by`` (levels ``k_by``), both device vectors ``(K,)``: the fused one-launch kernel where the
    column histogram fits the shared memory, else the count matrix and its row reduction."""
    from ._fe_batched_mi_cmi import _batched_joint_entropy_and_k2
    from ._fe_batched_mi_cmi_hist import _batched_joint_counts2, _rows_entropy_and_k

    fused = _batched_joint_entropy_and_k2(codes, by, int(k_codes), int(k_by), inv_n)
    if fused is not None:
        return fused[0], fused[1]
    entropy, cells = _rows_entropy_and_k(_batched_joint_counts2(codes, by, int(k_codes), int(k_by)), inv_n)
    return entropy, cells


def batched_cmi_groups_gpu(groups: "Sequence[tuple[Any, Any, int]]", y: Any, kx: int, ky: int, return_cards: bool = False) -> Any:
    """``CMI(x; y | z)`` in nats (Miller-Madow plug-in, the value of ``batched_cmi_gpu`` per column) of every column of every group, concatenated in the order of the groups.

    ``groups`` is ``[(x_cols (n, m) codes, z (n,) codes, kz), ...]``: the candidate codes of the group, its conditioning code and the level count of ``z``; ``kx`` / ``ky`` are the level counts of the candidate
    codes and of ``y`` for all groups. The codes must be non-negative and below their level counts (the caller checks them: no range guard runs here). Returns a host double-precision vector; with ``return_cards`` a list with one
    ``(cmi (m,), k_z, k_xz (m,), k_yz, k_xyz (m,))`` per group (the occupied-cell counts of the analytic null, the form of ``batched_cmi_gpu(..., return_cards=True)``) from the same one read."""
    import cupy as cp

    from ._fe_batched_mi import _device_code_matrix, _device_label_codes

    if not groups:
        return np.zeros(0, dtype=np.float64)  # Intentional float64: CMI statistic vector
    first = _device_code_matrix(cp, groups[0][0])
    n = int(first.shape[0])
    dy = _device_label_codes(cp, y, n)
    nf = float(max(1, n))
    inv_n = 1.0 / nf
    zeros = cp.zeros(n, dtype=cp.int64)
    outs = []
    for i, (x_cols, z, kz) in enumerate(groups):
        X = first if i == 0 else _device_code_matrix(cp, x_cols)
        dz = z.astype(cp.int64, copy=False).ravel() if isinstance(z, cp.ndarray) else cp.asarray(np.asarray(z).ravel().astype(np.int64))
        kz, kyz = int(kz), int(ky) * int(kz)
        yz = dy * kz + dz
        h_xz, k_xz = _entropy_and_cells(cp, X, dz, kx, kz, inv_n)
        h_xyz, k_xyz = _entropy_and_cells(cp, X, yz, kx, kyz, inv_n)
        h_z, k_z = _entropy_and_cells(cp, dz[:, None], zeros, kz, 1, inv_n)
        h_yz, k_yz = _entropy_and_cells(cp, yz[:, None], zeros, kyz, 1, inv_n)
        # the assembly of ``_cmi_assemble`` with the y/z terms as device scalars: max((h_xz - h_xyz + (h_yz - h_z)) - ((k_xyz - k_xz) + (k_z - k_yz)) / 2n, 0)
        cmi = cp.maximum((h_xz - h_xyz + (h_yz - h_z)) - ((k_xyz - k_xz) + (k_z - k_yz)) * (1.0 / (2.0 * nf)), 0.0)
        if return_cards:
            # Intentional float64: the integer counts and their entropy sums are exact in double precision
            as_f64 = lambda v: v.astype(cp.float64).ravel()  # noqa: E731
            outs.append(cp.concatenate([as_f64(cmi), as_f64(k_z), as_f64(k_xz), as_f64(k_yz), as_f64(k_xyz)]))
        else:
            # Intentional float64: the CMI sums of the batch are returned in double precision, like the per-group kernels
            outs.append(cmi.astype(cp.float64).ravel())
    flat = np.asarray(cp.asnumpy(cp.concatenate(outs)), dtype=np.float64)  # Intentional float64: CMI statistic vector
    if not return_cards:
        return flat
    result = []
    offset = 0
    for x_cols, _z, _kz in groups:
        m = int(x_cols.shape[1]) if getattr(x_cols, "ndim", 1) == 2 else 1
        part = flat[offset : offset + 3 * m + 2]
        offset += 3 * m + 2
        result.append((part[:m], int(part[m]), part[m + 1 : 2 * m + 1].astype(np.int64), int(part[2 * m + 1]), part[2 * m + 2 :].astype(np.int64)))
    return result
