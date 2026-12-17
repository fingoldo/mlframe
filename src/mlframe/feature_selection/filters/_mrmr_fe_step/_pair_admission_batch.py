"""Permutation-null admission verdicts of every candidate pair at once, grouped by anchor.

``_step_pairs_main_loop._pair_perm_null_admission`` decides, for a pair that fails the prevalence ratio but clears the max-T floor, whether the weaker operand's
``CMI(candidate; y | anchor)`` clears its conditional null. Pair by pair that is one observed CMI plus one null per pair, each a handful of small device
kernels and host reads (3567 pairs at about 0.65 ms in a 100000 x 100 every-family fit). The candidates that share an anchor are scored here by ONE
``batched_cmi_gpu(..., return_cards=True)`` call per block of candidates, and the null of each candidate is the analytic one from the cardinalities that
call returns (``precomp_cards``: the same occupied-cell counts the per-pair null recomputes, so the df is identical). Only the analytic regime is batched
(at least ``_cmi_analytic_null_min_n()`` rows); below it the per-pair permutation null runs as before.

The verdicts are returned in a dict keyed by the pair; ``_pair_perm_null_admission`` takes a verdict from it when present and otherwise scores the pair itself.
"""

from __future__ import annotations

import logging
from typing import Any, Sequence

import numpy as np
from mlframe.feature_selection.filters._fe_family_timing import fe_timed

from mlframe.utils.env_flags import env_int

from .._fe_cmi_redundancy_null import _CMI_FLOOR_QUANTILE as _CMI_QUANTILE
from mlframe.utils.log_throttle import log_throttle

logger = logging.getLogger(__name__)

_BLOCK_COLUMNS = 64  # candidates per batched CMI launch


def _block_analytic_nulls(n: int, k_z: Any, k_xz: Any, k_yz: Any, k_xyz: Any, quantile: float) -> "tuple[np.ndarray, np.ndarray, np.ndarray]":
    """``(floor, null_mean, applies)`` of a block from the cardinalities: ``_analytic_cmi_null``'s conditional branch, vectorised (df =
    k_xyz + k_z - k_xz - k_yz, the expected-cell rule over k_xyz cells, floor = chi2.ppf(quantile, df) / 2n clipped at 0, mean = df / 2n). ``applies`` is
    False where that branch would not return (the caller then runs the per-pair null)."""
    from mlframe.feature_selection.filters._analytic_mi_null import _HAVE_CHI2, _chi2, _min_expected_cell, analytic_null_enabled
    from mlframe.feature_selection.filters._fe_cmi_redundancy_null import _cmi_analytic_null_min_n

    k_xz = np.asarray(k_xz, dtype=np.int64)
    k_xyz = np.asarray(k_xyz, dtype=np.int64)
    df = k_xyz + int(k_z) - k_xz - int(k_yz)
    nf = float(max(1, n))
    cells = np.maximum(1, k_xyz)
    applies = (df > 0) & (
        # Intentional float64: chi-square quantiles and cell counts are double precision
        (nf / cells.astype(np.float64)) >= _min_expected_cell()
    )  # Intentional float64: the chi-square quantile and the cell counts are double, as in the scalar gate
    if not (_HAVE_CHI2 and analytic_null_enabled() and n >= _cmi_analytic_null_min_n()):
        applies[:] = False
    floor = np.zeros(df.shape, dtype=np.float64)  # Intentional float64: null statistic
    mean = np.zeros(df.shape, dtype=np.float64)  # Intentional float64: null statistic
    if applies.any():
        d = df[applies]
        floor[applies] = np.maximum(
            # Intentional float64: chi-square quantiles and cell counts are double precision
            np.asarray(_chi2.ppf(float(_CMI_QUANTILE), d), dtype=np.float64) / (2.0 * nf), 0.0
        )  # Intentional float64: the chi-square quantile and the cell counts are double, as in the scalar gate
        mean[applies] = d / (2.0 * nf)
    return floor, mean, applies


def _block_verdicts(
    data_dev: Any, data_host: np.ndarray, cols: list, y: np.ndarray, z_col: int, z: Any, seeds: list
) -> "tuple[np.ndarray, np.ndarray, np.ndarray]":
    """``(cmi, floor, null_mean)`` of the candidate columns ``cols`` given the support column ``z_col``: one batched CMI on the device-resident codes, the
    analytic null of the whole block, the per-pair null only where the analytic one does not apply. ``z`` is the support column ``z_col`` as a contiguous int64 device array, built once per group by :func:`_support_column` (it does not change between the blocks of a group). ``data_host`` is the same (strided) code matrix as ``data_dev``: the
    columns the per-pair null needs are read from it, not copied back from the device (the same column was fetched once per block that met it)."""
    from mlframe.feature_selection.filters._fe_batched_mi import batched_cmi_gpu
    from mlframe.feature_selection.filters._fe_cmi_redundancy_gate import _conditional_perm_null

    x = data_dev[:, cols]
    cmi, k_z, k_xz, k_yz, k_xyz = batched_cmi_gpu(
        x, y, z, return_cards=True
    )  # x is a fancy-indexed gather, already C-contiguous (checked for int8/16/32); no second copy
    floor, mean, applies = _block_analytic_nulls(int(y.shape[0]), k_z, k_xz, k_yz, k_xyz, _CMI_QUANTILE)
    if not applies.all():
        z_h = np.ascontiguousarray(data_host[:, z_col], dtype=np.int64)
        for j in np.flatnonzero(~applies):
            x_j = np.ascontiguousarray(data_host[:, cols[int(j)]], dtype=np.int64)
            floor[j], mean[j] = _conditional_perm_null(x_j, y, z_h, seed=seeds[j], precomp_cards=(int(k_z), int(k_xz[j]), int(k_yz), int(k_xyz[j])))
    return np.asarray(cmi, dtype=np.float64), floor, mean  # Intentional float64: statistic vectors


def _column_bounds_on() -> bool:
    """Whether the code bounds of the blocks come from per-column min / max of the columns they use (default) or from a min and a max per block (``MLFRAME_PAIR_BOUNDS_PER_COLUMN=0``)."""
    import os

    return os.environ.get("MLFRAME_PAIR_BOUNDS_PER_COLUMN", "1").strip().lower() not in ("0", "false", "off", "no")


def _verdicts_for_blocks(data_dev: Any, data_host: np.ndarray, y: np.ndarray, blocks: list) -> list:
    """``[(cmi, floor, null_mean), ...]`` for ``blocks = [(support column, candidate columns, seeds), ...]``: the CMI and the cardinalities of EVERY block in one device workload and one read
    (``batched_cmi_groups_gpu``), then the analytic null of each block and the per-pair null only where it does not apply, as :func:`_block_verdicts` does for one block. The code bounds of
    all the blocks are read once; a negative code (never produced by the binners) sends every block through :func:`_block_verdicts`."""
    import cupy as cp

    from mlframe.feature_selection.filters._fe_batched_cmi_groups import batched_cmi_groups_gpu
    from mlframe.feature_selection.filters._fe_cmi_redundancy_gate import _conditional_perm_null

    supports: dict = {}
    for z_col, _cols, _seeds in blocks:
        if z_col not in supports:
            supports[z_col] = _support_column(data_dev, z_col)
    joined = data_dev[:, [int(c) for _z, cols, _s in blocks for c in cols]]  # one gather of every block's columns side by side: the blocks are column slices of it
    mats, at = [], 0
    for _z, cols, _s in blocks:
        mats.append(joined[:, at : at + len(cols)])
        at += len(cols)
    keys = list(supports)
    nb, nk = len(mats), len(keys)
    if _column_bounds_on():
        # the bounds of every block and support from the per-column min and max of the columns they use: one gather and two reductions, where a min and a max per block and per
        # support were 2 * (blocks + supports) reductions (a block's bound is the bound of its columns' bounds, the same integers)
        union = sorted({int(c) for _z, cols, _s in blocks for c in cols} | {int(k) for k in keys})
        pos = {c: i for i, c in enumerate(union)}
        lo_hi = _union_bounds(cp, data_dev, union)
        lo, hi = lo_hi[0], lo_hi[1]
        bounds = np.array(
            [lo[[pos[int(c)] for c in cols]].min() for _z, cols, _s in blocks]
            + [hi[[pos[int(c)] for c in cols]].max() for _z, cols, _s in blocks]
            + [lo[pos[int(k)]] for k in keys]
            + [hi[pos[int(k)]] for k in keys],
            dtype=np.int64,
        )
    else:
        bounds = cp.asnumpy(
            cp.stack([m.min() for m in mats] + [m.max() for m in mats] + [supports[k].min() for k in keys] + [supports[k].max() for k in keys]).astype(cp.int64)
        )
    if int(bounds[:nb].min()) < 0 or int(bounds[2 * nb : 2 * nb + nk].min()) < 0:
        return [_block_verdicts(data_dev, data_host, cols, y, z_col, supports[z_col], seeds) for z_col, cols, seeds in blocks]
    kx, ky = int(bounds[nb : 2 * nb].max()) + 1, int(y.max()) + 1
    kz_of = {k: int(bounds[2 * nb + nk + i]) + 1 for i, k in enumerate(keys)}
    cards = batched_cmi_groups_gpu([(mats[i], supports[blocks[i][0]], kz_of[blocks[i][0]]) for i in range(nb)], y, kx, ky, return_cards=True, joined=joined)
    out = []
    for (z_col, cols, seeds), (cmi, k_z, k_xz, k_yz, k_xyz) in zip(blocks, cards):
        floor, mean, applies = _block_analytic_nulls(int(y.shape[0]), k_z, k_xz, k_yz, k_xyz, _CMI_QUANTILE)
        if not applies.all():
            z_h = np.ascontiguousarray(data_host[:, z_col], dtype=np.int64)
            for j in np.flatnonzero(~applies):
                x_j = np.ascontiguousarray(data_host[:, cols[int(j)]], dtype=np.int64)
                floor[j], mean[j] = _conditional_perm_null(x_j, y, z_h, seed=seeds[j], precomp_cards=(int(k_z), int(k_xz[j]), int(k_yz), int(k_xyz[j])))
        out.append((np.asarray(cmi, dtype=np.float64), floor, mean))  # Intentional float64: statistic vectors
    return out


def _union_bounds(cp: Any, data_dev: Any, union: list) -> np.ndarray:
    """``(2, len(union))`` int64 min and max of the columns ``union`` of the resident codes: read in place by one ``column_bounds`` launch, or (a matrix that kernel does not
    take) a gather, a min, a max and a stack."""
    from .._column_bounds_gpu import column_bounds

    if isinstance(data_dev, _ResidentColumns):
        got = column_bounds(cp, data_dev.dev, [data_dev.position[c] for c in union])
    else:
        got = column_bounds(cp, data_dev, union)
    if got is not None:
        return got
    sub = data_dev[:, union]
    return np.asarray(cp.asnumpy(cp.stack([sub.min(axis=0), sub.max(axis=0)]))).astype(np.int64)


def _support_column(data_dev: Any, col: int) -> Any:
    """Column ``col`` of the resident code matrix as a contiguous int64 device array: the conditioning support of every block of one group."""
    import cupy as cp

    return data_dev[:, col].astype(cp.int64)  # one strided cast-copy gives the contiguous int64 column (a contiguous copy and then the cast were two launches)


class _ResidentColumns:
    """The device code matrix of the columns a pass reads, addressed by their column numbers in the full matrix: ``view[:, cols]`` (a list) and ``view[:, col]`` (an int) gather from the uploaded columns."""

    def __init__(self, dev: Any, position: "dict[int, int]") -> None:
        self.dev = dev
        self.position = position

    def __getitem__(self, key: Any) -> Any:
        """``dev[:, positions]`` of the full-matrix column number(s) in ``key[1]``."""
        _rows, cols = key
        if isinstance(cols, (int, np.integer)):
            return self.dev[:, self.position[int(cols)]]
        return self.dev[:, [self.position[int(c)] for c in cols]]


def _resident_codes(data: np.ndarray, stride: int, columns: "Sequence[int] | None" = None) -> Any:
    """The (strided) code matrix uploaded once in its own narrow dtype: the blocks gather their columns on the device. With ``columns`` only those columns go up (the pass reads the anchors and candidates of its
    blocks, a fraction of the matrix) and the result is addressed by the full-matrix column numbers."""
    from .._fe_resident_operands import resident_if_room

    if columns is None:
        return resident_if_room(np.ascontiguousarray(data[::stride]), "pair_admission_codes")
    cols = sorted({int(c) for c in columns})
    from .._fe_resident_operands import can_keep_resident

    whole = data if stride == 1 else np.ascontiguousarray(data[::stride])
    if data.dtype == np.int8 and can_keep_resident(whole):
        # the whole byte matrix stays resident (the feature-major pair-MI kernel reads the same bytes); the columns of this pass are gathered from it on the device
        import cupy as cp

        return _ResidentColumns(cp.ascontiguousarray(resident_if_room(whole, "pair_codes")[:, cols]), {c: i for i, c in enumerate(cols)})
    return _ResidentColumns(resident_if_room(np.ascontiguousarray(data[::stride][:, cols]), "pair_admission_codes"), {c: i for i, c in enumerate(cols)})


@fe_timed("stage:pair_perm_null_admissions")
def batched_perm_null_admissions(self: Any, gate_cache: dict, cached_MIs: dict, data: np.ndarray, classes_y: np.ndarray) -> dict:
    """``{pair: admitted}`` for every pair of ``gate_cache`` that fails prevalence and clears the max-T floor, in the analytic-null regime; ``{}`` when the
    admission is disabled, the regime does not apply or the device path fails (the per-pair path then decides every pair)."""
    if not bool(getattr(self, "fe_pair_perm_null_admission_enable", False)):
        return {}
    from mlframe.feature_selection.filters._fe_cmi_redundancy_null import _cmi_analytic_null_min_n

    n_rows = int(data.shape[0])
    stride = 1
    cap = env_int("MLFRAME_PAIR_NULL_MAX_ROWS", 250000, minimum=0)
    if cap > 0 and n_rows > cap and n_rows // cap > 1:
        stride = n_rows // cap  # the same strided subsample the per-pair path takes
    if len(range(0, n_rows, stride)) < _cmi_analytic_null_min_n():
        return {}
    groups: dict = {}
    for pair, state in gate_cache.items():
        passes_prevalence, passes_maxt = state[0], state[1]
        if passes_prevalence or not passes_maxt:
            continue
        ia, ib = int(pair[0]), int(pair[1])
        anchor, cand = (ia, ib) if cached_MIs[(ia,)] >= cached_MIs[(ib,)] else (ib, ia)
        groups.setdefault(anchor, []).append((pair, cand))
    if not groups:
        return {}
    try:
        return _score_groups(self, groups, cached_MIs, data, classes_y, stride)
    except Exception as exc:
        log_throttle(logger, "_pair_admission_batch.except_107", logging.INFO, "batched pair admission failed (%s); the pairs are scored one by one", exc)
        return {}


_CHUNK_CELL_BYTES = 192 << 20  # the gathered candidate codes of one chunk of blocks stay under this many bytes; bench-attempt-rejected (2026-12-09): 768 MB chunks (11 calls instead of 52) cost 2.8 s against 1.2 s at 100000 x 500


def _verdicts_in_chunks(data_dev: Any, data_host: np.ndarray, y: np.ndarray, blocks: list) -> list:
    """:func:`_verdicts_for_blocks` over chunks of blocks whose gathered codes fit :data:`_CHUNK_CELL_BYTES`; a chunk the card cannot hold is scored in two halves (the pool released first), so a wide frame no longer
    sends every pair of the pass through the one-by-one path (1000 columns: one workload of every block ran out of memory and 10993 pairs were scored serially, 79 s).
    """
    import cupy as cp

    per_block = int(y.shape[0]) * 64 * 8
    step = max(1, _CHUNK_CELL_BYTES // max(1, per_block))
    out: list = []

    def run(chunk: list) -> None:
        """Score ``chunk``; on a device out-of-memory error split it in two and retry each half."""
        try:
            out.extend(_verdicts_for_blocks(data_dev, data_host, y, chunk))
        except cp.cuda.memory.OutOfMemoryError:
            if len(chunk) == 1:
                raise
            cp.get_default_memory_pool().free_all_blocks()
            mid = len(chunk) // 2
            run(chunk[:mid])
            run(chunk[mid:])

    for c0 in range(0, len(blocks), step):
        run(blocks[c0 : c0 + step])
    return out


def _score_groups(self: Any, groups: dict, cached_MIs: dict, data: np.ndarray, classes_y: np.ndarray, stride: int) -> dict:
    """The verdicts of every anchor group, one batched CMI per block of candidates."""
    y = np.ascontiguousarray(np.asarray(classes_y, dtype=np.int64)[::stride])
    excess_frac = float(getattr(self, "fe_pair_perm_null_excess_frac", 0.05))
    seed0 = int(getattr(self, "random_seed", 0) or 0)
    data_dev = _resident_codes(data, stride, [anchor for anchor in groups] + [cand for members in groups.values() for _pair, cand in members])
    data_host = data[::stride]
    out: dict = {}
    blocks, meta = [], []
    for anchor, members in groups.items():
        anchor_mi = float(cached_MIs[(anchor,)])
        for b0 in range(0, len(members), _BLOCK_COLUMNS):
            block = members[b0 : b0 + _BLOCK_COLUMNS]
            blocks.append((int(anchor), [c for _, c in block], [seed0 + 7919 * int(pair[0]) + int(pair[1]) for pair, _ in block]))
            meta.append((anchor_mi, block))
    for (anchor_mi, block), (cmi, floor, mean) in zip(meta, _verdicts_in_chunks(data_dev, data_host, y, blocks)):
        for j, (pair, _cand) in enumerate(block):
            obs = float(cmi[j])
            out[pair] = bool(obs > floor[j] and (obs - mean[j]) >= excess_frac * max(anchor_mi, 1e-9))
    return out


@fe_timed("stage:pair_asym_relax")
def _asymmetric_groups(pairs: list, synergy_added_idx: Any) -> "dict[int, list[tuple]]":
    """``{partner: [(pair, boot), ...]}`` of the pairs with exactly one bootstrap-added operand (``boot``), the partners in the order they first appear and each partner's pairs in their order.

    The flags of both operands are read from a lookup table over the flattened pair array, so Python touches only the asymmetric pairs: the per-pair loop with two set lookups per pair was 0.36 s
    for 259000 pairs, about a tenth of them asymmetric. Operands that are not non-negative integers keep the per-pair loop."""
    out: "dict[int, list[tuple]]" = {}
    if not pairs:
        return out
    syn = [int(v) for v in synergy_added_idx]
    try:
        from ._step_pairs_prevalence import _pair_array_of

        arr = _pair_array_of(pairs)  # the eligible-pair filter's carried array, else one parse of the tuples
    except (TypeError, ValueError):
        arr = None
    if arr is None or arr.min() < 0 or min(syn) < 0:
        for pair in pairs:
            i0, i1 = pair[0], pair[1]
            b0, b1 = i0 in synergy_added_idx, i1 in synergy_added_idx
            if b0 != b1:
                boot, partner = (i0, i1) if b0 else (i1, i0)
                out.setdefault(int(partner), []).append((pair, int(boot)))
        return out
    lut = np.zeros(max(int(arr.max()), max(syn)) + 1, dtype=bool)
    lut[syn] = True
    first_is_boot = lut[arr[:, 0]]
    asym = np.flatnonzero(first_is_boot != lut[arr[:, 1]])
    if asym.size == 0:
        return out
    fb = first_is_boot[asym]
    boots = np.where(fb, arr[asym, 0], arr[asym, 1]).tolist()
    partners = np.where(fb, arr[asym, 1], arr[asym, 0]).tolist()
    for pos, boot, partner in zip(asym.tolist(), boots, partners):
        members = out.get(partner)
        if members is None:
            members = out[partner] = []
        members.append((pairs[pos], boot))
    return out


def batched_asymmetric_relax_verdicts(self: Any, pairs: list, synergy_added_idx: Any, data: np.ndarray, classes_y: np.ndarray) -> dict:
    """``{pair: relaxed}`` for the asymmetric synergy pairs of ``pairs`` (exactly one bootstrap-added operand): the relaxation of
    ``_resolve_pair_prevalence_gate`` holds when ``CMI(boot; y | partner)`` clears its conditional null by at least the null floor. Grouped by partner,
    one batched CMI per block; analytic-null regime only, ``{}`` otherwise (the gate then scores each pair itself)."""
    if not synergy_added_idx:
        return {}
    from mlframe.feature_selection.filters._fe_cmi_redundancy_null import _cmi_analytic_null_min_n

    n_rows = int(data.shape[0])
    stride = 1
    cap = env_int("MLFRAME_PAIR_NULL_MAX_ROWS", 250000, minimum=0)
    if cap > 0 and n_rows > cap and n_rows // cap > 1:
        stride = n_rows // cap
    if len(range(0, n_rows, stride)) < _cmi_analytic_null_min_n():
        return {}
    groups = _asymmetric_groups(pairs, synergy_added_idx)
    if not groups:
        return {}
    try:
        y = np.ascontiguousarray(np.asarray(classes_y, dtype=np.int64)[::stride])
        seed0 = int(getattr(self, "random_seed", 0) or 0)
        data_dev = _resident_codes(data, stride, [partner for partner in groups] + [boot for members in groups.values() for _pair, boot in members])
        data_host = data[::stride]
        out: dict = {}
        blocks, meta = [], []
        for partner, members in groups.items():
            for b0_ in range(0, len(members), _BLOCK_COLUMNS):
                block = members[b0_ : b0_ + _BLOCK_COLUMNS]
                blocks.append((int(partner), [b for _, b in block], [seed0 + 6271 * boot + partner for _, boot in block]))
                meta.append(block)
        for block, (cmi, floor, mean) in zip(meta, _verdicts_in_chunks(data_dev, data_host, y, blocks)):
            for j, (pair, _boot) in enumerate(block):
                obs = float(cmi[j])
                out[pair] = bool(obs > floor[j] and (obs - mean[j]) >= floor[j])
        return out
    except Exception as exc:
        log_throttle(
            logger,
            "_pair_admission_batch.except_172",
            logging.INFO,
            "batched asymmetric-synergy relaxation failed (%s); the gate scores the pairs one by one",
            exc,
        )
        return {}


__all__ = ["batched_asymmetric_relax_verdicts", "batched_perm_null_admissions"]
