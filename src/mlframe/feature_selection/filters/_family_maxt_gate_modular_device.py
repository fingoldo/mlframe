"""Family gate of the modular candidate pool run end to end on the device: the codes are generated, quantile-coded, packed into bin bit sets and scored without a host copy.

The gate-first modular scan tests every ``mod`` / ``sin`` / ``cos`` candidate of every (source column, period) against the family-wise permutation test. A family too large for the host stack was
streamed: its code blocks were generated on the device, copied to the host, stacked there, and the column bit sets built by the host were uploaded again for each group of each permutation block
(1.8 GB down and about 1.6 GB up in a 100000 x 1000 fit, and the host bit-set build between). Here the same groups are produced by the device coder, packed by the device pack kernel and counted
by the popcount null kernel of :class:`._family_maxt_gate_device._FamilyOnDevice`; only the observed MI, the occupied-level counts and the null maxima of each permutation block, all small vectors,
cross the bus.

The decisions are those of ``_family_maxt_stream.family_pass_columns_streamed``: every candidate is its own batch, the analytic triage runs on the observed MI and the occupied levels, the exact test
on what it leaves undecided, and every group is scored against the same permutation draw (the generator is rewound to the start of the draw for each group). A family whose bit sets fit the card in one
group keeps them between the permutation blocks; a larger one regenerates its groups for each block, as the host stream regenerates its codes.

``family_flags_modular_device`` returns ``None`` whenever the device path does not apply or fails, and the caller then runs the host stream.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

import numpy as np

from mlframe.utils.log_throttle import log_throttle
from ._oom_retry import oom_resilient, reraise_oom

logger = logging.getLogger(__name__)


class _Groups:
    """The device groups of one family: generated once for the observed pass, kept when there is a single group, regenerated on each ``null_max`` call otherwise."""

    def __init__(self, cp: Any, make_blocks: Any, y_codes: np.ndarray, n_y: int, n_bins: int, n: int) -> None:
        from ._batch_mi_noise_gate_bits import _BUDGET_CAP_BYTES
        from ._fe_gpu_vram import pool_room_bytes

        self.cp, self.make_blocks, self.y, self.n_y, self.n = cp, make_blocks, y_codes, int(n_y), int(n)
        words = (int(n) + 63) // 64
        # what one candidate costs while its group is built: its int8 codes in the group matrix (a byte a row, again for the single-group kernels' own view) and its bit sets; the group takes a third of what the
        # pool can still hand out (a stage's private pool has a limit of its own), at most what a ``_FamilyOnDevice`` accepts
        per_column = 2 * int(n) + max(1, int(n_bins)) * words * 8
        self.group_columns = max(1, int(min(_BUDGET_CAP_BYTES // 2, pool_room_bytes(cp) // 3) // per_column))
        self.kept: "Optional[list]" = None

    def _family(self, codes_nk: Any) -> Any:
        """The :class:`_FamilyOnDevice` of one group's ``(n, K)`` codes. The pool's cached blocks (of the sizes of the earlier groups, which the next ones do not reuse) count against its limit, so they are given
        back first, and once more when the allocation still fails."""
        from ._family_maxt_gate_device import _FamilyOnDevice
        from ._fe_gpu_vram import current_memory_pool

        pool = current_memory_pool(self.cp)
        pool.free_all_blocks()
        try:
            return _FamilyOnDevice(self.cp, [codes_nk], self.y, self.n_y)
        except self.cp.cuda.memory.OutOfMemoryError:
            pool.free_all_blocks()
            return _FamilyOnDevice(self.cp, [codes_nk], self.y, self.n_y)

    def generate(self) -> Any:
        """Yield one :class:`_FamilyOnDevice` per group of at most ``group_columns`` candidates, each built from freshly generated codes. A block of codes is written transposed straight into the group's
        ``(n, columns)`` matrix (the layout the pack kernel reads), so no concatenated or sliced copy of it is made."""
        cp = self.cp
        buf: Any = None
        fill = 0
        for codes, _nx in self.make_blocks():
            off = 0
            kb = int(codes.shape[0])
            while off < kb:
                if buf is None:
                    buf = cp.empty((self.n, self.group_columns), dtype=codes.dtype)
                    fill = 0
                take = min(kb - off, self.group_columns - fill)
                buf[:, fill : fill + take] = codes[off : off + take].T
                fill += take
                off += take
                if fill == self.group_columns:
                    full, buf = buf, None
                    yield self._family(full)
                    del full
            del codes
        if buf is not None and fill:
            last = buf if fill == self.group_columns else cp.ascontiguousarray(buf[:, :fill])
            buf = None
            yield self._family(last)

    def families(self) -> Any:
        """The groups for one pass: the kept ones, or freshly generated."""
        if self.kept is not None:
            yield from self.kept
        else:
            yield from self.generate()


@oom_resilient
def family_flags_modular_device(
    X: Any, y: Any, src_cols: Sequence[str], periods: Sequence[float], n_bins: int, seed: int, n_candidates: int, alpha: float = 0.01
) -> "Optional[np.ndarray]":
    """Pass flag of every modular candidate of ``src_cols`` x ``periods`` (candidate order of ``modular_candidate_block``) under the family-wise permutation test, computed on the device; ``None`` when
    the device path does not apply, the candidate count is not ``n_candidates``, or anything fails (the host stream then decides)."""
    from ._family_maxt_gate_device import _NotApplicableError

    try:
        import cupy as cp

        from ._analytic_mi_null import analytic_null_enabled
        from ._batch_mi_noise_gate_bits import MAX_BINS
        from ._family_maxt_cuda_bits import null_kernel_applies
        from ._family_maxt_gate import FAMILY_MAXT_PERMUTATIONS, _analytic_triage_core, _permutation_pass_flags_with, check_label_rows
        from ._modular_codes_gpu import modular_family_code_blocks_device
        from ._y_encoding import encode_y_for_classif_mi

        n = len(X)
        make_blocks = lambda: modular_family_code_blocks_device(X, src_cols, periods, int(n_bins), family_elements=int(n_candidates) * n)  # noqa: E731
        probe = make_blocks()
        if probe is None or not 1 <= int(n_bins) <= MAX_BINS:
            return None
        probe.close()
        _, y_codes = np.unique(encode_y_for_classif_mi(np.asarray(y).ravel()), return_inverse=True)
        y_codes = np.ascontiguousarray(y_codes.astype(np.int64).ravel())
        n_y = int(y_codes.max()) + 1
        check_label_rows(n, y_codes)
        if not null_kernel_applies(cp, n_y, (n + 63) // 64):
            return None
        groups = _Groups(cp, make_blocks, y_codes, n_y, int(n_bins), n)
        observed = np.empty(int(n_candidates), dtype=np.float64)  # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties
        occupied = np.empty(int(n_candidates), dtype=np.int64)
        kept: list = []
        multi = False
        at = 0
        for fam in groups.generate():
            k = int(fam.k_total)
            if at + k > int(n_candidates):
                return None
            observed[at : at + k] = fam.observed()
            occupied[at : at + k] = fam.nx_occ
            at += k
            if not multi:
                kept.append(fam)
                if len(kept) > 1:  # more than one group: none is held, each is regenerated for every permutation block
                    multi, kept = True, []
        if at != int(n_candidates):
            return None
        groups.kept = None if multi else kept

        def null_max(m: int, rng: np.random.Generator) -> np.ndarray:
            """The next ``m`` null maxima over the whole family: each group scored against the same permutation draw (the generator is rewound to the start of the draw for each)."""
            out = np.zeros(int(m), dtype=np.float64)  # Intentional float64: statistic vector (null max), exact permutation ties
            state = rng.bit_generator.state
            for fam in groups.families():
                replay = np.random.default_rng()  # rng-entropy-ok: the bit-generator state is overwritten with the caller's state on the next line
                replay.bit_generator.state = state
                out = np.maximum(out, fam.null_max(int(m), replay))
                rng.bit_generator.state = replay.bit_generator.state
                del fam
            return out

        starts = np.arange(int(n_candidates) + 1)
        flags = np.zeros(int(n_candidates), dtype=np.bool_)
        status = _analytic_triage_core(n, occupied, y_codes, n_y, observed, starts, alpha, None) if (analytic_null_enabled() and n > 0) else None
        if status is None:
            flags[:] = _permutation_pass_flags_with(null_max, observed, alpha, FAMILY_MAXT_PERMUTATIONS, seed)
            return flags
        flags[status > 0] = True
        gray = status == 0
        if gray.any():
            flags[gray] = _permutation_pass_flags_with(null_max, observed[gray], alpha, FAMILY_MAXT_PERMUTATIONS, seed)
        return flags
    except _NotApplicableError as exc:
        log_throttle(logger, "family_modular_device.not_applicable", logging.WARNING, "device modular family gate does not apply (%s); the host stream runs", exc)
        return None
    except Exception as exc:  # any device failure: the host stream gives the decisions
        reraise_oom(exc)
        log_throttle(logger, "family_modular_device.failed", logging.WARNING, "device modular family gate failed (%s: %s); the host stream runs", type(exc).__name__, exc)
        return None


__all__ = ["family_flags_modular_device"]
