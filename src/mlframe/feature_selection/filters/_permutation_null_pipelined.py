"""The order-1 maxT floor's resident bit-set null in candidate blocks, the host building a block's scaled codes while the device scores the previous one.

:func:`_permutation_null.pooled_permutation_null_gain_floor` built the scaled codes of the whole pool on the host and only then started the device null: at 100000 x 10000
the 2800-candidate pool spent 0.53 s on the host gather and 0.69 s waiting on the device, one after the other. A shuffle's maximum over the pool is the maximum of its
maxima over candidate blocks, and each candidate's corrected MI is computed from its own codes alone, so the blocked maxima equal the whole-pool ones exactly.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np

from mlframe.utils.log_throttle import log_throttle

logger = logging.getLogger("mlframe.feature_selection.filters.mrmr")

# Candidates per block: eight 64-candidate tiles keep the parallel host gather busy on every core; more blocks expose less of the first block's gather.
_MIN_BLOCK = 512
_BLOCKS = 4


def _keep(candidate_indices: Any, factors_nbins: np.ndarray, y_idx: int) -> list:
    """The scorable candidates in pool order, as :func:`_permutation_null._order1_candidate_stats_flat` keeps them (not the target, at least two bins)."""
    return [int(c) for c in candidate_indices if int(c) != y_idx and int(factors_nbins[int(c)]) >= 2]


def pipelined_order1_floor_maxes(
    factors_data: np.ndarray,
    factors_nbins: np.ndarray,
    candidate_indices: Any,
    y_idx: int,
    nbins_y: int,
    inv_n: float,
    n: int,
    ky_eff: int,
    cardinality_bias_correction: bool,
    codes_dtype: Any,
    nperm: int,
    y_codes: np.ndarray,
    fdr_dt: Any,
    random_seed: Any,
) -> Optional[np.ndarray]:
    """The ``(nperm,)`` per-shuffle maxima of the corrected marginal MI over the pool, or ``None`` when the pipelined resident bit-set path does not run (fewer than
    two candidates, the resident null or its bit-set backend not chosen, no room for a block, a device fault): the caller then takes its whole-pool path.

    The values equal :func:`_permutation_null._resident_floor_maxes` on the whole pool: the same shuffles, codes and per-candidate MI, maxima taken over blocks.
    A code outside its column's bins raises ``ValueError`` as the whole-pool path does."""
    keep = _keep(candidate_indices, factors_nbins, y_idx)
    ncand = len(keep)
    if ncand < 2 or n < 1 or nperm < 1 or ncand < 2 * _MIN_BLOCK:
        return None
    try:
        from ._gpu_policy import gpu_globally_disabled
        from ._permutation_null_resident import order1_maxt_gpu_circuit_breaker_tripped
        from ._permutation_null_resident_ktc import permnull_use_resident

        if not permnull_use_resident(n, ncand, nperm) or gpu_globally_disabled() or order1_maxt_gpu_circuit_breaker_tripped():
            return None
        import cupy as cp

        from ._permutation_null_bits import floor_bits_applies

        nbs = np.asarray([int(factors_nbins[c]) for c in keep], dtype=np.int64)
        if not floor_bits_applies(cp, int(nbs.max()), int(nbins_y), n):
            return None
    except ImportError:  # no cupy: the whole-pool path decides
        return None
    except Exception as exc:
        log_throttle(logger, "permnull_order1.pipelined_check", logging.WARNING, "blocked order-1 maxT floor availability check failed (%s); the whole-pool path decides", exc)
        return None

    from ._fe_gpu_vram import fe_gpu_has_vram_cushion
    from ._permutation_null import _device_target_shuffles, _generate_target_shuffles, _order1_candidate_stats_flat
    from ._numba_utils_shuffle import null_rng

    block = max(_MIN_BLOCK, -(-ncand // _BLOCKS))
    item = np.dtype(codes_dtype).itemsize  # already the narrowest type that holds every scaled code (_scaled_codes_dtype), as the resident upload narrows
    # twice a block's codes (the upload and the kernel's bit sets of about the same size) and the shuffles, as the whole-pool admission counts them
    if not fe_gpu_has_vram_cushion(2 * (block * n * item + nperm * n), sizing=True):
        return None
    y_perms_dev = _device_target_shuffles(y_codes, n, nperm, fdr_dt, random_seed)
    y_perms = None if y_perms_dev is not None else _generate_target_shuffles(y_codes, nperm, fdr_dt, null_rng(random_seed), random_seed=random_seed)
    try:
        from ._permutation_null_bits import pooled_gain_floor_perms_bits
        from ._permutation_null_resident import _narrow_codes

        d_y = _narrow_codes(y_perms_dev if y_perms_dev is not None else cp.asarray(_narrow_codes(y_perms, int(nbins_y))), int(nbins_y))
        best = None
        for b0 in range(0, ncand, block):
            cols = np.asarray(keep[b0 : b0 + block], dtype=np.int64)
            # host work of this block overlaps the device's previous block: the launches below return before their kernels finish
            scaled, joint_card, _h_x, mm_bias = _order1_candidate_stats_flat(
                factors_data, factors_nbins, cols, y_idx, nbins_y, inv_n, n, ky_eff, cardinality_bias_correction, codes_dtype
            )
            jc = np.asarray(joint_card, dtype=np.int64)
            d_scaled = cp.asarray(_narrow_codes(scaled, int(jc.max())))
            part = pooled_gain_floor_perms_bits(cp, d_scaled, len(cols), n, jc // int(nbins_y), int(nbins_y), mm_bias, d_y)
            best = part if best is None else cp.maximum(best, part)
            del scaled, d_scaled
        return np.asarray(cp.asnumpy(best))
    except ValueError:
        raise
    except Exception as exc:
        from ._oom_retry import is_device_oom, release_after_oom

        if is_device_oom(exc):
            release_after_oom()
            log_throttle(logger, "permnull_order1.pipelined_oom", logging.WARNING, "order-1 maxT floor in blocks: the card ran short (%s); the whole-pool path runs", exc)
            return None
        logger.warning("MRMR: the blocked resident order-1 maxT floor faulted; tripping the GPU circuit breaker and using the CPU floor.", exc_info=True)
        try:
            from ._permutation_null_resident import trip_order1_maxt_gpu_circuit_breaker

            trip_order1_maxt_gpu_circuit_breaker()
        except Exception as _trip_exc:
            logger.debug("mrmr: tripping the order-1 maxT GPU circuit breaker itself failed: %r", _trip_exc, exc_info=True)
        return None
