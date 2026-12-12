"""External validation of FE pair candidates (step 2 of ``_pairs_emit._emit_pair_features``).

For every surviving pair config the candidates are rebuilt against the external validation factors, discretised and scored in batches
(chunked by the RAM budget), and the best validation MI per config is recorded; the pair's candidates then go through the family-wise gate.
Carved out of ``_pairs_emit`` (module size limit); the parent re-exports both names.
"""

from __future__ import annotations
from .._gpu_resident_operand_build import operand_column

from typing import Any, Sequence, cast
import logging
import threading

import numpy as np

from mlframe.utils.env_flags import env_int
from .._cache_release import register_cache_releaser
from ._pairs_code_bins import code_table_bins
from mlframe.utils.log_throttle import log_throttle
from mlframe.utils.array_shape import length_of

logger = logging.getLogger(__name__)

# The external-validation MI only breaks ties between leaders of exactly equal primary MI, but the exact family test over every validation
# candidate of a pair needs all of their codes at once and a permutation pass over all of them: 118 tied configurations x 252 external factors
# x 6 operations at 30000 rows is 5.4e9 code cells, more than a host holds even as int8. A family above this many million cells is decided by
# the null-MI table floor alone (see ``_pairs_emit._apply_pair_family_floor``); the exact test stays for every family that fits.
# TODO(KTC): a measured crossover per machine; 400 million cells keeps the first 256-permutation block near 1e11 histogram updates.
_FAMILY_EXACT_MAX_CELLS = env_int("MLFRAME_PAIR_FAMILY_EXACT_MAX_MCELLS", 400, minimum=0) * 1_000_000


_PACKED_FACTORS: "tuple | None" = None  # (the factor arrays, the packed matrix) of the last call; the arrays are held so their identity stays valid
_PACKED_FACTORS_LOCK = threading.Lock()


def _packed_factor_matrix(factors: Sequence[np.ndarray], n_rows: int) -> np.ndarray:
    """``(n_rows, E)`` C-contiguous double matrix whose column ``e`` is ``factors[e]``.

    The factors of consecutive pairs are the same memoised arrays (24 calls of a 100000 x 100 fit used 5 distinct sets of 106, each set called back to back), so the last matrix is reused when every factor is the identical object. Filling goes through
    contiguous rows of the transpose and one copy: writing each factor as a column of the C-ordered matrix strides over every row (252 factors of 100000 rows: 264 ms against 144 ms)."""
    global _PACKED_FACTORS
    with _PACKED_FACTORS_LOCK:
        cached = _PACKED_FACTORS
    if cached is not None and cached[1].shape == (n_rows, len(factors)) and len(cached[0]) == len(factors) and all(a is b for a, b in zip(cached[0], factors)):
        return cast(np.ndarray, cached[1])
    # Intentional float64: ext-val parameter buffer keeps native float64 precision (see note at line 294)
    packed = np.empty((n_rows, len(factors)), dtype=np.float64)
    # the factors are copied in blocks of rows and transposed into the final matrix: the one-shot (k, n) staging matrix was a second copy of it (343 MB at 100000 x 429, the largest traced holder of the
    # 100000 x 1000 fit), and a block of ``_PACK_BLOCK`` factors keeps the writes contiguous per source row
    step = max(1, min(len(factors), _PACK_BLOCK_BYTES // max(1, 8 * n_rows)))
    for f0 in range(0, len(factors), step):
        f1 = min(len(factors), f0 + step)
        stage = np.empty((f1 - f0, n_rows), dtype=np.float64)  # Intentional float64: as the packed matrix
        for i in range(f0, f1):
            stage[i - f0] = factors[i]
        packed[:, f0:f1] = stage.T
    with _PACKED_FACTORS_LOCK:
        _PACKED_FACTORS = (tuple(factors), packed)
    return packed


_PACK_BLOCK_BYTES = 32 * 1024 * 1024  # staging block of the packed factor matrix


def _release_packed_factors() -> int:
    """Drop the cached packed matrix (registered for release under memory pressure); returns the bytes freed."""
    global _PACKED_FACTORS
    with _PACKED_FACTORS_LOCK:
        freed = int(_PACKED_FACTORS[1].nbytes) if _PACKED_FACTORS is not None else 0
        _PACKED_FACTORS = None
    return freed


register_cache_releaser(_release_packed_factors)


def _extval_host_buffer(param_a, _ev_param_bs, _ev_op_codes, _ev_bin_funcs, _ev_K, n_rows, _materialise_extval_njit):
    """Materialise the (n, K) double external-validation candidate buffer on the host (njit kernel if every op is coded, else numpy);
    returns ``(buffer, n_columns)``."""
    _ev_buf = np.empty((n_rows, _ev_K), dtype=np.float64)  # Intentional float64: ext-val buffer keeps numpy bin_func native float64 precision (see note at line 294)
    if _ev_op_codes is not None:
        if int(length_of(param_a)) != int(n_rows) or len(_ev_param_bs) * len(_ev_op_codes) != int(_ev_K):
            raise ValueError(
                f"external-validation kernel inputs disagree: param_a rows={length_of(param_a)} vs n_rows={n_rows}, "
                f"{len(_ev_param_bs)} factors x {len(_ev_op_codes)} ops vs K={_ev_K}"
            )
        # NJIT materialise: ALL (ext x op) candidate columns in one nogil
        # kernel (bit-identical to the numpy bin_funcs; see
        # ``_materialise_extval_njit``). Column order ext-outer/op-inner ==
        # the numpy ``for ext: for bin_func`` order, so the discretise +
        # MI + max reduction below is unchanged. ``param_a`` may be a
        # float32 buffer slice; the kernel upcasts per-element to float64.
        # bench-attempt-rejected (2026-06-07): "drop the _ev_pb_mat repack"
        # (Q7). The external-factor columns are DISTINCT memoised arrays
        # (_extval_raw_col per var) so they genuinely must be assembled into
        # a 2-D matrix for the njit kernel; there is no view to substitute.
        _ev_pb_mat = _packed_factor_matrix(_ev_param_bs, n_rows)
        _materialise_extval_njit(
            np.ascontiguousarray(param_a),
            _ev_pb_mat,
            _ev_op_codes,
            _ev_buf[:, :_ev_K],
        )
        _ev_col = _ev_K
    else:
        # NUMPY FALLBACK: a bin_func is not njit-coded (maximal-preset
        # special) -> materialise per-candidate with the exact numpy ufuncs.
        _ev_col = 0
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            for _pb_vals in _ev_param_bs:
                for valid_bin_func in _ev_bin_funcs:
                    _ev_buf[:, _ev_col] = valid_bin_func(param_a, _pb_vals)
                    _ev_col += 1
    return _ev_buf, _ev_col


_EXTVAL_MIN_BATCH_BYTES = 64 << 20  # a one-factor batch of double candidates up to this size is taken even when the free-RAM budget refuses


def _hstack_chunk_codes(chunks):
    """Column-wise concatenation of the code chunks of one batch: device-side for resident (lazy) chunks, so they are not copied back, ``np.hstack`` otherwise."""
    if all(hasattr(c, "dev") for c in chunks):
        import cupy as cp

        from mlframe.feature_selection.filters._lazy_host_codes import LazyHostCodes

        return LazyHostCodes(cp.concatenate([c.dev for c in chunks], axis=1), chunks[0].dtype)
    return np.hstack([np.asarray(c) for c in chunks])


def _score_scalar_param_pairs(
    param_a,
    _ev_param_bs,
    binary_transformations,
    _resolve_col,
    i,
    quantization_nbins,
    quantization_method,
    quantization_dtype,
    discretize_array,
    _family_exact,
    _else_cols,
    mi_direct,
    classes_y,
    classes_y_safe,
    freqs_y,
    fe_min_nonzero_confidence,
    fe_npermutations,
    best_valid_mi,
):
    """Score every binary transform of the first operand against every scalar second parameter; returns ``(best_valid_mi, param_a, k_seen_increment)``."""
    k_seen = 0
    if param_a is None:
        param_a = _resolve_col(i)
    for _pb_vals in _ev_param_bs:
        param_b = _pb_vals
        for valid_bin_func in binary_transformations.values():

            valid_vals = valid_bin_func(param_a, param_b)

            discretized_transformed_values = discretize_array(arr=valid_vals, n_bins=quantization_nbins, method=quantization_method, dtype=quantization_dtype)
            k_seen += 1
            if _family_exact:
                _else_cols.append(np.asarray(discretized_transformed_values).reshape(-1, 1))
            fe_mi, _fe_conf = mi_direct(
                discretized_transformed_values.reshape(-1, 1),
                x=np.array([0], dtype=np.int64),
                y=None,
                factors_nbins=np.array([code_table_bins(discretized_transformed_values, quantization_nbins)], dtype=np.int64),
                classes_y=classes_y,
                classes_y_safe=classes_y_safe,
                freqs_y=freqs_y,
                min_nonzero_confidence=fe_min_nonzero_confidence,
                npermutations=fe_npermutations,
            )

            if fe_mi > best_valid_mi:
                best_valid_mi = fe_mi
    return best_valid_mi, param_a, k_seen


def _emit_pair_features_step2_read_here_once(
    _ev_configs,
    final_transformed_vals,
    _this_chunk_deferred,
    _resolve_col,
    _config_by_i,
    st,
    transformed_vars,
    vars_transformations,
    binary_transformations,
    _ext_factors_sorted,
    fe_max_external_validation_factors,
    _rng_extval,
    _extval_raw_col,
    X,
    _can_hoist_shared_buffer,
    _n_workers,
    quantization_method,
    _narrow_code_dtype,
    quantization_nbins,
    quantization_dtype,
    _ev_op_codes,
    _materialise_extval_njit,
    discretize_2d_quantile_batch,
    _fe_use_parallel_kernels,
    serial_main_thread,
    _dispatch_batch_mi_with_noise_gate,
    classes_y,
    classes_y_safe,
    freqs_y,
    fe_npermutations,
    fe_min_nonzero_confidence,
    use_su_normalization,
    batch_mi_with_noise_gate,
    _fe_env_gate,
    discretize_array,
    mi_direct,
    valid_pairs_perf,
):
    """Step 2 of _emit_pair_features: lines starting at ``for transformations_pair, bin_func_name, i in (_ev_configs if len(_ev_``."""
    from mlframe.feature_selection.filters._gpu_strict_fe import fe_gpu_strict_resident_enabled as _ev_resident_enabled

    _pair_batches: list = []  # (config, host codes n x K) of every batch of this pair: one family for the family-wise gate below
    # Size of the family before building it: configurations x external factors x operations x rows. A family past the cell budget is never
    # held; each configuration only reports its best validation MI and the pair is gated by the table floor afterwards.
    _n_ext_est = len(_ext_factors_sorted)
    if fe_max_external_validation_factors:
        _n_ext_est = min(_n_ext_est, int(fe_max_external_validation_factors))
    _family_cells = len(_ev_configs) * _n_ext_est * len(binary_transformations) * len(X)
    _family_exact = _family_cells <= _FAMILY_EXACT_MAX_CELLS
    _k_seen = 0  # candidates scored over every configuration of this pair (the family size K of the table floor)
    # One validation-factor subset per PAIR: drawn per configuration, tied leaders were compared on different factor sets and the winner depended on how many
    # draws the configurations before it had consumed.
    _pair_ext_factors = _ext_factors_sorted
    _pair_ext_max = fe_max_external_validation_factors
    if fe_max_external_validation_factors and len(_ext_factors_sorted) > fe_max_external_validation_factors:
        _pair_ext_factors = _rng_extval.choice(_ext_factors_sorted, fe_max_external_validation_factors, replace=False)
        _pair_ext_max = 0
    for transformations_pair, bin_func_name, i in (_ev_configs if len(_ev_configs) > 1 else []):
        _pa_dev, param_a, best_valid_mi, config, _else_cols, _ev_param_bs, _pb_vals, _ev_can_batch, _ev_chunk = _emit_pair_features_step2_read_here_once_part2(
            final_transformed_vals, i, _this_chunk_deferred, _ev_resident_enabled, _resolve_col, _config_by_i, st, transformed_vars, vars_transformations,
            binary_transformations, transformations_pair, bin_func_name, _pair_ext_factors, _pair_ext_max, _rng_extval,
            _extval_raw_col, X, _can_hoist_shared_buffer, _n_workers,
        )
        if quantization_method == "quantile" and _ev_param_bs and _ev_can_batch:
            _ev_all_param_bs = _ev_param_bs
            _ev_chunk_codes: list = []
            _ev_all_scored = True
            # The chunk the host budget allows (``_ev_chunk``) sizes the HOST buffers; the resident device path builds its candidates on the card, so it takes the chunk its own VRAM allows (the whole
            # factor set when it fits): a 106-factor pair then costs one gate dispatch and one read instead of 9-18. A device refusal re-runs that slice in host-sized chunks.
            _ev_dev_chunk = _device_extval_chunk(len(X), len(_ev_all_param_bs), len(binary_transformations), _ev_op_codes, _ev_resident_enabled)
            _ev_step = max(int(_ev_chunk), int(_ev_dev_chunk))
            for _ev_c0 in range(0, len(_ev_all_param_bs), _ev_step):
                _ev_slice = _ev_all_param_bs[_ev_c0 : _ev_c0 + _ev_step]
                _ev_pieces = [(_ev_slice, _ev_step > int(_ev_chunk))]
                while _ev_pieces:
                    _ev_param_bs, _ev_dev_only = _ev_pieces.pop(0)
                    _ev_col, _ev_disc, param_a, _ev_mi = _emit_pair_features_step2_read_here_once_part1(
                        binary_transformations, _ev_param_bs, _narrow_code_dtype, quantization_nbins, quantization_dtype, _ev_op_codes, param_a, _pa_dev,
                        _resolve_col, i, X, _materialise_extval_njit, discretize_2d_quantile_batch, _fe_use_parallel_kernels, serial_main_thread, _family_exact,
                        _dispatch_batch_mi_with_noise_gate, classes_y, classes_y_safe, freqs_y, fe_npermutations, fe_min_nonzero_confidence, use_su_normalization,
                        batch_mi_with_noise_gate, _fe_env_gate, device_only=_ev_dev_only,
                    )
                    if _ev_dev_only and _ev_disc is None:
                        _ev_pieces[:0] = [(_ev_param_bs[h0 : h0 + int(_ev_chunk)], False) for h0 in range(0, len(_ev_param_bs), int(_ev_chunk))]
                        continue
                    if _ev_mi is None or not len(_ev_mi) or _ev_disc is None:
                        _ev_all_scored = False
                    if _ev_mi is not None and len(_ev_mi) and _ev_disc is not None:
                        _k_seen += int(_ev_col)
                    if _family_exact and _ev_mi is not None and len(_ev_mi) and _ev_disc is not None:
                        _host_codes = _ev_disc[:, : int(_ev_col)]
                        # resident codes stay lazy device views (the family gate scores them on the device); anything else is copied to the host as before
                        _ev_chunk_codes.append(_host_codes if hasattr(_host_codes, "dev") else (_host_codes.get() if hasattr(_host_codes, "get") else np.asarray(_host_codes)))
                    if _ev_mi is not None and len(_ev_mi):
                        best_valid_mi = max(best_valid_mi, float(np.max(_ev_mi)))
            _ev_param_bs = _ev_all_param_bs
            # The family gate needs every candidate of the pair; a chunk without scores leaves the pair out of it, as the one-batch path did.
            if _family_exact and _ev_chunk_codes and _ev_all_scored:
                _pair_batches.append((config, _ev_chunk_codes[0] if len(_ev_chunk_codes) == 1 else _hstack_chunk_codes(_ev_chunk_codes)))
        else:
            best_valid_mi, param_a, _k_inc = _score_scalar_param_pairs(
                param_a, _ev_param_bs, binary_transformations, _resolve_col, i, quantization_nbins, quantization_method, quantization_dtype,
                discretize_array, _family_exact, _else_cols, mi_direct, classes_y, classes_y_safe, freqs_y, fe_min_nonzero_confidence,
                fe_npermutations, best_valid_mi,
            )
            _k_seen += _k_inc

        if _else_cols:
            _pair_batches.append((config, np.hstack(_else_cols)))
        valid_pairs_perf[config] = best_valid_mi

    from ._pairs_emit import _apply_pair_family_floor, _apply_pair_family_gate

    if _family_exact:
        _apply_pair_family_gate(_pair_batches, valid_pairs_perf, classes_y, int(quantization_nbins))
    else:
        _apply_pair_family_floor(valid_pairs_perf, classes_y, int(quantization_nbins), len(X), _k_seen)


def _emit_pair_features_step2_read_here_once_part2(
    final_transformed_vals: Any, i: Any, _this_chunk_deferred: Any, _ev_resident_enabled: Any, _resolve_col: Any, _config_by_i: Any, st: Any,
    transformed_vars: Any, vars_transformations: Any, binary_transformations: Any, transformations_pair: Any, bin_func_name: Any, _ext_factors_sorted: Any,
    fe_max_external_validation_factors: Any, _rng_extval: Any, _extval_raw_col: Any, X: Any, _can_hoist_shared_buffer: Any, _n_workers: Any,
) -> tuple[Any, ...]:
    """Extracted block of ``_emit_pair_features_step2_read_here_once`` (part 2); returns the names the caller still uses."""
    _pb_vals: Any = None
    _pa_dev = None
    if final_transformed_vals is not None:
        param_a = final_transformed_vals[:, i]
    elif _this_chunk_deferred:
        # DEFERRED-float GPU path: re-materialise the survivor column on the GPU
        # (bit-identical to the buffer -> the external-validation MI is unchanged).
        # Under the strict-resident path the column stays on the device (the ext-val candidates are built from it there); the host copy is only
        # taken below if a host branch actually needs it.
        _pa_dev = getattr(_resolve_col, "device", lambda *_: None)(i) if _ev_resident_enabled() else None
        param_a = None if _pa_dev is not None else _resolve_col(i)
    else:
        # CRITICAL #2 recompute-fallback: rebuild the survivor column from its
        # (a_key, b_key, bin_func_name) metadata. transformed_vars is small
        # (deduped unary table); the bin_func call is cheap (one ufunc).
        st._a_key, st._b_key, st._bin_name = _config_by_i[i]
        st._pa = operand_column(transformed_vars, vars_transformations[st._a_key])
        st._pb = operand_column(transformed_vars, vars_transformations[st._b_key])
        param_a = binary_transformations[st._bin_name](st._pa, st._pb)
        np.nan_to_num(param_a, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    best_valid_mi = -1.0
    config = (transformations_pair, bin_func_name, i)
    _else_cols: list = []  # per-candidate codes of this config on the non-batch path; gated with the pair's family

    # ``sorted`` first: a bare ``set`` difference iterates in hash order, which is
    # PYTHONHASHSEED-randomised for str keys, so the candidate order (and hence the
    # sampled subset) would differ across processes / fits. Sort to a stable order,
    # then sample with the instance-seeded ``_rng_extval`` so the chosen validation
    # factors are fully reproducible from the MRMR seed.
    external_factors = _ext_factors_sorted  # hoisted above; deterministic, raw_vars_pair-invariant
    if fe_max_external_validation_factors and len(external_factors) > fe_max_external_validation_factors:
        external_factors = _rng_extval.choice(external_factors, fe_max_external_validation_factors, replace=False)

    # BATCHED EXTERNAL VALIDATION: the per-(external_factor x
    # valid_bin_func) ``discretize_array`` + ``mi_direct`` double loop was the
    # single dominant serial FE hotspot at wide p (call-site profile on scene
    # 2407x299: 228k discretize_array + 228k mi_direct here, ~80% of fit wall;
    # CPU near-idle => GIL-bound per-candidate dispatch). ``best_valid_mi`` is a
    # pure ``max`` over an order-INDEPENDENT per-candidate MI, and every
    # candidate is scored against the SAME y with the SAME estimator the per-pair
    # sweep already batches, so we materialise ALL candidate columns into one
    # buffer, run ONE ``discretize_2d_quantile_batch`` + ONE
    # ``_dispatch_batch_mi_with_noise_gate`` (CPU njit / GPU by size), then take
    # the max. BIT-IDENTICAL to the loop on the default FE path
    # (``parallelism='outer'``, ``n_workers=1``, ``base_seed=0``,
    # ``npermutations=fe_npermutations<32`` so no GPU permutation route) - the
    # batch kernel shuffles y once per permutation and scores all columns against
    # it, exactly matching the per-candidate ``mi_direct`` noise-gate. Only the
    # ``quantile`` method is batched (matches ``discretize_2d_quantile_batch``'s
    # bit-identity domain); any other method falls back to the per-candidate
    # loop below.
    _ev_param_bs = []
    for external_factor in external_factors:
        # Memoised raw-values extract (LEVER 1): one extraction
        # per distinct external factor for the whole call, reused
        # across every config + raw pair. ``None`` => factor not in
        # ``original_cols`` -> skip (identical to the prior guard).
        _pb_vals = _extval_raw_col(external_factor)
        if _pb_vals is None:
            continue
        _ev_param_bs.append(_pb_vals)

    # Memory guard: the batch buffer is (n_rows x ext_factors*n_binary)
    # float64. On the common wide-but-shallow bed (e.g. scene 2407x299:
    # ~1680 cols -> 32 MB) this is trivial, but an unbounded ext-factor set
    # on a multi-million-row frame could OOM. Reuse the SAME available-RAM
    # budget the shared-buffer hoist uses; if the batch buffer would not fit,
    # fall back to the (bit-identical) per-candidate loop below.
    _ev_n_bin = len(binary_transformations)
    _ev_buf_bytes = len(X) * max(1, len(_ev_param_bs)) * _ev_n_bin * 8
    # LARGE-N FIX: this float64 ext-val buffer coexists with the
    # chunk/disc/MI buffers and is allocated per concurrent worker, so use the
    # SAME overhead+worker-aware envelope as the candidate buffer above.
    _ev_can_batch, _, _ = _can_hoist_shared_buffer(_ev_buf_bytes, n_workers=_n_workers)
    # Chunk the external factors when the whole (n, factors x ops) float64 buffer does not fit the RAM budget: the per-candidate MI and
    # codes are column-independent, so scoring the candidates chunk by chunk is identical to one batch, and far cheaper than the
    # per-candidate loop below (54k single-column discretise + MI calls on a 50000-row, 3795-candidate fit).
    _ev_chunk = len(_ev_param_bs)
    while _ev_chunk > 1 and not _ev_can_batch:
        _ev_chunk = max(1, _ev_chunk // 2)
        _ev_can_batch, _, _ = _can_hoist_shared_buffer(len(X) * _ev_chunk * _ev_n_bin * 8, n_workers=_n_workers)
    # The smallest batch (one external factor against every op) needs no more memory than the per-candidate loop's own working set times the op count. When free RAM is under the
    # reserve the budget refuses every buffer, 5 MiB included, and the pair fell to one ``discretize_array`` + ``mi_direct`` call per candidate (9540 of them, 18 s, in a default 100000 x 100 fit
    # on a host with 2.4 GiB free). A minimal batch under the cap is therefore taken whatever the budget says; a larger one keeps the loop.
    if not _ev_can_batch and _ev_param_bs and len(X) * _ev_n_bin * 8 <= _EXTVAL_MIN_BATCH_BYTES:
        _ev_can_batch, _ev_chunk = True, 1
    if not _ev_can_batch and _ev_param_bs:
        log_throttle(
            logger, "pairs_extval_per_candidate_loop", logging.WARNING,
            "external validation: the (%d rows x %d factors x %d ops) double-precision batch does not fit the RAM budget; scoring one candidate at a time (much slower)",
            len(X), len(_ev_param_bs), _ev_n_bin,
        )
    return _pa_dev, param_a, best_valid_mi, config, _else_cols, _ev_param_bs, _pb_vals, _ev_can_batch, _ev_chunk


def _device_extval_chunk(n_rows: int, n_factors: int, n_ops: int, op_codes: Any, resident_enabled: Any) -> int:
    """External factors per batch on the resident device path: all of them when the card has the room (about 24 bytes a candidate cell: the double-precision candidates, their sorted copy and the codes), else the
    largest power-of-two share that fits; 0 when the device path does not apply (no registry op codes, or the strict-resident path is off), which keeps the host-budget chunk."""
    if op_codes is None or n_factors <= 0:
        return 0
    try:
        if not bool(resident_enabled()):
            return 0
        from mlframe.feature_selection.filters._fe_gpu_vram import fe_gpu_has_vram_cushion

        chunk = int(n_factors)
        while chunk > 1 and not fe_gpu_has_vram_cushion(int(n_rows) * chunk * max(1, int(n_ops)) * 24, sizing=True):
            chunk = max(1, chunk // 2)
        return chunk
    except Exception as exc:
        log_throttle(logger, "pairs_extval_device_chunk", logging.WARNING, "external validation: the device chunk could not be sized (%s); the host-budget chunk is used", exc)
        return 0


def _emit_pair_features_step2_read_here_once_part1(
    binary_transformations: Any, _ev_param_bs: Any, _narrow_code_dtype: Any, quantization_nbins: Any, quantization_dtype: Any, _ev_op_codes: Any,
    param_a: Any, _pa_dev: Any, _resolve_col: Any, i: Any, X: Any, _materialise_extval_njit: Any, discretize_2d_quantile_batch: Any,
    _fe_use_parallel_kernels: Any, serial_main_thread: Any, _family_exact: Any, _dispatch_batch_mi_with_noise_gate: Any, classes_y: Any, classes_y_safe: Any,
    freqs_y: Any, fe_npermutations: Any, fe_min_nonzero_confidence: Any, use_su_normalization: Any, batch_mi_with_noise_gate: Any, _fe_env_gate: Any,
    device_only: bool = False,
) -> tuple[Any, ...]:
    """Extracted block of ``_emit_pair_features_step2_read_here_once`` (part 1); returns the names the caller still uses. ``device_only``: the batch is larger than the host budget allows, so a refusal of the
    device materialisation returns ``(0, None, param_a, None)`` for the caller to redo the batch in host-sized pieces instead of building the host buffer."""
    _ev_bin_funcs = list(binary_transformations.values())
    _ev_K = len(_ev_param_bs) * len(_ev_bin_funcs)
    # float64 buffer: the per-candidate path discretises the RAW
    # ``valid_bin_func(...)`` output (numpy bin_funcs return float64) with
    # NO nan_to_num - ``discretize_array``/``discretize_2d_quantile_batch``
    # both bin via ``np.nanpercentile`` (NaN-ignoring edges) + per-column
    # ``searchsorted`` (NaN -> rightmost bin), identically. Writing into a
    # float64 buffer (not float32) preserves the bin_func's native precision
    # so the percentile edges match the 1-D path to the bit.
    _ev_code_dtype = _narrow_code_dtype(quantization_nbins, quantization_dtype)  # OPT-B narrow codes
    _ev_col = _ev_K
    _ev_disc = None
    # DEVICE-BORN EXT-VAL CANDIDATES (Phase-1 residency). Build out[:, e*n_ops+o] =
    # op(param_a, ext_e) RESIDENT in float64 + quantile-bin RESIDENT, so the (n, K) candidate
    # matrix NEVER crosses H2D - only param_a + the external-factor columns upload (once, small),
    # killing the ~46 MB gpu_discretize_codes_host bulk H2D at full n. Engaged only on the strict-
    # resident path (no KTC crossover - residency contract, wall-loss accepted) AND when every op
    # is registry-coded; any cupy fault returns None -> the exact host njit + upload path below.
    # The device ops are the float64 numpy bin_func semantics op-for-op and NaN/inf are NOT
    # scrubbed (routed to the rightmost bin by the same resident binner, as nanpercentile +
    # searchsorted do on the host) -> codes selection-equivalent (see
    # _gpu_resident_extval.gpu_materialise_extval_codes_host).
    if _ev_op_codes is not None:
        try:
            from mlframe.feature_selection.filters._gpu_strict_fe import fe_gpu_strict_resident_enabled as _ev_resident_on

            _ev_use_dev = bool(_ev_resident_on())
        except Exception as e:
            log_throttle(
                logger,
                "gpu_strict.resident_probe",
                logging.WARNING,
                "the resident-GPU eligibility probe failed (%s), using the non-resident path",
                e,
            )
            _ev_use_dev = False
        if _ev_use_dev:
            from mlframe.feature_selection.filters._gpu_resident_extval import gpu_materialise_extval_codes_host

            _ev_disc = gpu_materialise_extval_codes_host(
                param_a,
                _ev_param_bs,
                _ev_op_codes,
                int(quantization_nbins),
                dtype=_ev_code_dtype,
                defer_host_fill=True,
                param_a_dev=_pa_dev,
            )
    if _ev_disc is None and device_only:
        return 0, None, param_a, None
    if _ev_disc is None:
        # HOST PATH (unchanged): materialise the (n, K) float64 buffer then discretise.
        if param_a is None:
            param_a = _resolve_col(i)
        _ev_buf, _ev_col = _extval_host_buffer(param_a, _ev_param_bs, _ev_op_codes, _ev_bin_funcs, _ev_K, len(X), _materialise_extval_njit)
        # GPU BINNING: the ext-val survivor binning (full n) gets the same
        # dedicated binning crossover - bit-identical to the CPU njit binning (maxdiff 0)
        # and much faster at large n. Any GPU failure falls back to the CPU discretise below.
        try:
            from mlframe.feature_selection.filters._feature_engineering_pairs._pairs_core import _fe_gpu_binning_enabled

            if _fe_gpu_binning_enabled(_ev_buf.shape[0], _ev_col):
                from mlframe.feature_selection.filters._gpu_resident_fe import gpu_discretize_codes_host

                # defer_host_fill: the codes flow straight into _dispatch_batch_mi_with_noise_gate,
                # whose resident-CUDA gate consumes the DEVICE codes in place; the host buffer is
                # filled lazily only on a host-reading branch. Skips the (n, K) codes D2H whenever
                # the resident gate is the consumer. Bit-identical (host buffer == device.get()).
                _ev_disc = gpu_discretize_codes_host(
                    _ev_buf[:, :_ev_col],
                    int(quantization_nbins),
                    dtype=_ev_code_dtype,
                    defer_host_fill=True,
                )
        except Exception as e:
            log_throttle(logger, "pairs_emit_resident_discretize", logging.WARNING, "resident discretization failed, falling back to the host path: %s", e)
            _ev_disc = None
        if _ev_disc is None:
            _ev_disc = discretize_2d_quantile_batch(
                _ev_buf[:, :_ev_col],
                n_bins=quantization_nbins,
                dtype=_ev_code_dtype,
                # OPT-A extension: the marginal-uplift gate's
                # discretise ran the SERIAL searchsorted kernel on the main
                # thread (post-OPT-D the top sampler hotspot, ~21% of fit) while
                # the other cores sat idle. ``check_prospective_fe_pairs`` carries
                # ``serial_main_thread`` down from _mrmr_fe_step's ``len(X)<50000``
                # dispatch, so the same OPT-A predicate that already gates the
                # main chunk's discretise (line ~907) safely selects the
                # byte-identical column-prange twin here too (no joblib nest).
                parallel=_fe_use_parallel_kernels(_ev_col, serial_main_thread),
            )
    _family_dev = None
    if _family_exact and isinstance(_ev_disc, np.ndarray):
        # The family gate reads these codes after the dispatch, and the dispatch drops the deferred-fill record when it ends (an unfilled host buffer would then read as zeros). When the
        # codes are resident they stay on the device: the family gate scores them there (``family_pass_batches_device``) and any host reader gets them through ``LazyHostCodes``. Without
        # a resident copy the host buffer is filled now. A family past the budget is never read: skip the D2H.
        from mlframe.feature_selection.filters._gpu_resident_fe import ensure_host_codes_filled, peek_resident_codes

        _family_dev = peek_resident_codes(_ev_disc)
        if _family_dev is None:
            ensure_host_codes_filled(_ev_disc)
    _ev_mi = _dispatch_batch_mi_with_noise_gate(
        disc_2d=_ev_disc,
        quantization_nbins=quantization_nbins,
        classes_y=classes_y,
        classes_y_safe=classes_y_safe,
        freqs_y=freqs_y,
        npermutations=fe_npermutations,
        min_nonzero_confidence=fe_min_nonzero_confidence,
        use_su=use_su_normalization(),
        batch_mi_kernel=batch_mi_with_noise_gate,
        env_gate=_fe_env_gate,
    )
    if _family_dev is not None:
        from mlframe.feature_selection.filters._lazy_host_codes import LazyHostCodes

        return _ev_col, LazyHostCodes(_family_dev, _ev_disc.dtype), param_a, _ev_mi
    return _ev_col, _ev_disc, param_a, _ev_mi
