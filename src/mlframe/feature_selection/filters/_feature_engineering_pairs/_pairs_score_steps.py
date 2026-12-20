"""Helpers carved out of ``_pairs_score`` to keep that module under its size budget."""

from __future__ import annotations
from .._gpu_resident_operand_build import operand_column

from typing import Any

import logging
from functools import partial

import numpy as np
from mlframe.feature_selection.filters._lazy_host_codes import length_of

from ._pairs_abs_corr_gpu import abs_corr_or_none
from ._pairs_chunk_codes import ChunkCodes, LazyCodeColumn, code_column
from ._pairs_code_bins import scrub_nonfinite
from ._pairs_chunks import _compute_one_fe_chunk
from ._pairs_dispatch import _dispatch_batch_mi_with_noise_gate
from ._pairs_materialise import (
    _narrow_code_dtype,
)
from .._fe_usability_signal import (  # shared leaf detectors (numpy-only, no cycle)
    pair_is_tail_concentrated_rankaware,
    _crit_np_dtype,
    tail_concentration_form_override,
)
from mlframe.utils.log_throttle import log_throttle

# Candidate columns of one pair reduced by a single |corr| launch: 64 columns x 100000 rows x 4 bytes is 26 MB of the materialised block.
_ABS_CORR_BLOCK = 64

# DEGENERATE-PAIR |corr| threshold. A prospective pair is DEGENERATE when its winning
# composite is numerically ~= a SINGLE one of its own (warped) operands - the other operand's transform collapsed to ~constant so the binary op is just a re-wrap
# of one source and adds NO genuine joint information (e.g. ``mul(prewarp(b),prewarp(a__L2))`` where ``prewarp(b)`` is ~constant -> the column is
# essentially ``prewarp(a__L2)`` ~= a**2). Such a pair keeps |corr|~=1.0 with that one operand, clears the
# joint-prevalence gate, and DISPLACES the clean single-source univariate basis (a__L2). A GENUINE 2-var
# pair (a/b, a*b) has |corr| well below this with EITHER single operand, so the bar leaves it untouched.
# 0.999 is intentionally near-1.0: it fires only on a true single-operand re-wrap, never on a real pair.
_DEGENERATE_PAIR_SINGLE_OPERAND_CORR: float = 0.999


from ._pairs_score_helpers import (  # noqa: F401  -- carved helpers
    logger,
    _should_demote_prewarp,
    _score_one_pair_fe_gpu_binning_enabled,
    _score_one_pair_gpu_fused_done,
    _score_one_pair_fut_none,
    _score_one_pair_prefetch_next_chunk_into,
    _score_one_pair_transformations_pair_combs,
    _score_one_pair_non_analytic_branch_su,
    _score_one_pair_fe_mi_arr_none,
    _score_one_pair_fe_mi_best_mi,
    _score_one_pair_iteration_serialization_point_under,
    _score_one_pair_monotone_equivalent_warp_scores,
    _score_one_pair_mi_threshold_ratio_fix,
    _score_one_pair_uplift_fires_prewarp_config,
    _score_one_pair_warp_spec_round_trip,
    _score_one_pair_flips,
    _score_one_pair_computed_once_per_distinct,
    _score_one_pair_side,
    _score_one_pair_all_values_were_already,
)


def _score_one_pair_step1_reads_buffer_have(
    _chunk_global_batch,
    _chunk_buffer,
    _pair_to_chunk,
    raw_vars_pair,
    chunk_state,
    _fe_chunks,
    _pair_valid_combs,
    vars_transformations,
    transformed_vars,
    binary_transformations,
    quantization_nbins,
    quantization_dtype,
    classes_y,
    classes_y_safe,
    freqs_y,
    fe_npermutations,
    fe_min_nonzero_confidence,
    batch_mi_with_noise_gate,
    use_su_normalization,
    _PREWARP_UNARY,
    discretize_2d_quantile_batch,
    serial_main_thread,
    _fe_defer_float,
    _op_code_arr_all,
    _gpu_mat_on,
    _fe_env_gate,
    st,
):
    """Step 1 of _score_one_pair: lines starting at ``if _chunk_global_batch and (_chunk_buffer is not None):``."""
    if _chunk_global_batch and (_chunk_buffer is not None):
        _my_chunk = _pair_to_chunk.get(raw_vars_pair)
        if _my_chunk is not None:
            if _my_chunk != chunk_state["loaded_idx"]:
                # CHUNK PIPELINE (max-GPU phase): under the strict-resident gate the driver put a single-worker executor + a SECOND chunk buffer in ``chunk_state`` - chunk c+1's
                # whole produce (materialise+bin+MI, GIL-releasing GPU/njit work) runs on the worker thread into the alternate buffer WHILE the main thread replays chunk c's
                # pairs, so the GPU no longer idles through the host consume phase. Depth-1 double buffer: producing c+1 reuses slot (c-1)%2, whose pairs were fully consumed
                # before c+1 was submitted. Selection identical: the SAME ``_compute_one_fe_chunk`` runs with the SAME inputs, chunks resolve in plan order, and the consumer
                # never starts a chunk before its future resolves. Any worker fault -> synchronous inline compute for that chunk (never a regression). Non-pipelined path
                # byte-identical.
                _bufs = chunk_state.get("pipeline_buffers")
                _ex = chunk_state.get("pipeline_ex")
                _target_buf = _bufs[_my_chunk % 2] if _bufs is not None else _chunk_buffer

                # The prefetch runs on the pipeline's worker thread, where the per-fit thread-locals (symmetric uncertainty, Miller-Madow, AUTO-STRICT, ...) and the CUDA
                # device and allocator are the thread's defaults: publish the main thread's ones, as the edge pool does, so a prefetched chunk scores as an inline one.
                from .._edge_pool import _capture_device_scope
                from .._fit_context import capture_fit_context, fit_context_scope

                _fit_ctx = capture_fit_context()
                _device_scope = _capture_device_scope()
                _use_su = use_su_normalization()

                def _produce(_ci, _buf):
                    """Compute one FE chunk's engineered values into ``_buf``, for the pipelined worker to prefetch ahead of the consumer."""
                    with fit_context_scope(_fit_ctx), _device_scope():
                        return _produce_in_context(_ci, _buf)

                def _produce_in_context(_ci, _buf):
                    """``_compute_one_fe_chunk`` of chunk ``_ci`` into ``_buf`` with the caller's settings."""
                    return _compute_one_fe_chunk(
                        chunk_pairs=_fe_chunks[_ci],
                        pair_valid_combs=_pair_valid_combs,
                        chunk_buffer=_buf,
                        vars_transformations=vars_transformations,
                        transformed_vars=transformed_vars,
                        binary_transformations=binary_transformations,
                        quantization_nbins=quantization_nbins,
                        quantization_dtype=quantization_dtype,
                        classes_y=classes_y,
                        classes_y_safe=classes_y_safe,
                        freqs_y=freqs_y,
                        fe_npermutations=fe_npermutations,
                        fe_min_nonzero_confidence=fe_min_nonzero_confidence,
                        batch_mi_kernel=batch_mi_with_noise_gate,
                        use_su=_use_su,
                        prewarp_unary=_PREWARP_UNARY,
                        logger=logger,
                        discretize_2d_quantile_batch=discretize_2d_quantile_batch,
                        serial_main_thread=serial_main_thread,  # OPT-A
                        defer_float=_fe_defer_float,
                        op_code_arr=_op_code_arr_all,
                        gpu_mat_enabled=_gpu_mat_on,
                        env_gate=_fe_env_gate,
                    )

                _mi_cache = None
                _fut = (chunk_state.get("pipeline_futures") or {}).pop(_my_chunk, None)
                _mi_cache = _score_one_pair_fut_none(_fut, _my_chunk, _mi_cache)
                if _mi_cache is None:
                    _mi_cache = _produce(_my_chunk, _target_buf)
                chunk_state["mi_cache"] = _mi_cache
                chunk_state["active_buffer"] = _target_buf
                chunk_state["loaded_idx"] = _my_chunk
                # Reset the per-chunk re-materialise caches + capture the deferral signal/metadata.
                chunk_state["float_deferred"] = bool(chunk_state["mi_cache"].get("__float_deferred__", False))
                chunk_state["defer_meta"] = chunk_state["mi_cache"].get("__defer_meta__")
                chunk_state["tv_gpu"] = None
                chunk_state["resolved_cols"] = {}
                # PREFETCH the next chunk into the alternate buffer while this chunk's pairs replay.
                _score_one_pair_prefetch_next_chunk_into(_ex, _bufs, _my_chunk, _fe_chunks, _produce, chunk_state)
            st._chunk_entry = chunk_state["mi_cache"].get(raw_vars_pair)


def _batched_abs_corr(chunk_state, transformed_vars, buf_cols, y, y_finite):
    """|corr(y)| of every candidate column in ``buf_cols`` from ONE materialise block and ONE reduction launch per ``_ABS_CORR_BLOCK`` columns (one value per column, in order), or ``None``
    when a column is already on the host, there is no target, or the device path faults (the caller then runs the per-column capability)."""
    if y is None or y_finite is None or not len(buf_cols):
        return None
    # a column an earlier read already resolved to the host is re-materialised here too (the same kernel, the same bytes): one resolved column of the pair sent every config of all 63 pairs of a
    # 10000 x 5 fit to the per-config loop, one launch set each
    try:
        import cupy as cp
        from mlframe.feature_selection.filters._gpu_resident_fe import _fe_materialise_block_gpu, _resident_operand_table

        if chunk_state["tv_gpu"] is None:
            chunk_state["tv_gpu"] = _resident_operand_table(cp, transformed_vars)
        meta = chunk_state["defer_meta"]
        if chunk_state.get("defer_meta_dev_src") is not meta:
            chunk_state["defer_meta_dev"] = (cp.asarray(meta[0]), cp.asarray(meta[1]), cp.asarray(meta[2]))
            chunk_state["defer_meta_dev_src"] = meta
        a, b, ops = chunk_state["defer_meta_dev"]
        if int(a.shape[0]) and int(chunk_state["tv_gpu"].shape[0]) != int(y.shape[0]):
            return None
        from ._pairs_abs_corr_gpu import abs_corr_finite_batch_gpu

        out: list = []
        for lo in range(0, len(buf_cols), _ABS_CORR_BLOCK):
            idx = cp.asarray(np.asarray(buf_cols[lo : lo + _ABS_CORR_BLOCK], dtype=np.int64))
            rm, cm = _fe_materialise_block_gpu(chunk_state["tv_gpu"], a[idx], b[idx], ops[idx], return_cm=True)
            out.extend(abs_corr_finite_batch_gpu(cm if cm is not None else cp.ascontiguousarray(rm.T), y, y_finite))
        return out
    except Exception as e:
        log_throttle(logger, "pairs_score_steps_batched_device_corr_failed", logging.WARNING, "batched device |corr| failed, caller runs it per column: %s", e)
        return None


def _pair_host_col(final_transformed_vals, chunk_state, transformed_vars, _buf_col):
    """Continuous candidate column ``_buf_col`` for the intermediate (subsample) scoring reads. Reads the filled chunk buffer when present; on the DEFERRED-float GPU
    path the buffer is unfilled, so RE-MATERIALISE the column on the GPU via ``_fe_materialise_block_gpu`` - the SAME kernel that filled the bulk buffer, so the
    bytes are BIT-IDENTICAL (no cupy-vs-numpy ULP shift). The operand table is uploaded ONCE per chunk and cached; resolved columns are cached per buf_col (a column
    may be read several times). Returns a host float32 (n,) array, nan_to_num'd exactly as the bulk materialise (the kernel scrubs inline + we nan_to_num the D2H
    copy)."""
    if final_transformed_vals is not None:
        return final_transformed_vals[:, _buf_col]
    _cached = chunk_state["resolved_cols"].get(_buf_col)
    if _cached is not None:
        return _cached
    import cupy as cp
    from mlframe.feature_selection.filters._gpu_resident_fe import _fe_materialise_block_gpu, _resident_operand_table

    if chunk_state["tv_gpu"] is None:
        # per-step weakref-cached operand table (shared with gpu_materialise) -> one H2D/step
        chunk_state["tv_gpu"] = _resident_operand_table(cp, transformed_vars)
    _a, _b, _ops = chunk_state["defer_meta"]
    _cand = _fe_materialise_block_gpu(
        chunk_state["tv_gpu"],
        _a[_buf_col : _buf_col + 1],
        _b[_buf_col : _buf_col + 1],
        _ops[_buf_col : _buf_col + 1],
    )
    _col = np.ascontiguousarray(cp.asnumpy(_cand)[:, 0])
    scrub_nonfinite(_col)
    chunk_state["resolved_cols"][_buf_col] = _col
    del _cand
    return _col


def _pair_device_col(final_transformed_vals, chunk_state, transformed_vars, _buf_col):
    """Candidate column ``_buf_col`` as a float32 DEVICE array (same kernel and bytes as ``_pair_host_col``, no copy back), or ``None`` when the
    column is host-resident or the device path faults."""
    if final_transformed_vals is not None:
        return None
    try:
        import cupy as cp
        from mlframe.feature_selection.filters._gpu_resident_fe import _fe_materialise_block_gpu, _resident_operand_table

        if chunk_state["tv_gpu"] is None:
            chunk_state["tv_gpu"] = _resident_operand_table(cp, transformed_vars)
        _meta = chunk_state["defer_meta"]
        # the three index arrays of the chunk cross the bus once, not once per candidate column (0.42 -> 0.31 ms a column, 100000 rows)
        if chunk_state.get("defer_meta_dev_src") is not _meta:
            chunk_state["defer_meta_dev"] = (cp.asarray(_meta[0]), cp.asarray(_meta[1]), cp.asarray(_meta[2]))
            chunk_state["defer_meta_dev_src"] = _meta
        _a, _b, _ops = chunk_state["defer_meta_dev"]
        return _fe_materialise_block_gpu(chunk_state["tv_gpu"], _a[_buf_col : _buf_col + 1], _b[_buf_col : _buf_col + 1], _ops[_buf_col : _buf_col + 1])[:, 0]
    except Exception as e:
        logger.warning("device candidate column failed, falling back to the host column: %s", e)
        return None


def _score_one_pair_step2_def_resolve_col(final_transformed_vals, chunk_state, transformed_vars):
    """Step 2 of _score_one_pair: the chunk's column resolver (:func:`_pair_host_col`) with its optional device capabilities attached."""

    def _resolve_col(_buf_col):
        """The host column ``_buf_col`` of the chunk (see :func:`_pair_host_col`)."""
        return _pair_host_col(final_transformed_vals, chunk_state, transformed_vars, _buf_col)

    def _device_col(_buf_col):
        """The device column ``_buf_col`` of the chunk, or ``None`` (see :func:`_pair_device_col`)."""
        return _pair_device_col(final_transformed_vals, chunk_state, transformed_vars, _buf_col)

    def _on_host(_buf_col):
        """Whether column ``_buf_col`` is on the host already (the chunk buffer, or a copy an earlier reader made)."""
        return final_transformed_vals is not None or chunk_state["resolved_cols"].get(_buf_col) is not None

    def _abs_corr(_buf_col, _y, _y_finite):
        """|corr(y)| of candidate column ``_buf_col`` computed ON the device (only the scalar crosses to the host), or ``None`` when the column is
        already on the host or the device path faults (the caller then reads ``_resolve_col``)."""
        if _on_host(_buf_col):
            return None
        from ._pairs_abs_corr_gpu import abs_corr_or_none

        _col_dev = _device_col(_buf_col)
        return None if _col_dev is None else abs_corr_or_none(_col_dev, _y, _y_finite)

    def _abs_corr_many(_buf_cols, _y, _y_finite):
        """|corr(y)| of every candidate column in ``_buf_cols`` from ONE materialise block and ONE reduction launch (see :func:`_batched_abs_corr`), or ``None`` for a host-resident chunk."""
        if final_transformed_vals is not None:
            return None
        return _batched_abs_corr(chunk_state, transformed_vars, _buf_cols, _y, _y_finite)

    def _device_col_unless_host(_buf_col):
        """The device column for a reader that can work on the device, or ``None`` when the column is on the host already."""
        return None if _on_host(_buf_col) else _device_col(_buf_col)

    _resolve_col.abs_corr = _abs_corr  # type: ignore[attr-defined]
    _resolve_col.device_col = _device_col_unless_host  # type: ignore[attr-defined]
    _resolve_col.abs_corr_many = _abs_corr_many  # type: ignore[attr-defined]  # optional capabilities probed with getattr by the emit step
    _resolve_col.device = _device_col  # type: ignore[attr-defined]
    return _resolve_col


def _score_one_pair_step3_resolve_col_treat(
    st,
    final_transformed_vals,
    _op_code_arr,
    binary_transformations,
    vars_transformations,
    _PREWARP_UNARY,
    quantization_nbins,
    quantization_dtype,
    transformed_vars,
    _fe_gpu_discretize_enabled,
    classes_y,
    classes_y_safe,
    freqs_y,
    fe_npermutations,
    fe_min_nonzero_confidence,
    use_su_normalization,
    discretize_2d_quantile_batch,
    serial_main_thread,
    batch_mi_with_noise_gate,
    _fe_env_gate,
    _need_recompute_map,
    _config_by_i,
    fe_print_best_mis_only,
    verbose,
    pair_mi,
    discretize_array,
    quantization_method,
    mi_direct,
):
    """Step 3 of _score_one_pair: lines starting at ``if st._use_batch_disc:``."""
    if st._use_batch_disc:
        # CROSS-PAIR fast path: this pair was batched together with the rest of its chunk in ``_compute_one_fe_chunk``. Its candidate columns already live in
        # ``_chunk_buffer`` (the buf_col index is the config ``i``), its MI is already computed, and its per-bin_func materialise timings are recorded. We only replay the
        # EXACT per-candidate tracking below. Bit-identical: the chunk's ONE discretize_2d + ONE batch_mi score each column independently, and the candidate order per
        # pair is the SAME (combs x bin_funcs) order the per-pair Phase 1 produced.
        _batch_candidates, _fe_mi_arr = _score_one_pair_step3_step1_pair_phase_produced(
            st,
            final_transformed_vals,
            _op_code_arr,
            binary_transformations,
            vars_transformations,
            _PREWARP_UNARY,
            quantization_nbins,
            quantization_dtype,
            transformed_vars,
            _fe_gpu_discretize_enabled,
            classes_y,
            classes_y_safe,
            freqs_y,
            fe_npermutations,
            fe_min_nonzero_confidence,
            use_su_normalization,
            discretize_2d_quantile_batch,
            serial_main_thread,
            batch_mi_with_noise_gate,
            _fe_env_gate,
        )

        # Replay best/prewarp/config tracking in the SAME order candidates were produced -> identical tie-break behaviour. ``_fe_mi_arr`` is indexed by the buffer column
        # (per-pair: 0..K-1; cross-pair: the chunk-buffer column).
        if _batch_candidates and _fe_mi_arr is not None:
            # The loop runs once per candidate of every pair (2.2 million times in a 100000 x 100 fit): the attribute lookups, the per-element numpy indexing and the ``code_column``
            # dispatch are hoisted out of it (1.30 -> 0.80 us per candidate, the same tracking in the same order). The MI values are read in one gather and turned into Python floats
            # (``mi_direct`` returned a python float at the numba call boundary; the value is bit-identical).
            _fe_mi_vals = _fe_mi_arr[np.fromiter((c[2] for c in _batch_candidates), dtype=np.int64, count=len(_batch_candidates))].tolist()
            _perf = st.var_pairs_perf
            _chunk_codes = getattr(st, "_chunk_codes", None)
            _codes = st.__dict__.setdefault("var_pairs_codes", {}) if _chunk_codes is not None else None
            _lazy_chunk = _chunk_codes if isinstance(_chunk_codes, ChunkCodes) else None
            for (transformations_pair, bin_func_name, _ci, _uses_pw), fe_mi in zip(_batch_candidates, _fe_mi_vals):
                config = (transformations_pair, bin_func_name, _ci)
                _perf[config] = fe_mi
                if _codes is not None:
                    _codes[config] = LazyCodeColumn(_lazy_chunk, _ci) if _lazy_chunk is not None else code_column(_chunk_codes, _ci)
                if _need_recompute_map:
                    assert _config_by_i is not None
                    _config_by_i[_ci] = (transformations_pair[0], transformations_pair[1], bin_func_name)

                if fe_mi > st.best_mi:
                    st.best_mi = fe_mi
                    st.best_config = config
                if _uses_pw:
                    if fe_mi > st.best_prewarp_mi:
                        st.best_prewarp_mi = fe_mi
                        st.best_prewarp_config = config
                else:
                    if fe_mi > st.best_nonprewarp_mi:
                        st.best_nonprewarp_mi = fe_mi
                        st.best_nonprewarp_config = config
                _score_one_pair_fe_mi_best_mi(fe_mi, st.best_mi, fe_print_best_mis_only, verbose, bin_func_name, transformations_pair, pair_mi)
    else:
        _score_one_pair_step3_step2_transformations_pair_st(
            st,
            vars_transformations,
            transformed_vars,
            _PREWARP_UNARY,
            binary_transformations,
            final_transformed_vals,
            discretize_array,
            quantization_nbins,
            quantization_method,
            quantization_dtype,
            mi_direct,
            classes_y,
            classes_y_safe,
            freqs_y,
            fe_min_nonzero_confidence,
            fe_npermutations,
            _need_recompute_map,
            _config_by_i,
            fe_print_best_mis_only,
            verbose,
            pair_mi,
            batch_mi_with_noise_gate=batch_mi_with_noise_gate,
            _fe_env_gate=_fe_env_gate,
            use_su_normalization=use_su_normalization,
            _op_code_arr=_op_code_arr,
        )


def _score_one_pair_step3_step1_pair_phase_produced(
    st,
    final_transformed_vals,
    _op_code_arr,
    binary_transformations,
    vars_transformations,
    _PREWARP_UNARY,
    quantization_nbins,
    quantization_dtype,
    transformed_vars,
    _fe_gpu_discretize_enabled,
    classes_y,
    classes_y_safe,
    freqs_y,
    fe_npermutations,
    fe_min_nonzero_confidence,
    use_su_normalization,
    discretize_2d_quantile_batch,
    serial_main_thread,
    batch_mi_with_noise_gate,
    _fe_env_gate,
):
    """Step 1 of _score_one_pair_step3_resolve_col_treat: lines starting at ``if st._chunk_entry is not None:``."""
    if st._chunk_entry is not None:
        _batch_candidates, _fe_mi_by_col, _pair_local_times, _chunk_codes = st._chunk_entry
        st._chunk_codes = _chunk_codes  # read by the replay below (the family gate needs each configuration's bins)
        for _bf_name, _dt in _pair_local_times.items():
            st._local_times[_bf_name] = st._local_times.get(_bf_name, 0.0) + _dt
        # ``_fe_mi_arr`` is indexed by the chunk-buffer column (buf_col), so the replay's ``_fe_mi_arr[_ci]`` lookup is correct without re-indexing.
        _fe_mi_arr = _fe_mi_by_col
    else:
        _batch_candidates, _disc_2d, _fe_mi_arr = _score_one_pair_step3_step1_pair_phase_produced_part1(
            final_transformed_vals,
            _op_code_arr,
            binary_transformations,
            st,
            vars_transformations,
            _PREWARP_UNARY,
            quantization_nbins,
            quantization_dtype,
            transformed_vars,
        )
        if _batch_candidates:
            # ``i`` advanced once per materialised candidate from 0 (reset per raw-pair), so the filled buffer slice is exactly [:, :i], densely packed 0..i-1.
            _code_dtype = _narrow_code_dtype(quantization_nbins, quantization_dtype)  # OPT-B narrow codes
            _fe_mi_arr = None
            # GPU-resident FE candidate MI (size+HW gated, default OFF via MLFRAME_FE_GPU_DISCRETIZE). At large n*K the per-pair binning + observed-MI counting is the
            # dominant FE-scan cost; the GPU path runs BOTH on-device and returns fe_mi BIT-IDENTICAL to the production analytic dispatch (GPU binning == CPU discretize,
            # maxdiff 0; GPU observed-MI == CPU, maxdiff 0; same analytic chi2 gate), so the FE selection is identical. Returns None for the non-analytic branch (SU / sparse
            # / small-n) -> falls through to the CPU dispatch. a deferred pair has no host float matrix to hand the GPU pair-MI path; its resident codes go to the noise gate
            # below
            _fe_mi_arr = (
                None
                if st._pair_defer_state is not None
                else _score_one_pair_non_analytic_branch_su(
                    _fe_gpu_discretize_enabled,
                    final_transformed_vals,
                    st.i,
                    quantization_nbins,
                    classes_y,
                    classes_y_safe,
                    freqs_y,
                    fe_npermutations,
                    fe_min_nonzero_confidence,
                    use_su_normalization,
                    _fe_mi_arr,
                )
            )
            _disc_2d = _score_one_pair_fe_mi_arr_none(
                _fe_mi_arr, _disc_2d, final_transformed_vals, st.i, quantization_nbins, _code_dtype, discretize_2d_quantile_batch, serial_main_thread
            )

            # The per-pair family gate reads every configuration's bins; keep the codes this pair was scored on (None when a GPU pair-MI path scored it without host codes).
            st._chunk_codes = None if _disc_2d is None else ChunkCodes.capture(_disc_2d)
            # Phase 3: BATCHED MI + permutation noise-gate across ALL K candidate columns in ONE kernel call. Bit-identical to the per-candidate ``mi_direct`` loop on the
            # default FE path (parallelism='outer', n_workers=1 -> parallel_mi_prange, base_seed=0): every candidate is tested against the SAME npermutations shuffles of y
            # (the shuffle is seeded by (base_seed, perm_index) ONLY, never by classes_x), so a single batched kernel can shuffle y once per permutation and score all columns
            # against it - amortising both the MI compute and the shuffle across K. ``_dispatch_batch_mi_with_noise_gate`` routes CPU-njit vs a GPU batched path by n*K via
            # the kernel_tuning_cache (no hardcoded threshold). Skipped when the GPU pair-MI path above already produced ``_fe_mi_arr``.
            if _fe_mi_arr is None:
                assert _disc_2d is not None  # populated by the GPU-fused/GPU-binning path or the CPU discretize_2d_quantile_batch fallback above
                _fe_mi_arr = _dispatch_batch_mi_with_noise_gate(
                    disc_2d=_disc_2d,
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
    return _batch_candidates, _fe_mi_arr


def _score_one_pair_step3_step1_pair_phase_produced_part1(
    final_transformed_vals: Any,
    _op_code_arr: Any,
    binary_transformations: Any,
    st: Any,
    vars_transformations: Any,
    _PREWARP_UNARY: Any,
    quantization_nbins: Any,
    quantization_dtype: Any,
    transformed_vars: Any,
) -> tuple[Any, ...]:
    """Extracted block of ``_score_one_pair_step3_step1_pair_phase_produced`` (part 1); returns the names the caller still uses."""
    assert final_transformed_vals is not None  # _use_batch_disc with no _chunk_entry implies the buffer is filled (see _use_batch_disc definition above)
    # bench-attempt-rejected (2026-06-23, MRMR FE wall /loop iter10): the F2 100k cProfile attributes ~40s tottime to THIS function and ~6.6s to ``_safe_div``,
    # suggesting "Python per-candidate orchestration overhead". A line_profiler pass (line-by-line, F2 100k warm) disproves that: line 310
    # (``final_transformed_vals[:, i] = bin_func(param_a, param_b)``) is 72.2% of the body's time, the Phase-1b ``nan_to_num`` 12.1%, GPU binning 7.4%, batch-MI
    # dispatch 4.6% - ALL numeric kernels (njit ufuncs / compiled div / GPU), already routed by prior iterations. The Python bookkeeping is negligible:
    # ``_local_times`` dict 0.4%, ``_batch_candidates.append`` 0.2%, the ``binary_transformations.items()`` loop 0.2%, the per-pair-comb ``np.errstate`` 1.0%; the
    # replay loop / ``var_pairs_perf`` dict / recipe-name building / clean-form-demotion loop are each <0.2% (sum of all Python orchestration < 2.5%).
    # ``feature_engineering._safe_div`` is NOT pure-Python overhead: it IS njit-compiled in-run (4 signatures compile during the fit, incl. the float32 'A'
    # strided-column layout this path feeds it) and its 6.6s is genuine compiled float32->float64 ratio compute over 9720 100k-row columns; cProfile attributes the
    # dispatcher's call to the py_func code-object location, which LOOKS like a Python frame but is not. The float64 upcast inside ``_safe_div`` (then downcast on the
    # float32 store here) is a real but UNSAFE lever: a native float32 divide rounds differently from float64-divide-then-cast at ULP and this is selection-critical
    # FE scoring, so it is NOT changed. Verdict: ``_score_one_pair`` is already lean on Python overhead
    # - the wall IS candidate-column materialisation COMPUTE. iter11 RESOLVES that wall:
    # the line-310 CPU ``bin_func`` materialise is now routed to the GPU FUSED materialise+bin (the GPU-fused branch directly below), measured F2 100k 83.8s -> 30.0s
    # (2.8x), selection bit-identical - so the "no win" tail of the iter10 verdict is SUPERSEDED for this path.
    # Phase 1: materialise + nan_to_num + record. ``i`` advances exactly as in the per-candidate path so ``config``'s buffer index and ``_config_by_i`` are identical.
    _batch_candidates: list = []  # (transformations_pair, bin_func_name, i, uses_pw)
    _disc_2d = None  # set by the GPU FUSED materialise+bin path below; None -> CPU Phase 2 bins it

    # GPU FUSED PER-PAIR MATERIALISE+BIN. The CPU ``bin_func`` strided materialise (the line ``final_transformed_vals[:, i] = bin_func(param_a, param_b)`` below) is
    # the per-pair FE-scan WALL: on the F2 100k fit it is 71.9% of ``_score_one_pair`` (line_profiler 45.8s of 63.7s). The chunk path already routes its materialise
    # to the GPU FUSED ``gpu_materialise_discretize_codes_host`` (4.40x vs CPU njit-mat+CPU-bin / 2.03x vs CPU njit-mat+GPU-bin, GTX 1050 Ti n=100k), but it only
    # fires when a chunk holds >1 pair (``_chunk_buffer`` allocated); at the canonical 100k fit the RAM-budgeted chunk width is barely one pair wide (chunkmax~3561 vs
    # pairwidth 1944), so ``_chunk_buffer`` stays None and EVERY pair falls to THIS per-pair CPU path - 100% of candidate materialise (measured: F2 seed-7 =
    # 58320/58320 cols on the CPU line below). So we route the per-pair materialise through the SAME fused GPU kernel here. It builds the (n,K) float candidate matrix
    # on-device from (a_cols, b_cols, op_codes), fills the host buffer (``out_cand`` - the downstream survivor/usability/ext-val stages still read the continuous
    # columns) AND bins it RESIDENT, returning ``_disc_2d`` so the separate Phase-2 binning is skipped. BIT-IDENTICAL selection:
    # ``gpu_materialise_discretize_codes_host`` mirrors ``_materialise_chunk_njit`` (maxdiff 0), which is itself bit-identical to the numpy ``bin_func`` (the
    # chunk-batch invariant), and the inline kernel nan-scrub == the per-column ``np.nan_to_num`` below. PER-OP GATE: routed only when ``_njit_binary_op_codes``
    # covers EVERY op in the registry (None -> any hypot/scipy.special op -> stay on the bit-safe CPU loop). Gated by the dedicated GPU-binning crossover (if binning
    # wins, the fused mat+bin certainly wins) + the ``MLFRAME_FE_GPU_MATERIALISE`` escape hatch (same knob the chunk path uses). Any GPU failure falls through to the
    # CPU loop below (never a regression). ``_gpu_mat_on``/``_op_code_arr`` are resolved ONCE by the caller (call-invariant), not recomputed for every pair - see the
    # per-call hoist comment in ``check_prospective_fe_pairs``.
    _gpu_fused_done = False
    try:
        if _op_code_arr is not None:
            # Build candidate specs + per-candidate (a_col, b_col, op_code) in the SAME (combs x bin_func) order the CPU path produces -> identical buffer index ``i``.
            _name_list = list(binary_transformations.keys())
            _a_cols: list = []
            _b_cols: list = []
            _ops: list = []
            _gpu_cands: list[Any] = []
            st.i = _score_one_pair_transformations_pair_combs(
                st.combs, vars_transformations, _PREWARP_UNARY, _name_list, _a_cols, _b_cols, _ops, _op_code_arr, _gpu_cands, st.i
            )
            _K = st.i
            from mlframe.feature_selection.filters._feature_engineering_pairs._pairs_core import _fe_gpu_binning_enabled

            _batch_candidates, _disc_2d, _gpu_fused_done, _defer_meta = _score_one_pair_fe_gpu_binning_enabled(
                _K,
                _fe_gpu_binning_enabled,
                final_transformed_vals,
                quantization_nbins,
                quantization_dtype,
                transformed_vars,
                _a_cols,
                _b_cols,
                _ops,
                _gpu_cands,
                _name_list,
                st._local_times,
                _batch_candidates,
                _disc_2d,
                _gpu_fused_done,
                st._fe_defer_float,
            )
            if _defer_meta is not None:
                # same keys the chunk path keeps in ``chunk_state``: the operand table is uploaded once and resolved columns are cached
                st._pair_defer_state = {"defer_meta": _defer_meta, "tv_gpu": None, "resolved_cols": {}}
    except Exception:
        log_throttle(logger, "pairs_score_gpu_fused", logging.WARNING, "FE per-pair GPU fused materialise+bin failed; CPU materialise", exc_info=True)
        _gpu_fused_done = False
        _disc_2d = None
        _batch_candidates = []
        st.i = 0

    st.i = _score_one_pair_gpu_fused_done(
        _gpu_fused_done,
        st.combs,
        vars_transformations,
        transformed_vars,
        _PREWARP_UNARY,
        binary_transformations,
        final_transformed_vals,
        st._local_times,
        _batch_candidates,
        st.i,
    )

    # Phase 2: ONE batch discretisation over the materialised columns [:, :n]. Bit-identical to per-column ``discretize_array(method='quantile')`` - the buffer dtype
    # (float32) is NOT cast; per-column edges/codes match exactly.
    _fe_mi_arr = None
    return _batch_candidates, _disc_2d, _fe_mi_arr


from ._pairs_score_recompute import (
    _score_one_pair_step3_step2_transformations_pair_st,
)


from ._pairs_score_step4 import (  # noqa: F401  -- carved step 4
    _config_corr,
    _score_one_pair_step4_iteration_serialization_point,
)


def _score_one_pair_step5_any_error_leaves(
    fe_pair_usability_admission_enable,
    _corr_y_cont,
    pair_mi,
    st,
    final_transformed_vals,
    _this_chunk_deferred,
    _extval_raw_col,
    raw_vars_pair,
    fe_pair_usability_admission_min_corr,
    fe_pair_usability_admission_pairness_margin,
    _resolve_col,
    _safe_abs_corr,
    _raw_operand_abs_corr,
    _mi_band,
    verbose,
):
    """Step 5 of _score_one_pair: lines starting at ``if (``."""
    if (
        bool(fe_pair_usability_admission_enable)
        and _corr_y_cont is not None
        and pair_mi > 0.0
        and st.best_config is not None
        and st.var_pairs_perf
        and (final_transformed_vals is not None or _this_chunk_deferred)
    ):
        try:
            _tc_x0 = _extval_raw_col(raw_vars_pair[0])
            _tc_x1 = _extval_raw_col(raw_vars_pair[1])
            # PART A (cheap raw-operand pre-filter): the pair must be genuinely tail-concentrated - its best
            # RAW bivariate form clears ``min_corr`` AND beats the best single-operand form by the pairness
            # margin. FALSE for noise pairs (best-form |corr| ~0.02-0.2) and lone-dominant-operand pairs, so
            # the per-form materialise in PART B is skipped for the common case.
            if (
                _tc_x0 is not None
                and _tc_x1 is not None
                and length_of(_tc_x0) == _corr_y_cont.shape[0]
                and length_of(_tc_x1) == _corr_y_cont.shape[0]
                and pair_is_tail_concentrated_rankaware(
                    _corr_y_cont,
                    _tc_x0,
                    _tc_x1,
                    min_corr=fe_pair_usability_admission_min_corr,
                    pairness_margin=fe_pair_usability_admission_pairness_margin,
                )
            ):
                # PART B (rank-vs-|corr| DISAGREEMENT): materialise each candidate form's |corr(continuous y)|
                # and ask ``tail_concentration_form_override`` for the form to promote. It returns a form ONLY
                # when the rank-MI leader is NOT the |corr| leader AND their rank-MI gap EXCEEDS the
                # Miller-Madow tie band (a REAL rank lead the usability tie-break cannot already resolve). On
                # the 4 passing F2 profiles + canonical fixtures the ratio is BOTH the rank-MI and |corr|
                # leader (they AGREE), so this returns None -> NO promotion, NO admission change -> byte-
                # identical. Only the true tail-concentration case (spurious rank leader, true |corr| leader)
                # flips it.
                _use_map: dict[Any, Any] = {}
                _score_one_pair_flips(st.var_pairs_perf, _resolve_col, _safe_abs_corr, _use_map)
                # Memoised by raw var key: ``_tc_x0``/``_tc_x1`` (fetched via ``_extval_raw_col`` above) are the SAME raw operands the noise-wrap veto below scores, and either
                # can recur across every admitted pair sharing that var - see ``_raw_operand_abs_corr``.
                _best_single_corr = max(
                    _raw_operand_abs_corr(raw_vars_pair[0]),
                    _raw_operand_abs_corr(raw_vars_pair[1]),
                )
                # ``_mi_band`` is the caller-hoisted, call-invariant tie band (see the per-call hoist comment in ``check_prospective_fe_pairs``) - not recomputed per pair.
                _override_cfg = tail_concentration_form_override(
                    st.var_pairs_perf,
                    _use_map,
                    min_corr=fe_pair_usability_admission_min_corr,
                    pairness_margin=fe_pair_usability_admission_pairness_margin,
                    mi_band=_mi_band,
                    best_single_corr=_best_single_corr,
                )
                if _override_cfg is not None:
                    st.best_config = _override_cfg
                    st.best_mi = float(st.var_pairs_perf.get(_override_cfg, st.best_mi))
                    st._usability_primary = True
                    if not (st._passes_joint_gate or st._prewarp_accept or st._marginal_uplift_accept):
                        st._usability_accept = True
                    if verbose:
                        st.messages.append(
                            f"tail-concentration usability admission: pair {raw_vars_pair} is tail-concentrated "
                            f"(rank-MI collapsed in the bulk, rank leader disagrees with the |corr(y)| leader "
                            f"beyond the tie band); promoted the |corr|-best engineered form "
                            f"(|corr|={_use_map.get(_override_cfg, 0.0):.3f}) as the winner over the spurious "
                            f"rank-MI leader."
                        )
        except Exception as e:
            log_throttle(logger, "pairs_score_usability_accept", logging.WARNING, "usability-acceptance computation failed, defaulting to reject: %s", e)
            st._usability_accept = False
            st._usability_primary = False


def _zerofill_corr_dev(win_dev, _unused_win_host, operand_host) -> float:
    """``_abs_corr_zerofill_njit``-shaped callable that scores the DEVICE winner column against a host operand (the host winner slot is unused)."""
    from ._pairs_abs_corr_gpu import abs_corr_zerofill_fused, abs_corr_zerofill_gpu

    try:
        return abs_corr_zerofill_fused(win_dev, operand_host)  # one launch and one read; the cupy chain below is the reference and the fallback
    except Exception as exc:
        log_throttle(logger, "pairs_zerofill_fused_failed", logging.WARNING, "fused zero-fill |corr| failed (%s: %s); the cupy chain answers", type(exc).__name__, exc)
        return abs_corr_zerofill_gpu(win_dev, operand_host)


def _recomputed_winner_column(st, best_config, vars_transformations, binary_transformations, transformed_vars):
    """The winner's column on the recompute path (no buffer holds it): its binary operator on the operand columns of its transformations, scrubbed and cast to the buffer dtype like the buffered column.

    The vetoes below read the winner's values; without them a pair the buffered path vetoes (a near-noise wrap of a strong operand, a re-wrap of one operand) passed on the recompute path, so the selection
    depended on whether the candidate buffer fitted in free RAM."""
    tp, name = best_config[0], best_config[1]
    a = np.ascontiguousarray(operand_column(transformed_vars, vars_transformations[tp[0]]))
    b = np.ascontiguousarray(operand_column(transformed_vars, vars_transformations[tp[1]]))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        col = np.ascontiguousarray(np.asarray(binary_transformations[name](a, b)).reshape(-1))
    buf = getattr(st, "_col_buf_1d", None)
    if buf is not None:
        col = np.ascontiguousarray(col, dtype=buf.dtype)
    scrub_nonfinite(col)
    return col


def _score_one_pair_step6_wide_fraction_margin(
    st,
    _corr_y_cont,
    final_transformed_vals,
    _this_chunk_deferred,
    _resolve_col,
    _safe_abs_corr,
    vars_transformations,
    _transformed_operand_abs_corr,
    _raw_operand_abs_corr,
    raw_vars_pair,
    _NOISE_WRAP_MIN_OPERAND_CORR,
    _NOISE_WRAP_CORR_COLLAPSE_FRAC,
    verbose,
    transformed_vars,
    binary_transformations=None,
):
    """Step 6 of _score_one_pair: lines starting at ``if (st._passes_joint_gate or st._prewarp_accept or st._marginal_uplift``."""
    if (
        (st._passes_joint_gate or st._prewarp_accept or st._marginal_uplift_accept or st._usability_accept)
        and _corr_y_cont is not None
        and st.best_config is not None
    ):
        try:
            # DEFERRED-float GPU path: score the winner against the target and its operands ON the device (``_win_dev``); the host column is only read
            # when the device path is unavailable.
            _win_dev = (
                getattr(_resolve_col, "device", lambda *_: None)(st.best_config[2]) if (final_transformed_vals is None and _this_chunk_deferred) else None
            )
            _win_vals = None
            _win_corr_dev = None
            if _win_dev is not None:
                _tgt = getattr(_safe_abs_corr, "target", None)
                if _tgt is not None and _tgt[0] is not None:
                    _win_corr_dev = abs_corr_or_none(_win_dev, _tgt[0], _tgt[1])
            _win_has_corr = _win_corr_dev is not None
            _win_corr = _win_corr_dev if _win_has_corr else 0.0
            if not _win_has_corr and (final_transformed_vals is not None or _this_chunk_deferred):
                _win_vals = _resolve_col(st.best_config[2])
                _win_corr = _safe_abs_corr(_win_vals)
                _win_has_corr = True
            elif not _win_has_corr and binary_transformations is not None:  # the recompute path: no buffer holds the winner, so it is recomputed from its config
                _win_vals = _recomputed_winner_column(st, st.best_config, vars_transformations, binary_transformations, transformed_vars)
                _win_corr = _safe_abs_corr(_win_vals)
                _win_has_corr = True
            # Compare against the strongest CLEAN per-operand column the winner actually used: each operand under its CHOSEN unary (``sqr(a)`` for the ``a`` side, not raw
            # ``a`` - raw ``a`` is ~0 corr for an even target like ``exp(-a**2)``), falling back to the raw operand value. This is the genuine single-source signal the wrap
            # is diluting. Memoised by operand key (``_transformed_operand_abs_corr``/``_raw_operand_abs_corr``): the
            # SAME operand recurs across every admitted pair it participates in, so its |corr| is
            # computed once per distinct operand for the whole call rather than once per pair.
            _op_corr = 0.0
            _tp = st.best_config[0]
            _op_corr = _score_one_pair_computed_once_per_distinct(
                _tp, vars_transformations, _op_corr, _transformed_operand_abs_corr, _raw_operand_abs_corr, raw_vars_pair
            )
            if _win_has_corr and _op_corr >= _NOISE_WRAP_MIN_OPERAND_CORR and _win_corr < _op_corr * _NOISE_WRAP_CORR_COLLAPSE_FRAC:
                st._passes_joint_gate = st._prewarp_accept = st._marginal_uplift_accept = False
                st._usability_accept = st._usability_primary = False
                if verbose:
                    st.messages.append(
                        f"noise-wrap corr-collapse veto: winning composite |corr| with target "
                        f"{_win_corr:.3f} collapsed below {_NOISE_WRAP_CORR_COLLAPSE_FRAC:.2f}x the "
                        f"best operand |corr| {_op_corr:.3f}; the pair wraps a clean strong operand with "
                        f"a near-noise operand (binned-MI inflated by an extreme transform) -- rejecting "
                        f"so it cannot displace the clean operand."
                    )

            # DEGENERATE-PAIR (single-operand re-wrap) VETO. The noise-wrap veto above catches a
            # composite whose |corr| with the TARGET collapsed; this catches the dual failure where the
            # composite numerically EQUALS a single one of its own (warped) operands - the other operand's
            # transform collapsed to ~constant so the binary op carries no genuine joint information. Such a
            # "pair" keeps |corr|~=1.0 with that one operand and full target tracking, so the noise-wrap veto
            # never fires, yet it DISPLACES the clean single-source univariate basis (``a__L2``) it re-wraps
            # (``mul(prewarp(b),prewarp(a__L2))`` ~= ``prewarp(a__L2)`` ~= a**2). Compare the winning column
            # to EACH operand's chosen-unary continuous values: if it is ~= ONE operand (|corr| >= 0.999) the
            # pair adds nothing a single warped operand does not - veto so the clean single-source form wins.
            # A genuine 2-var pair (a/b, a*b) sits FAR below 0.999 with EITHER operand and is untouched.
            if (st._passes_joint_gate or st._prewarp_accept or st._marginal_uplift_accept or st._usability_accept) and (
                _win_vals is not None or _win_dev is not None
            ):
                from mlframe.feature_selection.filters._feature_engineering_pairs._pairs_core import _abs_corr_zerofill_njit

                _tp2 = st.best_config[0]
                _max_single_op_corr = 0.0
                if _win_dev is not None:
                    _corr_fn = partial(_zerofill_corr_dev, _win_dev)
                    _max_single_op_corr = _score_one_pair_side(_tp2, vars_transformations, transformed_vars, _corr_fn, None, _max_single_op_corr)
                else:
                    _win_vals_crit = np.asarray(_win_vals, dtype=_crit_np_dtype())
                    _max_single_op_corr = _score_one_pair_side(
                        _tp2, vars_transformations, transformed_vars, _abs_corr_zerofill_njit, _win_vals_crit, _max_single_op_corr
                    )
                if _max_single_op_corr >= _DEGENERATE_PAIR_SINGLE_OPERAND_CORR:
                    st._passes_joint_gate = st._prewarp_accept = st._marginal_uplift_accept = False
                    st._usability_accept = st._usability_primary = False
                    if verbose:
                        st.messages.append(
                            f"degenerate-pair veto: winning composite is numerically ~= a SINGLE warped "
                            f"operand (|corr|={_max_single_op_corr:.4f} >= {_DEGENERATE_PAIR_SINGLE_OPERAND_CORR}); "
                            f"the other operand's transform collapsed to ~constant so the pair adds no genuine "
                            f"joint information -- rejecting so it cannot displace the clean single-source form."
                        )
        except Exception:
            # Load-bearing selection logic (the noise-wrap corr-collapse veto): log rather than swallow
            # silently, so a failure that lets a noise-wrapped pair through is visible at debug level.
            log_throttle(logger, "pairs_score_noise_wrap_veto", logging.WARNING, "noise-wrap corr-collapse veto failed; pair not vetoed", exc_info=True)
