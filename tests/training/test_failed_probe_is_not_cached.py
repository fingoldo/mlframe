"""A probe that failed once is asked again: its fallback is an answer for that call only."""

from __future__ import annotations

import numba

from mlframe.feature_selection.filters import _batch_mi_noise_gate_kernels as kernels
from mlframe.feature_selection.shap_proxied_fs import _shap_proxy_search as search


def _fail(*_args, **_kwargs):
    """A probe that fails."""
    raise RuntimeError("driver is busy")


def test_the_shared_memory_budget_is_queried_again_after_a_failure(monkeypatch):
    """One busy driver used to pin the budget to 0 for the whole process."""
    device = type("Device", (), {"MAX_SHARED_MEMORY_PER_BLOCK": 49152})()
    monkeypatch.setattr(kernels, "_CUDA_SHARED_BYTES_PER_BLOCK", -1)
    monkeypatch.setattr(kernels._nb_cuda, "get_current_device", _fail)
    assert kernels._cuda_shared_mem_per_block() == 0
    monkeypatch.setattr(kernels._nb_cuda, "get_current_device", lambda: device)
    assert kernels._cuda_shared_mem_per_block() == 49152


def test_the_chunk_count_is_resolved_again_after_a_failure(monkeypatch):
    """The fallback of 8 chunks used to stay for the whole process."""
    monkeypatch.setattr(search, "_brute_force_n_chunks_cache", None)
    monkeypatch.setattr(numba, "get_num_threads", _fail)
    assert search._resolve_brute_force_n_chunks() == 8
    monkeypatch.setattr(numba, "get_num_threads", lambda: 16)
    assert search._resolve_brute_force_n_chunks() == 32
