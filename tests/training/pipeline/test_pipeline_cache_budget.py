"""PipelineCache byte budget = fraction of TOTAL host RAM (clamped to free).

The old "available - 8 GB" budget drifted up to a 64 GB cap and, on a box where model training itself used 100 GB+, the cache + in-flight float64 transforms
overran RAM (OOM at 174 GB). The budget is now a fraction of TOTAL host RAM (host-predictable, tunable via
train_mlframe_models_suite(pipeline_cache_ram_budget_fraction=...)), still clamped to currently-available RAM minus a floor.
"""

from __future__ import annotations


from types import SimpleNamespace

import psutil

from mlframe.training.strategies import (
    _resolve_pipeline_cache_budget,
)

_GiB = 1024**3


def _clear_env(monkeypatch):
    """Unset both budget knobs for this test (pytest restores them)."""
    for k in ("MLFRAME_PIPELINE_CACHE_BYTES_LIMIT", "MLFRAME_PIPELINE_CACHE_RAM_FRACTION"):
        monkeypatch.delenv(k, raising=False)


def test_absolute_bytes_env_override_wins(monkeypatch):
    """Absolute bytes env override wins."""
    _clear_env(monkeypatch)
    monkeypatch.setenv("MLFRAME_PIPELINE_CACHE_BYTES_LIMIT", "1234567")
    assert _resolve_pipeline_cache_budget(0.4) == 1234567


def _fake_host(monkeypatch, total: int, available: int) -> None:
    """psutil reports a host of ``total`` bytes with ``available`` free, so the budget is checked against known numbers on any runner."""
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(total=total, available=available))


def test_budget_never_exceeds_available_or_total_fraction(monkeypatch):
    """The budget is the fraction of total RAM, capped at the free RAM minus the 16 GiB headroom, and never below zero (no 2 GiB floor overrides the cap)."""
    _clear_env(monkeypatch)
    _fake_host(monkeypatch, 128 * _GiB, 100 * _GiB)
    for frac in (0.1, 0.4, 0.6):
        assert _resolve_pipeline_cache_budget(frac) == min(int(128 * _GiB * frac), 84 * _GiB), frac
    # a 7 GiB host with under 16 GiB free (a GitHub Actions macOS runner) gets no cache rather than a budget that pushes it into swap
    _fake_host(monkeypatch, 7 * _GiB, int(2.7 * _GiB))
    for frac in (0.1, 0.4, 0.6):
        assert _resolve_pipeline_cache_budget(frac) == 0, frac


def test_fraction_env_is_read_when_no_arg(monkeypatch):
    """Fraction env is read when no arg."""
    _clear_env(monkeypatch)
    monkeypatch.setenv("MLFRAME_PIPELINE_CACHE_RAM_FRACTION", "0.05")
    b_env = _resolve_pipeline_cache_budget()
    b_arg = _resolve_pipeline_cache_budget(0.05)
    # Same fraction whether via env or arg (allow tiny availability drift).
    assert abs(b_env - b_arg) <= 1 * _GiB


def test_fraction_clamped_to_sane_band(monkeypatch):
    """Fraction clamped to sane band."""
    _clear_env(monkeypatch)
    # Negative / >0.9 fractions must not crash and stay within the band.
    b_neg = _resolve_pipeline_cache_budget(-1.0)
    b_huge = _resolve_pipeline_cache_budget(5.0)
    vm = psutil.virtual_memory()
    # Negative clamps to a 0 fraction -> 0 budget (no 2 GiB floor: audit 41-F19 removed it so a low-memory host is not pushed into swap).
    assert b_neg == 0
    assert b_huge <= int(vm.total * 0.9) + _GiB
