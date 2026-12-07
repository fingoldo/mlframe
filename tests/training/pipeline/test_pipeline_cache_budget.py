"""PipelineCache byte budget = fraction of TOTAL host RAM (clamped to free).

The old "available - 8 GB" budget drifted up to a 64 GB cap and, on a box
where model training itself used 100 GB+, the cache + in-flight float64
transforms overran RAM (OOM at 174 GB). The budget is now a fraction of
TOTAL host RAM (host-predictable, tunable via
train_mlframe_models_suite(pipeline_cache_ram_budget_fraction=...)), still
clamped to currently-available RAM minus a floor.
"""

from __future__ import annotations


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


def test_budget_never_exceeds_available_or_total_fraction(monkeypatch):
    """Budget never exceeds available or total fraction."""
    _clear_env(monkeypatch)
    vm = psutil.virtual_memory()
    for frac in (0.1, 0.4, 0.6):
        b = _resolve_pipeline_cache_budget(frac)
        # Never more than the fraction of total, UNLESS the 2 GiB hard floor exceeds it -- on a
        # small-RAM host (a GitHub Actions macOS runner: 7 GiB total) `total * 0.1 + 1 GiB` is
        # itself under 2 GiB, so the floor legitimately dominates every fraction tested here.
        # Mirrors the very next assertion's own max(2 GiB, ...) pattern; confirmed live (CI run
        # 34703435856): frac=0.1 -> b=2 GiB exactly on that runner, failing the un-floored form.
        assert b <= max(2 * _GiB, int(vm.total * frac) + _GiB), (frac, b)
        # ... and never more than (available - 4 GB floor), unless the
        # 2 GiB hard floor applies.
        assert b <= max(2 * _GiB, vm.available), (frac, b)
        assert b >= 2 * _GiB or b == int(vm.total * frac)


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
