"""Unit + regression tests for the FE/MRMR GPU VRAM absolute-cushion guard (``_fe_gpu_vram``).

Runs WITHOUT a real free GPU: ``cp.cuda.runtime.memGetInfo`` is monkeypatched so the free/total VRAM
is fully controlled, and the cupy-absent path is simulated by making ``import cupy`` raise. So these
tests are deterministic on any host (GPU present or not, contended or idle).
"""

from __future__ import annotations

import builtins
import importlib

import pytest

MOD = "mlframe.feature_selection.filters._fe_gpu_vram"

MB = 1024 * 1024
GB = 1024 * MB


@pytest.fixture()
def vram(monkeypatch):
    """Fresh import of the cushion module with the once-per-process pool flag and the OOM cooldown re-armed each test; the extra free floor is set to 1 GB so the mechanism tests below see a
    cushion (the default is 0: a dispatch is judged from its own bytes, see the tests at the end of the file)."""
    monkeypatch.setenv("MLFRAME_FE_GPU_MIN_FREE_MB", "1024")
    m = importlib.import_module(MOD)
    m._reset_fe_gpu_pool_limit_flag()
    m._reset_gpu_oom_cooldown()
    yield m
    m._reset_fe_gpu_pool_limit_flag()
    m._reset_gpu_oom_cooldown()


def _patch_meminfo(monkeypatch, free_b: int, total_b: int = 4 * GB):
    """Force cupy's memGetInfo to report a chosen (free, total) so the cushion runs without a real GPU."""
    import cupy as cp

    monkeypatch.setattr(cp.cuda.runtime, "memGetInfo", lambda: (int(free_b), int(total_b)))


@pytest.mark.gpu
def test_declines_when_free_below_cushion(monkeypatch, vram):
    """free < 1 GB cushion -> False (route CPU). The core near-full-card regression."""
    pytest.importorskip("cupy")
    _patch_meminfo(monkeypatch, free_b=322 * MB, total_b=4 * GB)  # the observed live wellbore condition
    assert vram.fe_gpu_has_vram_cushion(0) is False
    assert vram.fe_gpu_has_vram_cushion(10 * MB) is False


@pytest.mark.gpu
def test_allows_when_free_minus_needed_meets_cushion(monkeypatch, vram):
    """free - bytes_needed >= cushion -> True (GPU allowed)."""
    pytest.importorskip("cupy")
    _patch_meminfo(monkeypatch, free_b=3 * GB, total_b=4 * GB)
    assert vram.fe_gpu_has_vram_cushion(0) is True
    assert vram.fe_gpu_has_vram_cushion(1 * GB) is True  # 3 - 1 = 2 GB >= 1 GB cushion


@pytest.mark.gpu
def test_declines_when_needed_pushes_below_cushion(monkeypatch, vram):
    """Enough free, but bytes_needed eats the cushion -> False."""
    pytest.importorskip("cupy")
    _patch_meminfo(monkeypatch, free_b=1500 * MB, total_b=4 * GB)  # 1.5 GB free
    import cupy as cp

    class _EmptyPool:
        """Groups tests covering EmptyPool."""
        def free_bytes(self):
            """Free bytes."""
            return 0

        def free_all_blocks(self):
            """Free all blocks."""
            raise AssertionError("must not free blocks when the pool holds none")

    monkeypatch.setattr(cp, "get_default_memory_pool", lambda: _EmptyPool())
    assert vram.fe_gpu_has_vram_cushion(0) is True  # 1.5 GB >= 1 GB
    assert vram.fe_gpu_has_vram_cushion(1 * GB) is False  # 1.5 - 1.0 = 0.5 GB < 1 GB cushion


@pytest.mark.gpu
def test_pool_retained_blocks_released_before_declining(monkeypatch, vram):
    """Regression (2026-07-14 wellbore 100k): memGetInfo counts our own cupy pool's internally-FREE
    (retained) blocks as used -- a batch_pair_mi upload of 0.16GB was rejected at free=0.52GB/4GB while
    the pool held ~3GB of instantly-reusable blocks. The cushion must release the pool's free blocks and
    re-probe before declining, so a stale-pool reading can no longer knock the fit off the GPU path."""
    pytest.importorskip("cupy")
    import cupy as cp

    state = {"freed": False}

    class _FatPool:
        """Groups tests covering FatPool."""
        def free_bytes(self):
            """Free bytes."""
            return 3 * GB

        def free_all_blocks(self):
            """Free all blocks."""
            state["freed"] = True

    def _meminfo():
        # 0.52 GB free before the pool is flushed; 3.5 GB free after (the observed live condition).
        """Returns ``(int(3.5 * GB), 4 * GB) if state['freed'] else (int(0.52 * GB), 4 * GB)``."""
        return (int(3.5 * GB), 4 * GB) if state["freed"] else (int(0.52 * GB), 4 * GB)

    monkeypatch.setattr(cp, "get_default_memory_pool", lambda: _FatPool())
    monkeypatch.setattr(cp.cuda.runtime, "memGetInfo", _meminfo)
    assert vram.fe_gpu_has_vram_cushion(int(0.16 * GB)) is True
    assert state["freed"] is True


@pytest.mark.gpu
def test_pool_flush_still_declines_when_genuinely_full(monkeypatch, vram):
    """After the pool flush the card is STILL near-full (another process owns the memory) -> decline."""
    pytest.importorskip("cupy")
    import cupy as cp

    state = {"freed": False}

    class _SmallPool:
        """Groups tests covering SmallPool."""
        def free_bytes(self):
            """Free bytes."""
            return 100 * MB

        def free_all_blocks(self):
            """Free all blocks."""
            state["freed"] = True

    def _meminfo():
        """Returns ``(620 * MB, 4 * GB) if state['freed'] else (520 * MB, 4 * GB)``."""
        return (620 * MB, 4 * GB) if state["freed"] else (520 * MB, 4 * GB)

    monkeypatch.setattr(cp, "get_default_memory_pool", lambda: _SmallPool())
    monkeypatch.setattr(cp.cuda.runtime, "memGetInfo", _meminfo)
    assert vram.fe_gpu_has_vram_cushion(int(0.16 * GB)) is False
    assert state["freed"] is True


@pytest.mark.gpu
def test_env_override_min_free_mb(monkeypatch, vram):
    """MLFRAME_FE_GPU_MIN_FREE_MB tightens/loosens the absolute floor."""
    pytest.importorskip("cupy")
    _patch_meminfo(monkeypatch, free_b=1500 * MB, total_b=8 * GB)  # big card so tiny-fraction doesn't clamp
    monkeypatch.setenv("MLFRAME_FE_GPU_MIN_FREE_MB", "2048")  # require 2 GB
    assert vram.fe_gpu_has_vram_cushion(0) is False  # 1.5 GB < 2 GB
    # The decline above armed the GPU11-13 OOM cooldown; this test immediately changes the SCENARIO
    # (a looser env floor) rather than repeating a doomed call, so it must get a fresh probe, not the
    # cooldown's short-circuit.
    vram._reset_gpu_oom_cooldown()
    monkeypatch.setenv("MLFRAME_FE_GPU_MIN_FREE_MB", "512")  # require 0.5 GB
    assert vram.fe_gpu_has_vram_cushion(0) is True  # 1.5 GB >= 0.5 GB


def test_permissive_when_cupy_import_fails(monkeypatch, vram):
    """No cupy (non-GPU host) -> permissive True so those hosts are entirely unaffected."""
    real_import = builtins.__import__

    def _fake_import(name, *a, **k):
        """Fake import."""
        if name == "cupy" or name.startswith("cupy."):
            raise ImportError("simulated: cupy unavailable")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", _fake_import)
    assert vram.fe_gpu_has_vram_cushion(0) is True
    assert vram.fe_gpu_has_vram_cushion(10 * GB) is True


@pytest.mark.gpu
def test_fails_closed_when_memgetinfo_raises(monkeypatch, vram):
    """A probe error means free memory is unknown: refuse the GPU path rather than upload blind."""
    pytest.importorskip("cupy")
    import cupy as cp

    def _boom():
        """Always raises ``RuntimeError('simulated memGetInfo failure')``."""
        raise RuntimeError("simulated memGetInfo failure")

    monkeypatch.setattr(cp.cuda.runtime, "memGetInfo", _boom)
    assert vram.fe_gpu_has_vram_cushion(0) is False


@pytest.mark.gpu
def test_ensure_pool_limit_idempotent(monkeypatch, vram):
    """set_limit is called exactly ONCE per process (idempotent once-flag), with fraction= kwarg."""
    pytest.importorskip("cupy")
    import cupy as cp

    calls = []

    class _FakePool:
        """Groups tests covering FakePool."""
        def set_limit(self, size=None, fraction=None):
            """Set limit."""
            calls.append((size, fraction))

    monkeypatch.setattr(cp, "get_default_memory_pool", lambda: _FakePool())
    _patch_meminfo(monkeypatch, free_b=3 * GB, total_b=4 * GB)

    assert vram.ensure_fe_gpu_pool_limit() is True
    assert vram.ensure_fe_gpu_pool_limit() is False  # second call is a no-op
    assert vram.ensure_fe_gpu_pool_limit() is False
    assert len(calls) == 1
    # the requested 0.6 (the cushion check releases the pool's cached blocks before it declines, so the free memory at install no longer caps the pool)
    assert calls[0][0] is None and calls[0][1] == pytest.approx(0.6)
    # the former cap from the free memory at install stays available: 3 GB of 4 GB free leaves (3 - 1) / 4 = 0.5 with the 1 GB cushion
    calls.clear()
    vram._reset_fe_gpu_pool_limit_flag()
    monkeypatch.setenv("MLFRAME_FE_GPU_POOL_CAP_FROM_FREE", "1")
    assert vram.ensure_fe_gpu_pool_limit() is True
    assert calls[0][1] == pytest.approx(0.5)


@pytest.mark.gpu
def test_ensure_pool_limit_env_fraction(monkeypatch, vram):
    """MLFRAME_FE_GPU_POOL_FRACTION overrides the cap fraction."""
    pytest.importorskip("cupy")
    import cupy as cp

    calls = []

    class _FakePool:
        """Groups tests covering FakePool."""
        def set_limit(self, size=None, fraction=None):
            """Set limit."""
            calls.append(fraction)

    monkeypatch.setattr(cp, "get_default_memory_pool", lambda: _FakePool())
    _patch_meminfo(monkeypatch, free_b=3 * GB, total_b=4 * GB)
    monkeypatch.setenv("MLFRAME_FE_GPU_POOL_FRACTION", "0.4")
    assert vram.ensure_fe_gpu_pool_limit() is True
    assert calls == [pytest.approx(0.4)]


def test_ensure_pool_limit_noop_without_cupy(monkeypatch, vram):
    """No cupy -> ensure returns False (nothing to cap), never raises."""
    real_import = builtins.__import__

    def _fake_import(name, *a, **k):
        """Fake import."""
        if name == "cupy" or name.startswith("cupy."):
            raise ImportError("simulated: cupy unavailable")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", _fake_import)
    assert vram.ensure_fe_gpu_pool_limit() is False


# ================================================================================================
# Joint pool-cap / cushion bound (2026-07-09 fix): pool_cap + cushion must never exceed total VRAM,
# by construction, on ANY card size -- not just empirically fine on the 4 GB reference card.
# ================================================================================================


@pytest.mark.gpu
def test_pool_cap_plus_cushion_never_exceeds_total_on_small_card(monkeypatch, vram):
    """Regression sensor for the self-conflicting-arithmetic bug: on a small (1.5 GB) card the OLD
    independently-chosen fractions (0.6 pool + up-to-0.5-of-total cushion) summed past 100% of total
    VRAM. The fix must clamp the effective pool fraction so pool_cap_bytes + cushion_bytes <= total_b."""
    pytest.importorskip("cupy")
    import cupy as cp

    calls = []

    class _FakePool:
        """Groups tests covering FakePool."""
        def set_limit(self, size=None, fraction=None):
            """Set limit."""
            calls.append(fraction)

    monkeypatch.setattr(cp, "get_default_memory_pool", lambda: _FakePool())
    total_b = int(1.5 * GB)  # small card: old formula's cushion term alone would be 0.5*total = 0.75 GB
    _patch_meminfo(monkeypatch, free_b=int(1.2 * GB), total_b=total_b)
    # requested default fraction 0.6 would, under the OLD formula, coexist with a 0.5*total cushion
    # (0.6 + 0.5 = 1.1 > 1.0 of total) -- self-conflicting regardless of workload.
    assert vram.ensure_fe_gpu_pool_limit() is True
    assert len(calls) == 1
    effective_frac = calls[0]
    cushion_b = vram._cushion_bytes(total_b)
    pool_cap_bytes = effective_frac * total_b
    assert pool_cap_bytes + cushion_b <= total_b + 1, (  # +1 tolerates float rounding
        f"pool_cap({pool_cap_bytes}) + cushion({cushion_b}) exceeds total({total_b}) -- the two mechanisms are not jointly bounded"
    )


@pytest.mark.gpu
def test_pool_cap_unaffected_on_large_card(monkeypatch, vram):
    """On a normal-sized card (well above the cushion's clamp point) the requested fraction is honoured
    unchanged -- the joint bound must not needlessly tighten a card that was never at risk."""
    pytest.importorskip("cupy")
    import cupy as cp

    calls = []

    class _FakePool:
        """Groups tests covering FakePool."""
        def set_limit(self, size=None, fraction=None):
            """Set limit."""
            calls.append(fraction)

    monkeypatch.setattr(cp, "get_default_memory_pool", lambda: _FakePool())
    _patch_meminfo(monkeypatch, free_b=8 * GB, total_b=16 * GB)
    assert vram.ensure_fe_gpu_pool_limit() is True
    # the requested 0.6 whatever was free at install (half of the card here)
    assert calls == [pytest.approx(0.6)]
    # with the former cap from the free memory: (8 - 1) / 16 = 0.4375
    calls.clear()
    vram._reset_fe_gpu_pool_limit_flag()
    monkeypatch.setenv("MLFRAME_FE_GPU_POOL_CAP_FROM_FREE", "1")
    assert vram.ensure_fe_gpu_pool_limit() is True
    assert calls == [pytest.approx(0.4375)]


@pytest.mark.gpu
def test_pool_cap_honours_the_requested_fraction_on_an_empty_card(monkeypatch, vram):
    """With nearly the whole card free at install, the requested fraction is the cap (the free-memory bound does not bite)."""
    pytest.importorskip("cupy")
    import cupy as cp

    calls = []

    class _FakePool:
        """Records the requested limit."""

        def set_limit(self, size=None, fraction=None):
            """Record the fraction."""
            calls.append(fraction)

    monkeypatch.setattr(cp, "get_default_memory_pool", lambda: _FakePool())
    _patch_meminfo(monkeypatch, free_b=int(15.5 * GB), total_b=16 * GB)
    assert vram.ensure_fe_gpu_pool_limit() is True
    assert calls == [pytest.approx(0.6)]


def test_cushion_bytes_shared_by_both_mechanisms(vram):
    """Both the per-dispatch cushion gate and the pool-cap must agree on the SAME cushion definition: the extra free floor of the knob, no share of the card."""
    assert vram._cushion_bytes(4 * GB) == vram._min_free_mb() * MB
    assert vram._cushion_bytes(16 * GB) == vram._min_free_mb() * MB


def test_default_extra_floor_is_zero(monkeypatch):
    """Without the knob nothing is kept free beside what a dispatch needs."""
    monkeypatch.delenv("MLFRAME_FE_GPU_MIN_FREE_MB", raising=False)
    m = importlib.import_module(MOD)
    assert m._cushion_bytes(4 * GB) == 0


@pytest.mark.gpu
def test_default_judges_a_dispatch_from_its_own_bytes(monkeypatch):
    """With 1063 MiB free a 43 MiB dispatch runs (the old fixed gigabyte declined it); a dispatch whose bytes plus the margin (a tenth and 5 MB) exceed the free memory is declined."""
    pytest.importorskip("cupy")
    monkeypatch.delenv("MLFRAME_FE_GPU_MIN_FREE_MB", raising=False)
    m = importlib.import_module(MOD)
    m._reset_fe_gpu_pool_limit_flag()
    m._reset_gpu_oom_cooldown()
    try:
        _patch_meminfo(monkeypatch, free_b=1063 * MB, total_b=4 * GB)
        assert m.fe_gpu_has_vram_cushion(43 * MB, sizing=True) is True
        assert m.fe_gpu_has_vram_cushion(int(1063 * MB / 1.1) - 5 * MB, sizing=True) is True
        assert m.fe_gpu_has_vram_cushion(1000 * MB, sizing=True) is False  # 1000 MB plus a tenth and 5 MB is 1105 MB
    finally:
        m._reset_fe_gpu_pool_limit_flag()
        m._reset_gpu_oom_cooldown()


@pytest.mark.gpu
def test_regression_guard_declines_gpu_at_low_free(monkeypatch, vram):
    """Regression: a real guard (the _cmi_cuda batched-CMI gate) must decline the GPU on a near-full card.

    Pins the wired cushion end-to-end: with free VRAM below the cushion, ``_should_use_cuda`` returns False
    (routes CPU) EVEN for a shape that otherwise passes the size/shared-mem gates. Verifies the cushion is not
    bypassable by MLFRAME_FE_GPU_STRICT (checked before the STRICT override)."""
    pytest.importorskip("cupy")
    from mlframe.feature_selection.filters.info_theory import _cmi_cuda

    # Re-arm any prior GPU-failed poison so the gate is reachable.
    _cmi_cuda.reset_cmi_gpu_circuit_breaker()
    monkeypatch.setattr(_cmi_cuda, "cupy_available", lambda: True)
    _patch_meminfo(monkeypatch, free_b=322 * MB, total_b=4 * GB)  # near-full shared card
    monkeypatch.setenv("MLFRAME_FE_GPU_STRICT", "1")  # STRICT must NOT bypass the cushion

    # A modest shape whose working set easily fits the RELATIVE cap but the card is near-full.
    assert _cmi_cuda._should_use_cuda(n=50_000, p=8, joint_size=64, nbins_x=4, nbins_y=4, nbins_z=4) is False


@pytest.mark.gpu
def test_oom_cooldown_short_circuits_the_internal_probe_without_reprobing(monkeypatch, vram):
    """GPU11-13: once ANY call declines (internal-probe or caller-supplied), a later internal-probe call within
    the cooldown window declines WITHOUT even calling memGetInfo - the shared circuit breaker this entry asked
    for, so dozens of doomed candidates in a row stop paying for a real probe once the first one has failed."""
    pytest.importorskip("cupy")
    import cupy as cp

    _patch_meminfo(monkeypatch, free_b=3 * GB, total_b=4 * GB)
    vram.ensure_fe_gpu_pool_limit()  # pays its OWN one-time memGetInfo probe before we start counting

    probes = []

    def _meminfo():
        """Record a call and report plenty of free VRAM."""
        probes.append(1)
        return (3 * GB, 4 * GB)

    monkeypatch.setattr(cp.cuda.runtime, "memGetInfo", _meminfo)
    assert vram.fe_gpu_has_vram_cushion(0) is True  # primes the probe count
    assert len(probes) == 1

    vram.note_gpu_oom()  # simulate another call site's decline
    assert vram.fe_gpu_has_vram_cushion(0) is False  # short-circuited, no new probe
    assert len(probes) == 1

    vram._reset_gpu_oom_cooldown()
    assert vram.fe_gpu_has_vram_cushion(0) is True  # cooldown cleared: probes again, genuinely allowed
    assert len(probes) == 2


def test_oom_cooldown_never_short_circuits_a_caller_supplied_probe(monkeypatch, vram):
    """The caller-supplied-probe path must stay a pure function of its own free_b/total_b (the no-reprobe
    contract GPU11-4's fix depends on) even while an active cooldown is in effect."""
    vram.note_gpu_oom()
    assert vram.fe_gpu_has_vram_cushion(0, free_b=3 * GB, total_b=4 * GB) is True
    assert vram.fe_gpu_has_vram_cushion(0, free_b=0, total_b=4 * GB) is False


def test_a_decline_notes_the_cooldown_for_other_callers(monkeypatch, vram):
    """A genuine decline (not just note_gpu_oom() called directly) arms the cooldown too."""
    pytest.importorskip("cupy")
    _patch_meminfo(monkeypatch, free_b=100 * MB, total_b=4 * GB)  # well below the cushion
    assert vram.fe_gpu_has_vram_cushion(0) is False
    probes = []
    import cupy as cp

    def _meminfo():
        """Record a call; would otherwise grant."""
        probes.append(1)
        return (3 * GB, 4 * GB)

    monkeypatch.setattr(cp.cuda.runtime, "memGetInfo", _meminfo)
    assert vram.fe_gpu_has_vram_cushion(0) is False  # still in cooldown from the decline above
    assert not probes


def test_supplied_probe_reclaims_the_own_pool_when_that_reaches_the_cushion(monkeypatch, vram):
    """A caller's free figure of 885 MiB is below the 1 GiB cushion, but the pool holds 2 GiB of cached unused blocks: the guard releases them and allows the dispatch; with nothing cached it still declines."""
    released = []
    monkeypatch.setattr(vram, "_own_pool_free_bytes", lambda: 2 * GB)
    monkeypatch.setattr(vram, "_release_own_pool", lambda: released.append(1))
    monkeypatch.setattr(vram, "_relieve_pressure", lambda *a, **k: 0)  # the cache valve has its own tests
    assert vram.fe_gpu_has_vram_cushion(22 * 1024 * 1024, free_b=885 * 1024 * 1024, total_b=4 * GB) is True
    assert released == [1]
    released.clear()
    monkeypatch.setattr(vram, "_own_pool_free_bytes", lambda: 0)
    assert vram.fe_gpu_has_vram_cushion(22 * 1024 * 1024, free_b=885 * 1024 * 1024, total_b=4 * GB) is False
    assert released == []


@pytest.mark.gpu
def test_sizing_refusal_is_silent_and_sets_no_cooldown(monkeypatch, vram, caplog):
    """A batch-size search (``sizing=True``) that is refused is only an answer: no warning, and no shared OOM cooldown that would send another dispatch's real request to the CPU."""
    pytest.importorskip("cupy")
    import logging

    _patch_meminfo(monkeypatch, free_b=2 * GB, total_b=4 * GB)
    with caplog.at_level(logging.WARNING):
        assert vram.fe_gpu_has_vram_cushion(3 * GB, sizing=True) is False
    assert not [r for r in caplog.records if "declined" in r.getMessage()]
    assert vram.fe_gpu_has_vram_cushion(10 * MB) is True  # no cooldown was armed by the sizing refusal


@pytest.mark.gpu
def test_sizing_ignores_another_sites_cooldown(monkeypatch, vram):
    """A sizing probe answers from the device, not from a cooldown another call site armed, so a batch search is not collapsed to one column."""
    pytest.importorskip("cupy")
    _patch_meminfo(monkeypatch, free_b=3 * GB, total_b=4 * GB)
    vram.note_gpu_oom()
    assert vram.fe_gpu_has_vram_cushion(1 * GB) is False
    assert vram.fe_gpu_has_vram_cushion(1 * GB, sizing=True) is True


def test_refusal_names_the_asking_site(vram):
    """The refusal text carries the module:function:line of the dispatch that asked, so a declined GPU path can be traced to its caller."""
    assert ":" in vram._asking_site()
