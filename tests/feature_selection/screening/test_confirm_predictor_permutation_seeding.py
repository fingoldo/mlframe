"""Regression tests for mrmr_audit_2026-07-20 findings B-5/B-6/B-7 (all in ``_confirm_predictor.py``):

* B-5 -- ``confirm_candidate``'s marginal-confirmation ``mi_direct``/``mi_direct_gpu`` calls never received a seed, so the CPU branch always drew the identical
  ``base_seed=0`` permutation stream for every candidate regardless of ``ctx.random_seed`` (the GPU branch drew fresh unseeded entropy every call,
  non-reproducible either way). Fixed via a per-candidate ``_marginal_base_seed`` folding both ``random_seed`` and ``hash(X)`` into the seed passed to
  ``mi_direct``.
* B-6 -- ``_fleuret_base_seed`` omitted the candidate's own identity, so every distinct candidate confirmed at the same ``selected_vars`` depth within one
  greedy round drew the IDENTICAL permutation stream for the Fleuret conditional recheck. Fixed by folding ``hash(X)`` into the formula.
* B-7 -- ``mi_direct_gpu``/``mi_direct_gpu_batched``/``mi_direct_gpu_batched_streamed`` had no seed parameter at all; their permutation shuffle was
  unconditionally unseeded ``cp.random.default_rng()``. Fixed by adding an optional ``base_seed`` that seeds the CuPy Generator when given.
"""

from __future__ import annotations

import warnings

import sys

import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore")


def _multi_signal_fixture(seed: int = 0, n: int = 600, n_features: int = 6):
    """Several independently-useful raw features so the confirmation loop runs multiple ``confirm_candidate`` calls within one greedy round."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_features))
    y = (X[:, 0] + X[:, 1] - X[:, 2] > 0).astype(np.int64)
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(n_features)])
    return df, pd.Series(y, name="y")


def _mrmr_kw(random_state, **overrides):
    """Shared MRMR constructor kwargs that reliably exercise the full_npermutations confirm path."""
    kw = dict(
        verbose=0,
        interactions_max_order=1,
        fe_max_steps=0,
        dcd_enable=False,
        cluster_aggregate_enable=False,
        build_friend_graph=False,
        cat_fe_config=None,
        random_seed=random_state,
        use_simple_mode=False,
        full_npermutations=8,
        baseline_npermutations=4,
        max_runtime_mins=1.0,
    )
    kw.update(overrides)
    return kw


class TestB5MarginalConfirmSeedVariesByCandidate:
    """The marginal-confirmation base_seed must not be constant across candidates."""

    def test_marginal_base_seed_varies_across_candidates(self, monkeypatch):
        """Spy on ``mi_direct``'s ``base_seed`` kwarg during a real fit; pre-fix it was never passed
        (always the function default 0) for every candidate -- post-fix it must vary."""
        from mlframe.feature_selection.filters import _confirm_predictor as cp
        from mlframe.feature_selection.filters.mrmr import MRMR

        seen_seeds: list = []
        real_mi_direct = cp.mi_direct

        def _spy_mi_direct(*args, **kwargs):
            """Capture the base_seed kwarg on every call, then delegate to the real function."""
            seen_seeds.append(kwargs.get("base_seed"))
            return real_mi_direct(*args, **kwargs)

        monkeypatch.setattr(cp, "mi_direct", _spy_mi_direct)

        X, y = _multi_signal_fixture()
        MRMR(**_mrmr_kw(random_state=42)).fit(X, y)

        assert seen_seeds, "mi_direct was never called -- fixture did not exercise the confirm path"
        assert all(s is not None for s in seen_seeds), f"base_seed was not threaded through on every call: {seen_seeds}"
        assert len(set(seen_seeds)) > 1, f"base_seed was constant across every candidate (pre-fix behaviour): {seen_seeds}"

    def test_marginal_base_seed_depends_on_random_seed(self, monkeypatch):
        """Two fits differing only in ``random_seed`` must produce a DIFFERENT observed base_seed
        sequence -- pre-fix ``ctx.random_seed`` never reached this call site at all."""
        from mlframe.feature_selection.filters import _confirm_predictor as cp
        from mlframe.feature_selection.filters.mrmr import MRMR

        def _run_and_capture(seed):
            """Run one fit, capturing every base_seed value mi_direct was called with."""
            seen: list = []
            real_mi_direct = cp.mi_direct

            def _spy(*args, **kwargs):
                """Capture the base_seed kwarg on every call, then delegate to the real function."""
                seen.append(kwargs.get("base_seed"))
                return real_mi_direct(*args, **kwargs)

            monkeypatch.setattr(cp, "mi_direct", _spy)
            X, y = _multi_signal_fixture()
            MRMR(**_mrmr_kw(random_state=seed)).fit(X, y)
            monkeypatch.undo()
            return seen

        seeds_a = _run_and_capture(1)
        seeds_b = _run_and_capture(2)
        assert seeds_a, "fixture did not exercise the confirm path"
        assert seeds_a != seeds_b, f"changing random_seed did not change the observed base_seed sequence: {seeds_a} == {seeds_b}"


class TestB5B6ReproducibilityUnderSameSeed:
    """Two fits with the SAME random_seed must produce the identical selection (the whole point of seeding)."""

    def test_same_random_seed_reproducible_selection(self):
        """Fitting twice with the identical random_seed must select the identical feature set."""
        from mlframe.feature_selection.filters.mrmr import MRMR

        X, y = _multi_signal_fixture()
        r1 = MRMR(**_mrmr_kw(random_state=7)).fit(X, y).get_feature_names_out()
        r2 = MRMR(**_mrmr_kw(random_state=7)).fit(X, y).get_feature_names_out()
        assert list(r1) == list(r2), f"same random_seed produced different selections: {list(r1)} vs {list(r2)}"


class TestB7GpuSeedParameterExists:
    """mi_direct_gpu / mi_direct_gpu_batched / mi_direct_gpu_batched_streamed must accept base_seed."""

    def test_mi_direct_gpu_accepts_base_seed_kwarg(self):
        """mi_direct_gpu's signature must expose an optional base_seed kwarg defaulting to None."""
        import inspect
        from mlframe.feature_selection.filters.gpu import mi_direct_gpu

        sig = inspect.signature(mi_direct_gpu)
        assert "base_seed" in sig.parameters, "mi_direct_gpu must accept a base_seed kwarg (mrmr_audit_2026-07-20 B-7)"
        assert sig.parameters["base_seed"].default is None

    def test_mi_direct_gpu_batched_accepts_base_seed_kwarg(self):
        """Both batched GPU variants' signatures must expose an optional base_seed kwarg defaulting to None."""
        import inspect
        from mlframe.feature_selection.filters._gpu_batched import mi_direct_gpu_batched, mi_direct_gpu_batched_streamed

        for fn in (mi_direct_gpu_batched, mi_direct_gpu_batched_streamed):
            sig = inspect.signature(fn)
            assert "base_seed" in sig.parameters, f"{fn.__name__} must accept a base_seed kwarg (mrmr_audit_2026-07-20 B-7)"
            assert sig.parameters["base_seed"].default is None


@pytest.mark.gpu
class TestB7GpuSeedReproducibility:
    """When cupy/CUDA is available, mi_direct_gpu(base_seed=...) must be reproducible across calls."""

    def test_mi_direct_gpu_reproducible_with_same_base_seed(self):
        """Two mi_direct_gpu calls with the identical base_seed must return the identical result."""
        cp = pytest.importorskip("cupy")
        if not cp.cuda.is_available():
            pytest.skip("CUDA not available on this host")
        from mlframe.feature_selection.filters.gpu import mi_direct_gpu

        rng = np.random.default_rng(0)
        n = 2000
        factors_data = np.column_stack(
            [
                rng.integers(0, 4, n),
                (rng.integers(0, 4, n)),
            ]
        ).astype(np.int32)
        r1 = mi_direct_gpu(factors_data, x=(0,), y=(1,), factors_nbins=np.array([4, 4], dtype=np.int64), npermutations=16, base_seed=123)
        r2 = mi_direct_gpu(factors_data, x=(0,), y=(1,), factors_nbins=np.array([4, 4], dtype=np.int64), npermutations=16, base_seed=123)
        assert r1 == r2, f"mi_direct_gpu(base_seed=123) was not reproducible across calls: {r1} != {r2}"


def test_forder_view_without_create_returns_only_an_existing_copy():
    """``create=False`` hands back the copy an earlier caller made for the same matrix, and the matrix itself (no copy made) when there is none."""
    from mlframe.feature_selection.filters.info_theory import _cmi_cuda as cc

    cc.reset_cmi_forder_cache()
    m = np.ascontiguousarray(np.random.default_rng(0).integers(0, 7, (500, 40)).astype(np.int8))
    assert cc._cmi_forder_view(m, create=False) is m
    assert not cc._FORDER_CACHE
    made = cc._cmi_forder_view(m)
    again = cc._cmi_forder_view(m, create=False)
    assert again.flags.f_contiguous and np.shares_memory(again, made) and np.array_equal(again, m)
    other = np.ascontiguousarray(m + 1)
    assert cc._cmi_forder_view(other, create=False) is other
    cc.reset_cmi_forder_cache()


def test_cpu_confirm_never_copies_the_code_matrix_and_selects_the_same(monkeypatch):
    """The CPU marginal confirm reads the fit's column-major copy only when one exists and never makes one (the FE steps' inner fits confirm a candidate or two per matrix, where the
    copy costs more than the strided reads); with the copy turned on or off the fit confirms the same gains and selects the same columns."""
    from mlframe.feature_selection.filters import _confirm_predictor as cp
    from mlframe.feature_selection.filters.info_theory import _cmi_cuda as cc
    from mlframe.feature_selection.filters.info_theory import shared
    from mlframe.feature_selection.filters.mrmr import MRMR

    def run(forder: str):
        """Fit with the F-order copy on or off; the copies alive at each confirm, the results ``mi_direct`` returned, and the selection."""
        monkeypatch.setenv("MLFRAME_CMI_FORDER", forder)
        cc.reset_cmi_forder_cache()
        seen: list = []
        made: list = []
        real, real_view = cp.mi_direct, cc._cmi_forder_view

        def spy(*args, **kwargs):
            """Record the result."""
            out = real(*args, **kwargs)
            seen.append((kwargs.get("x"), tuple(np.round(np.asarray(out, dtype=float), 12))))
            return out

        def view_spy(a, **kwargs):
            """For the confirm's calls: whether the matrix it asked about got a copy it did not have before."""
            if sys._getframe(1).f_code.co_filename.endswith("_confirm_predictor.py"):
                had = any(ref() is a for ref, _ in list(cc._FORDER_CACHE.values()))
                out = real_view(a, **kwargs)
                made.append(not had and any(ref() is a for ref, _ in list(cc._FORDER_CACHE.values())))
                return out
            return real_view(a, **kwargs)

        monkeypatch.setattr(cp, "mi_direct", spy)
        monkeypatch.setattr(cc, "_cmi_forder_view", view_spy)
        monkeypatch.setattr(shared, "cmi_forder_view", view_spy)  # the name the confirm imports at call time
        X, y = _multi_signal_fixture()
        est = MRMR(**_mrmr_kw(random_state=3))
        est._skip_fit_cache = True  # the second fit must not be served from the process-wide fit cache
        names = list(est.fit(X, y).get_feature_names_out())
        monkeypatch.setattr(cp, "mi_direct", real)
        monkeypatch.setattr(cc, "_cmi_forder_view", real_view)
        monkeypatch.setattr(shared, "cmi_forder_view", real_view)
        return seen, names, made

    on, names_on, made_on = run("1")
    off, names_off, _ = run("0")
    assert on and made_on and not any(made_on), "the confirm made a column-major copy of a matrix no screen had copied"
    assert dict(on) == dict(off)  # by candidate: confirms may run on several threads
    assert names_on == names_off
