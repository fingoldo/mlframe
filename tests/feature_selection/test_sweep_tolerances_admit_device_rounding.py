"""Host-versus-device kernel-tuning sweeps accept a device variant only within their equivalence tolerance. A tolerance written for a double device result rejects a device
that computes in float32 (the default crit dtype) or with a documented binning trade in every cell, and the tuning cache then keeps the kernel on the host at any size, however
fast the device is. Each sweep here runs its real tuner through a stub that evaluates one grid cell with the tuner's own variants, inputs and tolerance."""

from __future__ import annotations

import numpy as np
import pytest

import pyutilz.dev.benchmarking as bm

cp = pytest.importorskip("cupy")
try:
    _GPU = cp.cuda.runtime.getDeviceCount() > 0
except Exception:  # no driver
    _GPU = False
pytestmark = pytest.mark.skipif(not _GPU, reason="no CUDA device")


def _cell_verdicts(monkeypatch, tuner, cell: dict) -> dict:
    """``{variant: (max diff, tolerance)}`` of every non-reference variant of ``tuner``'s grid sweep at ``cell`` (axis values the sweep's grid holds), with the sweep's own tolerance."""
    seen: dict = {}

    def stub(variants, axes, make_inputs, *, reference=None, equiv_atol=1e-6, equiv_rtol=1e-6, **_kw):
        """Evaluate ``cell`` once per variant against the reference, as the sweep's equivalence gate does."""
        assert cell, "an empty cell checks no axis"
        for k, v in cell.items():
            assert v in axes[k], (k, v, axes[k])
        args = make_inputs(dict(cell))
        ref = reference or next(iter(variants))
        ref_out = variants[ref](*args)
        tol = equiv_atol + equiv_rtol * bm._output_scale(ref_out)
        for name, fn in variants.items():
            if name != ref:
                seen[name] = (bm._max_abs_diff(ref_out, fn(*args)), tol)
        return []

    monkeypatch.setattr(bm, "sweep_backend_grid", stub)
    tuner()
    assert seen, "the tuner ran no device variant"
    return seen


def _assert_within(verdicts: dict) -> None:
    """Every variant within its tolerance."""
    assert verdicts, "no variant was compared"
    for name, (diff, tol) in verdicts.items():
        assert diff <= tol, f"{name}: max diff {diff:.3e} over the sweep tolerance {tol:.3e}"


def test_batch_pair_mi_cupy_passes(monkeypatch):
    """The cupy pair MI (float32 under the default crit dtype; 2.5e-8 from the double host at 500000 rows) passes, as do the other backends."""
    from mlframe.feature_selection.filters import batch_pair_mi_gpu as m

    _assert_within(_cell_verdicts(monkeypatch, m._run_batch_pair_mi_sweep, {"n_samples": m._BPMI_SWEEP_N_SAMPLES[1], "n_pairs": m._BPMI_SWEEP_N_PAIRS_GRID[1]}))


def test_noise_gate_histogram_pair_passes(monkeypatch):
    """The histogram pair of the noise gate rounds its float32 MI apart from the bit-set path (2.8e-8 relative on 74 of 4000 columns) and passes."""
    from mlframe.feature_selection.filters import _batch_mi_noise_gate_bits as m

    cell = {"n_samples": 20000, "n_cols": 4000, "n_classes": 10, "nbins": 16}  # the cell where the old bound failed
    _assert_within(_cell_verdicts(monkeypatch, m._run_sweep, cell))


def test_usability_pool_resident_table_passes(monkeypatch):
    """The resident pool table (float32 candidate block) passes against the double njit table."""
    from mlframe.feature_selection.filters import _usability_pool_resident_ktc as m

    cell = {"n_rows": m._POOLRES_SWEEP_N[0], "npairs": m._POOLRES_SWEEP_NPAIRS[0], "n_combos": m._POOLRES_SWEEP_NCOMBOS[-1]}
    _assert_within(_cell_verdicts(monkeypatch, m._run_pooltable_sweep, cell))


@pytest.mark.parametrize("n", [10_000, 50_000])
def test_gate_grid_device_passes(monkeypatch, n):
    """The rank-binned device gate grid passes against the host scan, whose batch MI may run edge-binned on the device (about 2/n of MI apart)."""
    from mlframe.feature_selection.filters import _resident_candidate_mi_ktc as m

    _assert_within(_cell_verdicts(monkeypatch, m._grid_sweep, {"n_samples": n}))


def test_crit_dtype_tolerance_follows_the_crit_dtype(monkeypatch):
    """The double pair under a double crit dtype, the looser of each pair under float32."""
    from mlframe.feature_selection.filters import _fe_usability_signal as sig
    from mlframe.feature_selection.filters._ktc_fallback import crit_dtype_tolerance

    monkeypatch.setattr(sig, "_crit_np_dtype", lambda: np.float64)
    assert crit_dtype_tolerance(1e-9, 1e-13, f32_rtol=1e-5, f32_atol=1e-6) == (1e-9, 1e-13)
    monkeypatch.setattr(sig, "_crit_np_dtype", lambda: np.float32)
    assert crit_dtype_tolerance(1e-9, 1e-13, f32_rtol=1e-5, f32_atol=1e-6) == (1e-5, 1e-6)
    assert crit_dtype_tolerance(1e-3, 1e-7, f32_rtol=1e-5, f32_atol=1e-6) == (1e-3, 1e-6)


def test_gate_grid_device_takes_device_resident_inputs():
    """The device-born gate grid scores operands, tau grids and labels that already live on the device (the sweep's device-resident scenario): it raised on ``np.asarray`` of a device array and
    the scenario always fell back to the host. The values equal those of the host inputs."""
    from mlframe.feature_selection.filters import _resident_candidate_mi_ktc as m
    from mlframe.feature_selection.filters._ktc_fallback import _everywhere, _to_device

    specs, y = m._grid_inputs({"n_samples": 10_000})
    want = m._grid_device(specs, y)
    got = m._grid_device(*_everywhere((specs, y), _to_device))
    np.testing.assert_array_equal(got, want)


def test_resident_operand_passes_a_device_array_through():
    """A device array comes back as itself in the asked dtype and layout, no host round trip."""
    from mlframe.feature_selection.filters._fe_resident_operands import resident_operand, resident_operands

    d = cp.arange(12, dtype=cp.int32)[::2]
    got = resident_operand(d, "t", dtype=np.int64)
    assert isinstance(got, cp.ndarray) and got.dtype == cp.int64 and got.flags.c_contiguous
    np.testing.assert_array_equal(cp.asnumpy(got), np.arange(12)[::2])
    same = cp.arange(5, dtype=cp.float32)
    assert resident_operand(same, "t") is same
    both = resident_operands([cp.arange(4, dtype=cp.float32), np.arange(4, dtype=np.float32)], dtype=np.float32)
    assert len(both) == 2 and all(isinstance(b, cp.ndarray) for b in both)
    np.testing.assert_array_equal(cp.asnumpy(both[0]), cp.asnumpy(both[1]))


def test_usability_pool_resident_table_takes_device_labels():
    """The resident pool table scores label codes and operands that live on the device (it raised on ``np.ascontiguousarray`` of the labels and the sweep's device-resident scenario fell back to the
    host), equal to the host-input table."""
    from mlframe.feature_selection.filters import _usability_pool_resident_ktc as m
    from mlframe.feature_selection.filters._ktc_fallback import _everywhere, _to_device
    from mlframe.feature_selection.filters._usability_pool_resident import score_pair_combos_table_resident

    args = m._make_pooltable_inputs({"n_rows": 10_000, "npairs": 4, "n_combos": 96})
    want = score_pair_combos_table_resident(*args)
    got = score_pair_combos_table_resident(*_everywhere(args, _to_device))
    assert want is not None and got is not None
    np.testing.assert_array_equal(got, want)
