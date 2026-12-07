"""Kernel-tuning-cache dispatch of the JMIM minimum-over-references score: the host loop over the candidates (njit kernel, edge-jobs threads) or the device pass (``_jmim_scores_device``).

The two paths scale differently. The host pays a njit call per (candidate, reference) pair, a fixed cost per call plus a cost per row; the device pays a few launches per reference plus the histogram kernel over
``rows x candidates`` cells. So the crossover is a surface over the row count AND the candidate count, not a single threshold (measured on the development GPU with the 8-thread host loop and the byte-code
histogram kernel v4: 3 candidates x 3 references x 500 rows host 0.1 ms against device 2.4 ms; 10 x 10 x 100000 tie; 5 candidates x 40 references x 100000 rows host 26 ms against device 56 ms; 150 x 5 x 20000 host 26 ms
against device 6 ms; 210 x 107 x 30000 host 435 ms against device 103 ms). The sweep runs the grid ``_SWEEP_ROWS`` x ``_SWEEP_CANDIDATES`` at ``_SWEEP_REFERENCES`` references (both paths do their work once per
reference, so the reference count scales the two alike) and the verdict is looked up per host (fastest variant whose scores agree with the host's), with the measured fallback ``jmim_device_fallback``.
``MLFRAME_JMIM_DEVICE=0|1`` forces the host or the device (a debugging and test override).

GPU-only: without cupy the sweep never runs and ``use_device_jmim`` returns False.
"""

from __future__ import annotations

import logging
import os

import numpy as np

logger = logging.getLogger(__name__)

#: Fallback crossover when the cache has no entry: rows x candidates (the cells of one reference) from which the device is chosen; the sweep refreshes it on every host.
JMIM_DEVICE_FALLBACK_CELLS_PER_REFERENCE = 1_000_000
#: ... and the candidate count from which the host's per-call cost makes the device the choice at any row count.
JMIM_DEVICE_FALLBACK_CANDIDATES = 50
_SWEEP_ROWS = [500, 5_000, 30_000, 100_000]
_SWEEP_CANDIDATES = [5, 20, 80, 210]
_SWEEP_REFERENCES = 40
_NBINS = 10
_SALT = 1


def _sweep_inputs(dims: dict) -> tuple:
    """``(candidate codes, their level counts, target, 2, reference codes, their level counts)`` for ``dims["n_samples"]`` rows and ``dims["n_candidates"]`` candidates."""
    n, k = int(dims["n_samples"]), int(dims["n_candidates"])
    rng = np.random.default_rng(0)
    eng = [rng.integers(0, _NBINS, n).astype(np.uint8) for _ in range(k)]
    refs = [rng.integers(0, _NBINS, n).astype(np.int64) for _ in range(_SWEEP_REFERENCES)]
    y = (rng.random(n) < 0.4).astype(np.int64)
    return (eng, [_NBINS] * k, y, 2, refs, [_NBINS] * _SWEEP_REFERENCES)


def _on_host(value):
    """``value`` with every device array in it (a list of columns or one column) read back to the host: the scoring takes host codes, so a device-resident scenario pays the read-back."""
    if isinstance(value, (list, tuple)):
        return [_on_host(v) for v in value]
    return value.get() if hasattr(value, "__cuda_array_interface__") else value


def _host_variant(eng, eks, y, k_y, refs, rks):
    """The host loop over the candidates, as ``score_features_by_jmim`` runs it without the device."""
    from ._orthogonal_jmim_fe import _jmim_scores_host

    eng, y, refs = _on_host(eng), _on_host(y), _on_host(refs)
    return np.asarray(_jmim_scores_host(eng, eks, y, k_y, refs, rks, True), dtype=np.float64)  # Intentional float64: score statistic


def _device_variant(eng, eks, y, k_y, refs, rks):
    """The device pass over the same candidates."""
    from ._orthogonal_jmim_fe import _jmim_scores_device

    eng, y, refs = _on_host(eng), _on_host(y), _on_host(refs)
    got = _jmim_scores_device(eng, eks, y, k_y, refs, rks)
    if got is None:
        raise RuntimeError("device JMIM unavailable")
    return got


def _run_sweep() -> list:
    """Time the host loop and the device pass over the rows x candidates grid; the device must agree with the host to the summation order."""
    from pyutilz.dev.benchmarking import sweep_backend_grid

    return list(
        sweep_backend_grid(
            {"host": _host_variant, "device": _device_variant},
            {"n_samples": list(_SWEEP_ROWS), "n_candidates": list(_SWEEP_CANDIDATES)},
            _sweep_inputs,
            reference="host",
            repeats=3,
            equiv_rtol=1e-9,
            equiv_atol=1e-12,
        )
    )


def jmim_device_fallback(n_samples: int, n_candidates: int) -> str:
    """Pre-sweep fallback: the device from the measured crossover (cells per reference, or many candidates), else the host."""
    big = int(n_samples) * int(n_candidates) >= JMIM_DEVICE_FALLBACK_CELLS_PER_REFERENCE or int(n_candidates) >= JMIM_DEVICE_FALLBACK_CANDIDATES
    return "device" if big else "host"


try:
    from pyutilz.performance.kernel_tuning.registry import TunerSpec, kernel_tuner

    _SPEC: "TunerSpec | None" = kernel_tuner(
        kernel_name="fe_jmim_device",
        variant_fns=(),  # GPU-only cupy path; covered by salt
        tuner=_run_sweep,
        axes={"n_samples": list(_SWEEP_ROWS), "n_candidates": list(_SWEEP_CANDIDATES)},
        fallback=jmim_device_fallback,
        gpu_capable=True,
        salt=_SALT,
        cli_label="fe_jmim_device",
    )
except Exception as e:
    logger.warning("kernel_tuner spec build for fe_jmim_device failed: %s", e)
    _SPEC = None


def use_device_jmim(n_rows: int, n_candidates: int) -> bool:
    """Whether a scoring of ``n_candidates`` candidates over ``n_rows`` rows runs on the device: env override, else the per-host cache, else the measured fallback."""
    forced = os.environ.get("MLFRAME_JMIM_DEVICE", "").strip()
    if forced in ("0", "1"):
        return forced == "1"
    if _SPEC is None:
        return jmim_device_fallback(n_rows, n_candidates) == "device"
    try:
        # past the swept grid the verdict of its last cell holds (the cache matches only dims inside the grid)
        return str(_SPEC.choose(n_samples=min(int(n_rows), max(_SWEEP_ROWS)), n_candidates=min(int(n_candidates), max(_SWEEP_CANDIDATES)))) == "device"
    except Exception as exc:
        logger.debug("fe_jmim_device: KTC choose() failed, using the fallback: %s", exc)
        return jmim_device_fallback(n_rows, n_candidates) == "device"
