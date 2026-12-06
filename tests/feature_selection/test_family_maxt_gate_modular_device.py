"""The device modular family gate gives the host stream's flags, and its codes never cross the bus as a whole."""

import numpy as np
import pandas as pd
import pytest


def _cuda_device_count() -> int:
    """Number of CUDA devices visible to cupy, 0 when the runtime cannot be queried."""
    try:
        import cupy as cp

        return int(cp.cuda.runtime.getDeviceCount())
    except Exception:
        return 0


def _frame(n: int = 20000, k: int = 24, seed: int = 3):
    """A float32 frame whose column 0 drives the target through its residue modulo 7, the rest noise."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.uniform(0, 100, (n, k)).astype(np.float32), columns=[f"c{i}" for i in range(k)])
    y = ((X["c0"].to_numpy() % 7.0) > 3.5).astype(np.int64)
    flip = rng.random(n) < 0.1
    return X, np.where(flip, 1 - y, y)


@pytest.mark.skipif(_cuda_device_count() == 0, reason="no CUDA device")
@pytest.mark.parametrize("bit_budget", [None, 1 << 20])
def test_device_family_flags_equal_the_host_stream(monkeypatch, bit_budget):
    """Same candidates, same flags as ``family_pass_columns_streamed`` over regenerated host codes; the periodic column's candidates pass, most noise does not.

    ``bit_budget`` caps the bit sets of a group, so the small budget splits the family into several groups that are regenerated for each permutation block."""
    from mlframe.feature_selection.filters import _periodic_fe as P
    from mlframe.feature_selection.filters._family_maxt_gate import FAMILY_MAXT_PERMUTATIONS
    from mlframe.feature_selection.filters._family_maxt_gate_modular_device import family_flags_modular_device
    from mlframe.feature_selection.filters._family_maxt_stream import family_pass_columns_streamed

    monkeypatch.setenv("MLFRAME_MODULAR_CODES_DEVICE", "1")
    if bit_budget is not None:
        from mlframe.feature_selection.filters import _batch_mi_noise_gate_bits as B

        monkeypatch.setattr(B, "_BUDGET_CAP_BYTES", bit_budget)
    X, y = _frame()
    src = list(X.columns)
    periods = (7.0, 5.0)
    nbins, chunk = 10, 8
    names = [P.engineered_name_modular(c, p, op) for c in src for p in periods for op in ("mod", "sin", "cos")]
    got = family_flags_modular_device(X, y, src, periods, nbins, 0, len(names))
    assert got is not None and got.shape == (len(names),)
    chunks = P._ModularChunks(X, src, chunk, periods, nbins, np.int8)
    rows = [(k, min(chunk, len(src) - k * chunk) * 3 * len(periods)) for k in range((len(src) + chunk - 1) // chunk)]
    mats = [P._LazyCandidate(chunks, k, r) for k, count in rows for r in range(count)]
    want = family_pass_columns_streamed(mats, y, 0.01, FAMILY_MAXT_PERMUTATIONS, 0, 192 * 1024 * 1024)
    assert (got == want).all()
    assert got[: 3 * len(periods)].any()  # the periodic source column's candidates pass


@pytest.mark.skipif(_cuda_device_count() == 0, reason="no CUDA device")
def test_device_blocks_equal_the_host_codes(monkeypatch):
    """The device-resident code blocks are the rows ``modular_family_codes_gpu`` copies to the host, value for value."""
    import cupy as cp

    from mlframe.feature_selection.filters._modular_codes_gpu import modular_family_code_blocks_device, modular_family_codes_gpu

    monkeypatch.setenv("MLFRAME_MODULAR_CODES_DEVICE", "1")
    X, _ = _frame(n=6000, k=6)
    periods = (7.0, 3.0)
    _names, host_codes, host_nx = modular_family_codes_gpu(X, list(X.columns), periods, 10)
    blocks = modular_family_code_blocks_device(X, list(X.columns), periods, 10)
    assert blocks is not None
    dev = [(cp.asnumpy(c), nx) for c, nx in blocks]
    assert np.array_equal(np.concatenate([c for c, _ in dev]).astype(np.int16), host_codes, equal_nan=True)
    assert np.array_equal(np.concatenate([nx for _, nx in dev]), host_nx, equal_nan=True)
