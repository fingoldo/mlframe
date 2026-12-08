"""The batched Fourier legs of ``generate_extra_basis_features`` equal the per-column numpy chain, in value, name order and metadata."""

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters._orthogonal_univariate_fe import _extra_basis_legs_batch as B
from mlframe.feature_selection.filters._orthogonal_univariate_fe._orth_extra_basis_fe_generate import generate_extra_basis_features


def _frame(n=3000, p=6):
    """A float32 frame with a constant column among normal ones."""
    rng = np.random.default_rng(3)
    df = pd.DataFrame(rng.standard_normal((n, p)).astype(np.float32), columns=[f"x{i}" for i in range(p)])
    df["c"] = np.float32(2.5)
    return df


def _reference(df, meta):
    """Each fixed-grid leg by the numpy expression of the per-column code."""
    out = {}
    for name, m in meta.items():
        if m.get("basis") != "fourier" or m.get("arg") == "quadratic" or "power" not in m:
            continue
        x = df[m["src"]].to_numpy()
        xp = x if m["power"] == 1 else np.power(x, m["power"])
        z = (xp - m["lo"]) / max(m["span"], 1e-12)
        ang = 2.0 * np.pi * m["freq"] * z
        out[name] = np.sin(ang) if m["kind"] == "sin" else np.cos(ang)
    return out


@pytest.mark.parametrize("device", [False, True])
def test_batched_legs_equal_numpy_chain(device, monkeypatch):
    """Values agree to float32 sin / cos rounding, constant sources produce no legs, names keep the per-column order."""
    if device:
        pytest.importorskip("cupy")
    monkeypatch.setattr(B, "block_preferred", lambda n: device)
    df = _frame()
    out, meta = generate_extra_basis_features(df, extra_bases=("fourier",), fourier_freqs=(1.0, 2.5), fourier_powers=(1, 2))
    assert not any(k.startswith("c__") for k in out.columns)
    ref = _reference(df, meta)
    assert list(ref) == [c for c in out.columns if c in ref]
    for name, want in ref.items():
        np.testing.assert_allclose(out[name].to_numpy(), want, rtol=0, atol=2e-5)
    srcs = [meta[c]["src"] for c in out.columns if c in meta]
    assert srcs == sorted(srcs, key=lambda s: list(df.columns).index(s))
