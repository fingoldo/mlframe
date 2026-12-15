"""The row-chunk height of ``abs_corr_tiled`` (kernel-tuning choice, ``_abs_corr_tiled_ktc``) changes only how the rows are split: every height gives the same |corr|, and the host twin agrees."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _abs_corr_tiled_gpu as act
from mlframe.feature_selection.filters import _abs_corr_tiled_ktc as ktc


def _inputs(n=30000, m=40, seed=41):
    """A candidate block, the centred target, the column means and the target's sum of squares (the sweep's own input builder)."""
    return ktc._make_inputs({"n_samples": n, "n_cols": m})


@pytest.mark.parametrize("rows", [8, 1000, 1024, 4096, 8192, 16384, 100000])
def test_every_height_gives_the_default_corr(rows):
    """Heights from one tile of rows to one chunk for the whole block: the same |corr| as the default height to the kernel's float group sums."""
    cand, yc, mu, syy = (cp.asarray(a) for a in _inputs())
    ref = act.abs_corr_tiled(cp, cand, yc, mu, syy, rows_per_chunk=act.DEFAULT_ROWS_PER_CHUNK)
    got = act.abs_corr_tiled(cp, cand, yc, mu, syy, rows_per_chunk=rows)
    np.testing.assert_allclose(cp.asnumpy(got), cp.asnumpy(ref), rtol=1e-6, atol=1e-9)


def test_the_host_twin_matches_the_kernel():
    """``abs_corr_host`` (the sweep's reference) gives the kernel's |corr|, the degenerate rule included."""
    cand, yc, mu, syy = _inputs(n=5000, m=36)
    cand[:, 5] = 2.0
    mu = cand.astype(np.float64).mean(axis=0).astype(np.float32)
    got = cp.asnumpy(act.abs_corr_tiled(cp, cp.asarray(cand), cp.asarray(yc), cp.asarray(mu), cp.asarray(syy)))
    want = ktc.abs_corr_host(cand, yc, mu, float(syy[0]))
    assert want[5] == -1.0 and got[5] == -1.0
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-7)


def test_the_tuned_height_is_used_when_none_is_given(monkeypatch):
    """No height given: the kernel-tuning choice decides the grid; no choice keeps the default."""
    seen = []
    real = act._rows_per_chunk
    monkeypatch.setattr(ktc, "tuned_rows_per_chunk", lambda n, m: seen.append((n, m)) or 2048)
    assert act._rows_per_chunk(30000, 40) == 2048 and seen == [(30000, 40)]
    monkeypatch.setattr(ktc, "tuned_rows_per_chunk", lambda n, m: None)
    assert real(30000, 40) == act.DEFAULT_ROWS_PER_CHUNK


@pytest.mark.parametrize("choice, want", [("r2048", 2048), ("host", None), ("rx", None)])
def test_variant_names_parse(choice, want):
    """A height variant parses to its height; the host twin and an unknown name to None (the default stands)."""
    assert ktc._parse(choice) == want
