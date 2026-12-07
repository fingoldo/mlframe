"""Partition-hash KTC entry: four placements, sweep runs in each, the call site equals the serial relabel-and-hash reference."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _family_columns_dedupe_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters._family_columns_dedupe import unique_columns


def _reference(cols):
    """The FNV-1a hash of the first-appearance relabelling of each row, in plain Python."""
    out = []
    for row in cols:
        label, h = {}, 14695981039346656037
        for c in row.tolist():
            h = ((h ^ label.setdefault(c, len(label))) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
        out.append(h)
    return np.asarray(out, dtype=np.uint64)


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_reference_and_relabelled_rows_share_a_hash():
    """Check that call site equals reference and relabelled rows share a hash."""
    cols, n_codes = K._sweep_inputs({"n_samples": 6})
    cols = cols[:, :500]
    got = K.partition_hashes_auto(cols, n_codes)
    assert got.dtype == np.uint64
    np.testing.assert_array_equal(got, _reference(cols))
    assert got[0] == got[1]


def test_unique_columns_groups_the_relabelled_pair():
    """Check that unique columns groups the relabelled pair."""
    cols, _ = K._sweep_inputs({"n_samples": 6})
    keep, inverse = unique_columns(cols[:, :500])
    assert inverse[0] == inverse[1] and len(keep) == 5


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=0.0, atol=0.0, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
