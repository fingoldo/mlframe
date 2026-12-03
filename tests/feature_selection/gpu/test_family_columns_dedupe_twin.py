"""Exact parity of ``_family_columns_dedupe_twin_gpu.partition_hashes_dev`` against the host ``_partition_hashes``."""

import numpy as np
import pytest

from mlframe.feature_selection.filters._family_columns_dedupe import _partition_hashes
from mlframe.feature_selection.filters._family_columns_dedupe_twin_gpu import _cuda_available, partition_hashes_dev

pytestmark = pytest.mark.skipif(not _cuda_available(), reason="no CUDA device")


@pytest.mark.parametrize("seed", [0, 1])
def test_device_matches_host(seed):
    """Device partition hashes match the host _partition_hashes for every column, including a duplicated partition."""
    rng = np.random.default_rng(seed)
    n_codes = 12
    cols = rng.integers(0, n_codes, (40, 3000)).astype(np.int64)
    cols[5] = cols[4] * 1 + 0  # duplicate partition: first-appearance relabelling gives the same hash
    host = _partition_hashes(cols, n_codes)
    dev = np.asarray(partition_hashes_dev(cols, n_codes).get())
    mism = int(np.count_nonzero(dev != host))
    print(f"partition_hashes seed={seed} mismatches={mism}")
    assert mism == 0
