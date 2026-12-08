"""``default_fingerprint`` survives string arguments; ``read_ktc_regions`` imports one row per region and is idempotent."""

from __future__ import annotations

import numpy as np

from mlframe.utils._param_oracle import ParamOracle
from mlframe.utils._param_oracle_fingerprint import default_fingerprint


def test_string_array_does_not_crash_fingerprint():
    """A numpy 'U' array first argument takes the structural path instead of failing in astype(float64)."""
    fp = default_fingerprint([np.array(["a", "b", "c"])], {})
    assert fp["dtype_kind"] == "O"
    assert fp["n"] == 3


def test_numeric_array_preferred_over_flat_string_argument():
    """A numeric array after a 1-D string list is the fingerprint source."""
    fp = default_fingerprint([["x", "y"], np.ones((10, 2))], {})
    assert (fp["n"], fp["p"]) == (10, 2)
    assert fp["dtype_kind"] == "f"


class _Cache:
    """KernelTuningCache stand-in with two sized regions."""

    def get_regions(self, name):
        """Return two capped regions."""
        return [
            {"n_samples_max": 100, "backend": "njit", "wall_ms": 2.0},
            {"n_samples_max": 1000, "backend": "njit_par", "wall_ms": 3.0},
        ]


def test_ktc_import_is_one_row_per_region_and_idempotent(tmp_path):
    """n_obs=5 lands as one weighted row per region, and a second import adds nothing."""
    oracle = ParamOracle(str(tmp_path / "o.parquet"), param_space={"backend": ["njit", "njit_par"]}, minimize="elapsed_s", mode="inference", min_observations=1)
    kw = dict(param_field="backend", fixed_fp={"p": 1, "dtype_kind": "f"}, cache=_Cache(), fn_name="f", n_obs=5)
    assert oracle.read_ktc_regions("k", **kw) == 10
    rows = oracle.store.read_rows()
    assert len(rows) == 2
    assert {r["n_obs"] for r in rows} == {5}
    assert oracle.read_ktc_regions("k", **kw) == 0
    assert len(oracle.store.read_rows()) == 2
