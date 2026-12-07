"""Host loop against the device path of the JMIM minimum-over-references score, on synthetic codes: ``python jmim_device_bench.py ROWS CANDIDATES REFERENCES``."""

from __future__ import annotations

import sys
import time

import numpy as np


def _inputs(n: int, k: int, r: int, nbins: int = 10, seed: int = 0) -> tuple:
    """Candidate codes, their level counts, a binary target and the reference codes with their level counts."""
    rng = np.random.default_rng(seed)
    eng = [rng.integers(0, nbins, n).astype(np.uint8) for _ in range(k)]
    refs = [rng.integers(0, nbins, n).astype(np.int64) for _ in range(r)]
    y = (rng.random(n) < 0.4).astype(np.int64)
    return eng, [nbins] * k, y, refs, [nbins] * r


def main(n: int, k: int, r: int) -> None:
    """Time both paths, three repeats each, and print the largest score difference."""
    from mlframe.feature_selection.filters import _orthogonal_jmim_fe as J

    eng, eks, y, refs, rks = _inputs(n, k, r)

    def host() -> list:
        """The host loop over the candidates."""
        return [J._jmim_min_score(eng[j].astype(np.int64), eks[j], y, 2, refs, rks, True) for j in range(k)]

    def dev() -> object:
        """The device pass."""
        return J._jmim_scores_device(eng, eks, y, 2, refs, rks)

    J._JMIM_DEVICE_MIN_CELLS = 0
    h = host()
    d = dev()
    for name, fn in (("host", host), ("device", dev)):
        ts = []
        for _ in range(3):
            t = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t)
        print(f"{name} n={n} k={k} refs={r}: " + " ".join(f"{x:.3f}" for x in ts), flush=True)
    print("max abs diff", float(np.max(np.abs(np.asarray(h) - np.asarray(d)))) if d is not None else "device None")


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:4]))
