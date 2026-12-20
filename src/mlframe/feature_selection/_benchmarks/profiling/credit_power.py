"""Power of the unary-credit tests under a row cap (``MLFRAME_FE_CREDIT_MAX_ROWS``): how often a faint effect is credited at each cap, and how often pure noise is.

Three synthetic tasks on four uniform columns ``a b c d``, a linear ``a`` plus noise, and one of

* ``form``     a faint nonlinear form of ``b`` (``0.3 sin(2.5 b)``): ``hit`` when any form is credited for ``b``;
* ``product``  a faint product ``effect * sin(c) * log(d)`` with the pair ``(c, d)`` made known to the credit as an engineered pair: ``hit`` when a form of ``c`` or ``d`` is credited;
* ``noise``    nothing: ``hit`` is a FALSE credit of ``b``, ``c`` or ``d``.

Usage: ``python -m mlframe.feature_selection._benchmarks.profiling.credit_power [rows] [caps] [seeds] [effect]`` (defaults 20000, ``20000,5000,3000``, 16, 0.18). One line per (task, cap): the number of seeds
with a hit. Measured 2026-11-29 at 20000 rows, 16 seeds: form 16 / 16 / 16 at 20000 / 5000 / 3000; product 0.18: 7 / 0 / 0, 0.30: 16 / 14 (10000) / 4 (5000) / 1 (3000), 0.45: 16 / 16 / 16 / 8; noise 0 everywhere.
"""

from __future__ import annotations

import os
import sys
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd

warnings.simplefilter("ignore", category=FutureWarning)
warnings.simplefilter("ignore", category=DeprecationWarning)


def _credited(n: int, cap: int, seed: int, kind: str, effect: float) -> "list[str]":
    """The names the credit pass credits on one synthetic frame of ``n`` rows under the row ``cap``."""
    from mlframe.feature_selection.filters import _fe_unary_credit as credit

    rng = np.random.default_rng(seed)
    X = pd.DataFrame({c: rng.uniform(0.5, 3, n) for c in "abcd"})
    y = 1.0 * X.a + rng.standard_normal(n) * 0.5
    if kind == "form":
        y = y + 0.30 * np.sin(2.5 * X.b)
    elif kind == "product":
        y = y + effect * np.sin(X.c) * np.log(X.d)
    os.environ["MLFRAME_FE_CREDIT_MAX_ROWS"] = str(cap)
    pair = SimpleNamespace(src_names=("c", "d"), name="cd_pair", kind="pair")
    stub = SimpleNamespace(
        _engineered_recipes_=[pair], _engineered_features_=[], feature_names_in_=list(X.columns), unary_forms_={}, unary_forms_tied_={}, _unary_credit_soft_=set(), random_seed=seed
    )
    return [name for _, name in credit.credit_unary_forms(stub, X, y.to_numpy(), list(X.columns), seed=seed)]


def _hit(kind: str, names: "list[str]") -> bool:
    """Whether the credited ``names`` count as a hit for the task ``kind``."""
    if kind == "form":
        return any("(b)" in x for x in names)
    if kind == "product":
        return any("(c)" in x or "(d)" in x for x in names)
    return any("(b)" in x or "(c)" in x or "(d)" in x for x in names)


def main(argv: "list[str]") -> None:
    """Print, per task and cap, the number of seeds with a hit."""
    n = int(argv[0]) if argv else 20000
    caps = [int(c) for c in argv[1].split(",")] if len(argv) > 1 else [20000, 5000, 3000]
    seeds = int(argv[2]) if len(argv) > 2 else 16
    effect = float(argv[3]) if len(argv) > 3 else 0.18
    for kind in ("form", "product", "noise"):
        for cap in caps:
            hits = sum(_hit(kind, _credited(n, cap, s, kind, effect)) for s in range(seeds))
            print(f"{kind} cap {cap} hits {hits} of {seeds}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
