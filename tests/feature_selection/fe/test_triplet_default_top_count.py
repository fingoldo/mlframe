"""The default number of triplet columns per fit is high enough for several independent three-way structures."""
import inspect

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters._orthogonal_triplet_fe import hybrid_orth_mi_triplet_fe
from mlframe.feature_selection.filters.mrmr import MRMR


def test_class_default_is_eight():
    """The constructor default is 8 (2 found only half of four planted triples)."""
    assert inspect.signature(MRMR.__init__).parameters["fe_hybrid_orth_triplet_top_count"].default == 8


def test_four_independent_triples_all_get_a_column():
    """Four disjoint planted triple products over 24 columns: with the default count all four triples are among the emitted columns, with the old count of 2 only two."""
    rng = np.random.default_rng(0)
    n, p = 6000, 24
    X = pd.DataFrame(rng.standard_normal((n, p)), columns=[f"x{i}" for i in range(p)])
    triples = [(3 * k, 3 * k + 1, 3 * k + 2) for k in range(4)]
    y = (sum(X.iloc[:, a] * X.iloc[:, b] * X.iloc[:, c] for a, b, c in triples) + 0.3 * rng.standard_normal(n) > 0).astype(int).to_numpy()

    def found(count):
        """Number of planted triples with an emitted column for this count."""
        _aug, _uni, scores = hybrid_orth_mi_triplet_fe(X, y, top_triplet_count=count, top_triplet_seed_k=12)
        kept = scores[scores["cmi_gain"] > 0].head(count)["engineered_col"].astype(str)
        return sum(any(len(tr) > 0 and all(f"x{i}" in name for i in tr) for name in kept) for tr in triples)

    assert found(8) == 4
    assert found(2) <= 2


def test_seed_pool_is_the_same_when_the_codes_are_made_in_blocks(monkeypatch):
    """The seed pool ranked by I(x; y | strongest) is the same with the raw columns' codes made all at once and three columns at a time."""
    from mlframe.feature_selection.filters import _orthogonal_triplet_fe as T

    rng = np.random.default_rng(1)
    n, p = 4000, 30
    X = pd.DataFrame(rng.standard_normal((n, p)).astype(np.float32), columns=[f"x{i}" for i in range(p)])
    y = ((X["x0"] * X["x1"] * X["x2"] + 0.5 * X["x5"] + 0.3 * rng.standard_normal(n)) > 0).astype(int).to_numpy()
    monkeypatch.setattr(T, "TRIPLET_ENUM_MAX", 0)  # rank instead of enumerating every triple
    empty = pd.DataFrame()
    whole, _ = T._triplet_seed_sources(X, y, None, empty, None, 8, 10)
    blocks: list = []
    real = T._codes_of_columns
    monkeypatch.setattr(T, "_codes_of_columns", lambda X_, names, nb: (blocks.append(len(names)), real(X_, names, nb))[1])
    monkeypatch.setattr(T, "_SEED_CODES_BLOCK_BYTES", 3 * 8 * n)
    blocked, _ = T._triplet_seed_sources(X, y, None, empty, None, 8, 10)
    assert blocked == whole and len(whole) == 8
    assert blocks[0] == 1 and max(blocks[1:]) == 3 and sum(blocks[1:]) == p - 1
