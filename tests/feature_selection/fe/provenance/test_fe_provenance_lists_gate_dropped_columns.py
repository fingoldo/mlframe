"""``fe_provenance_`` lists every engineered column the FE stages produced, including the ones the accuracy gate dropped.

The accuracy gate runs before the produced-recipes ledger is taken and removes the columns it drops from the recipe registry. The ledger then missed them, so a
hybrid-orth univariate column the gate dropped left no row in ``fe_provenance_`` and the stage read as if it had never fired.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tests.feature_selection.conftest import make_fast_mrmr


def test_hybrid_orth_columns_the_accuracy_gate_dropped_stay_in_provenance():
    """Every column of ``hybrid_orth_candidates_`` (the produced roster) has a ``hybrid_orth`` row, and some of them are not in the output."""
    rng = np.random.default_rng(0)
    n = 2000
    X = pd.DataFrame({f"x{i}": rng.standard_normal(n) for i in range(1, 7)})
    y = pd.Series((0.8 * X.x1 + 0.6 * X.x2 + 0.5 * rng.standard_normal(n) > 0).astype(int), name="y")
    m = make_fast_mrmr(fe_hybrid_orth_enable=True, fe_hybrid_orth_jmim_enable=True).fit(X, y)

    produced = list(m.hybrid_orth_candidates_)
    dropped = [c for c in produced if c not in set(map(str, m.get_feature_names_out()))]
    assert dropped, f"the fixture must produce hybrid-orth columns the fit drops; produced={produced}"
    prov = m.fe_provenance_
    listed = set(map(str, prov.loc[prov["origin"] == "hybrid_orth", "feature_name"]))
    assert set(produced) <= listed, f"produced hybrid-orth columns missing from fe_provenance_: {sorted(set(produced) - listed)}"
