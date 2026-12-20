"""Every engineered column records the FE step that produced it: ``fe_provenance_.fe_step`` / ``fe_stage`` and ``column_stats_.fe_step``.

Step 0 is the cascades before the first FE step (also the columns that reach the support from a roster without a screening round, such as the hinge basis), step ``k``
the k-th of ``fe_max_steps`` FE steps; a column the support passes add after the FE loop (the unary credit, the retentions) is ``post_steps`` with no step."""

import warnings

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters._fe_group_counts import fe_step_of, note_round_columns, record_fe_step_counts, reset_fe_steps
from mlframe.feature_selection.filters._mrmr_fe_provenance import _step_fields

warnings.filterwarnings("ignore")


class _Est:
    """A bare attribute holder standing in for the fitted estimator."""


class _Recipe:
    """A recipe stub with a name and a kind."""

    def __init__(self, name: str) -> None:
        """Hold ``name`` and a fixed kind."""
        self.name = name
        self.kind = "unary_binary"
        self.extra = None


def test_recorder_assigns_cascade_round_and_step_numbers():
    """Cascade names and round-0 columns get 0, a step's recipes and the next round's new columns get that step, the first sighting wins."""
    est = _Est()
    est._fe_cascade_names_ = ["casc_a"]
    reset_fe_steps(est)
    assert est._fe_cascade_names_ is None
    note_round_columns(est, ["x", "casc_a", "casc_b"], 0)
    record_fe_step_counts(est, 1, 1, [_Recipe("mul(x,y)")])
    note_round_columns(est, ["x", "casc_b", "mul(x,y)", "dcd_r1"], 1)
    record_fe_step_counts(est, 2, 1, [_Recipe("div(mul(x,y),z)")])
    got = fe_step_of(est)
    assert got["casc_a"] == 0 and got["casc_b"] == 0 and got["x"] == 0
    assert got["mul(x,y)"] == 1 and got["dcd_r1"] == 1
    assert got["div(mul(x,y),z)"] == 2  # the last step without a re-screen round is still recorded
    reset_fe_steps(est)  # a later fit without cascades starts empty
    assert fe_step_of(est) == {}


def test_step_fields_of_a_provenance_row():
    """Raw rows say ``raw``; recorded engineered rows give their step and stage; unrecorded ones are ``post_steps``; no record at all leaves both empty."""
    steps = {"c0": 0, "s2": 2}
    assert _step_fields("raw", "a", steps) == {"fe_step": None, "fe_stage": "raw"}
    assert _step_fields("hinge_basis", "c0", steps) == {"fe_step": 0, "fe_stage": "cascade"}
    assert _step_fields("unary_binary_pair", "s2", steps) == {"fe_step": 2, "fe_stage": "fe_step"}
    assert _step_fields("engineered_unknown", "late", steps) == {"fe_step": None, "fe_stage": "post_steps"}
    assert _step_fields("unary_binary_pair", "s2", {}) == {"fe_step": None, "fe_stage": ""}


@pytest.mark.slow
def test_two_step_fit_reports_the_step_of_each_engineered_column():
    """A two-step fit: the pair form of the first FE step reads step 1 in both frames, the cascade columns read 0, raw columns carry no step, and the per-step
    counts of ``fe_step_counts_`` match the per-column record."""
    from mlframe.feature_selection.filters.mrmr import MRMR

    rng = np.random.default_rng(3)
    n = 3000
    X = pd.DataFrame({c: rng.standard_normal(n) for c in "abcdef"})
    y = pd.Series(((X.a * X.b + 0.5 * X.c**2 + 0.2 * rng.standard_normal(n)) > 0.3).astype(int))
    m = MRMR(
        verbose=0, random_seed=0, fe_max_steps=2, dcd_enable=False, build_friend_graph=False, stability_selection_method="classic", retain_artifacts=False,
        fe_hybrid_orth_enable=True,
    )
    m.fit(X, y)
    prov = m.fe_provenance_
    assert str(prov["fe_step"].dtype) == "Int64"
    raw = prov[prov["origin"] == "raw"]
    assert (raw["fe_stage"] == "raw").all() and raw["fe_step"].isna().all()
    eng = prov[prov["origin"] != "raw"]
    assert set(eng["fe_stage"]) <= {"cascade", "fe_step", "post_steps"}
    assert ((eng["fe_stage"] == "cascade") == (eng["fe_step"] == 0).fillna(False)).all()
    stepped = eng[eng["fe_stage"] == "fe_step"]
    assert len(stepped) >= 1 and stepped["fe_step"].between(1, m._fe_steps_executed_).all()
    # the per-step new-column counts and the per-column record agree
    stats = m.column_stats_
    eng_stats = stats[stats["is_engineered"].astype(bool)]
    later_steps = m.fe_step_counts_[1:]
    assert later_steps, "the fit must record at least one FE step after the cascades"
    for row in later_steps:
        assert int((eng_stats["fe_step"] == row["stage"]).sum()) == row["new_columns"], row
    assert stats.loc[~stats["is_engineered"].astype(bool), "fe_step"].isna().all()
    hinge = prov[prov["origin"] == "hinge_basis"]
    assert (hinge["fe_stage"] == "cascade").all()  # hinge columns reach the support from their roster, never through a screening round
