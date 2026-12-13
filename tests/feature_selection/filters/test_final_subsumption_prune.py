"""End-of-fit subsumption pass: a column whose target information is already carried by a real compound is dropped, and only that.

The target is y = a**2/b + log(c)*sin(d) + 0.5*w with w independent of everything else. The compound ``u = a**2/b + log(c)*sin(d)`` is the
real compound; a column that re-encodes it is redundant, while ``w`` carries a private term the compound does not span.
"""

import numpy as np

from mlframe.feature_selection.filters._fe_final_subsumption import final_subsumption_prune

N = 4000


def _data(seed=0):
    """Synthetic frame with a compound target and its components."""
    rng = np.random.default_rng(seed)
    a, b, c, d, w = (rng.uniform(0.2, 1.2, N) for _ in range(5))
    u = a**2 / b + np.log(c) * np.sin(d)
    y = u + 0.5 * w + 0.05 * rng.standard_normal(N)
    y_binned = np.digitize(y, np.quantile(y, np.linspace(0.1, 0.9, 9)))
    return {"a": a, "b": b, "c": c, "d": d, "w": w, "u": u, "y": y}, y_binned, y


def test_column_that_reencodes_the_compound_is_dropped():
    """A column that re-encodes the compound term is pruned."""
    data, y_binned, y = _data()
    rng = np.random.default_rng(1)
    candidates = {
        "compound": data["u"] + 0.02 * rng.standard_normal(N),
        "compound_copy": data["u"] + 0.02 * rng.standard_normal(N),
    }
    dropped = final_subsumption_prune(candidates, anchors=["compound"], y_binned=y_binned, y_continuous=y, seed=0)
    assert dropped == ["compound_copy"]


def test_column_with_private_term_is_kept():
    """A column carrying a private term that the compound lacks is kept."""
    data, y_binned, y = _data()
    rng = np.random.default_rng(2)
    candidates = {
        "compound": data["u"] + 0.02 * rng.standard_normal(N),
        "w": data["w"].copy(),
    }
    dropped = final_subsumption_prune(candidates, anchors=["compound"], y_binned=y_binned, y_continuous=y, seed=0)
    assert "w" not in dropped


def test_no_anchor_drops_nothing():
    """With no anchor set, the prune drops no column."""
    data, y_binned, y = _data()
    candidates = {"u": data["u"], "w": data["w"]}
    assert final_subsumption_prune(candidates, anchors=[], y_binned=y_binned, y_continuous=y, seed=0) == []


def test_anchor_is_never_dropped():
    """An anchor column is never pruned, whatever the other columns say."""
    data, y_binned, y = _data()
    candidates = {"compound": data["u"], "other": data["w"]}
    dropped = final_subsumption_prune(candidates, anchors=["compound"], y_binned=y_binned, y_continuous=y, seed=0)
    assert "compound" not in dropped


def test_verdict_does_not_depend_on_candidate_order():
    """The prune verdict is invariant to the order of candidate columns."""
    data, y_binned, y = _data()
    rng = np.random.default_rng(3)
    candidates = {
        "compound": data["u"] + 0.02 * rng.standard_normal(N),
        "compound_copy": data["u"] + 0.02 * rng.standard_normal(N),
        "w": data["w"].copy(),
    }
    forward = final_subsumption_prune(candidates, ["compound"], y_binned, y, seed=0)
    reverse = final_subsumption_prune(dict(reversed(list(candidates.items()))), ["compound"], y_binned, y, seed=0)
    assert set(forward) == set(reverse)


def test_planted_signal_is_not_subsumed_by_many_weak_anchors():
    """A balanced product that explains the target is kept however many weak compounds stand as anchors.

    Conditioning on the joint partition of many anchors leaves about one row per cell, so the conditional information of every column collapses to
    zero and the test would call even the true signal redundant. A verdict without power must keep the column.
    """
    rng = np.random.default_rng(500)
    n = 5000
    a, b = rng.standard_normal(n), rng.standard_normal(n)
    y = (a * b + 0.3 * rng.standard_normal(n) > 0).astype(np.int64)
    decoys = [y + (3.0 + 0.002 * k) * rng.standard_normal(n) for k in range(36)]
    anchors = {f"weak{i}": decoys[3 * i] + decoys[3 * i + 1] - decoys[3 * i + 2] for i in range(10)}
    candidates = {"product": np.cbrt(a) * np.cbrt(b), "noise": rng.standard_normal(n), **anchors}
    dropped = final_subsumption_prune(candidates, list(anchors), y, seed=0)
    assert "product" not in dropped


def _weak_term_beside_two_anchors(seed: int = 101):
    """A binary target driven by two compounds and a weak linear term of a column no compound involves, at 2100 rows."""
    rng = np.random.default_rng(seed)
    n = 2100
    a, b, c, d, w = (rng.standard_normal(n) for _ in range(5))
    anchors = {"add(a,b)": a + b, "add(sin(c),d)": np.sin(2 * c) + d}
    logit = 0.8 * (anchors["add(a,b)"] + anchors["add(sin(c),d)"]) + 0.3 * w
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(np.int64)
    return w, anchors, y


def test_weak_column_the_anchors_do_not_involve_is_kept():
    """A weak linear term of a column outside every compound is kept, although its information given the compounds stays under the floor.

    Two compounds of 10 bins leave about 21 rows per cell, which lifts the permutation floor about 0.01 nats above the null mean, above the whole
    marginal information of the weak term. The test then reads the column as subsumed whether the compounds carry its information or not, and the
    end-of-fit pass must not drop a selected column on that verdict. The plain verdict, without the power check, does drop it.
    """
    from mlframe.feature_selection.filters._fe_retention_subsumption import retention_form_is_subsumed

    w, anchors, y = _weak_term_beside_two_anchors()
    assert retention_form_is_subsumed(cand_continuous=w, incumbent_continuous=list(anchors.values()), y_binned=y, seed=0), "the fixture must sit under the floor"
    dropped = final_subsumption_prune({"w": w, **anchors}, list(anchors), y, seed=0)
    assert "w" not in dropped


def test_underpowered_verdict_is_kept_only_when_asked():
    """The power check at the candidate's own effect size: the numbers of a weak raw column beside three compounds (a kitchen-sink fit at 2100 rows) give a
    subsumed verdict without it and a kept one with it, while a strong column the compounds carry stays subsumed either way."""
    from mlframe.feature_selection.filters._fe_retention_subsumption import RETAIN_FRAC, _verdict_is_subsumed

    weak = dict(cmi=0.2669, floor=0.2685, excess=0.0066, marg_excess=0.0056, retain_frac=RETAIN_FRAC, power_ceiling=0.0582, null_mean=0.2603)
    strong = dict(cmi=0.1683, floor=0.1746, excess=0.0011, marg_excess=0.0596, retain_frac=RETAIN_FRAC, power_ceiling=0.151, null_mean=0.1672)
    assert _verdict_is_subsumed(**weak) and not _verdict_is_subsumed(**weak, keep_underpowered=True)
    assert _verdict_is_subsumed(**strong) and _verdict_is_subsumed(**strong, keep_underpowered=True)
