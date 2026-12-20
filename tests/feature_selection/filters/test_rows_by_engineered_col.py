"""``rows_by_engineered_col`` returns the scores rows of the asked engineered columns as dicts, the last row of a repeated name, as the dict comprehension
over ``iterrows`` it replaces did."""

import pandas as pd

from mlframe.feature_selection.filters._fe_frame_ops import rows_by_engineered_col


def test_only_the_asked_rows_last_of_a_repeated_name():
    """The asked names map to their rows (the later of two rows of one name); other names and absent ones are left out."""
    scores = pd.DataFrame(
        {
            "engineered_col": ["a", "b", "c", "a"],
            "source_col": ["x", "y", "z", "x2"],
            "degree": [1, 2, 3, 4],
            "members": [("x",), ("y",), ("z",), ("x", "w")],
        }
    )
    got = rows_by_engineered_col(scores, ["a", "c", "missing"])
    assert set(got) == {"a", "c"}
    assert got["a"]["source_col"] == "x2" and int(got["a"]["degree"]) == 4 and tuple(got["a"]["members"]) == ("x", "w")
    assert got["c"].get("source_col") == "z" and got["c"].get("absent") is None
    reference = {str(r["engineered_col"]): r for _, r in scores.iterrows()}
    for name in got:
        assert {k: reference[name][k] for k in scores.columns} == got[name]


def test_empty_inputs():
    """An empty frame, a frame without the name column or no names give an empty map."""
    assert rows_by_engineered_col(pd.DataFrame(), ["a"]) == {}
    assert rows_by_engineered_col(pd.DataFrame({"x": [1]}), ["a"]) == {}
    assert rows_by_engineered_col(pd.DataFrame({"engineered_col": ["a"]}), []) == {}
