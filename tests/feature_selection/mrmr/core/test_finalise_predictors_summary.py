"""The verbose selection summary of ``_finalise`` reads the screen's predictor log, which DCD swap records share."""

from mlframe.feature_selection.filters._mrmr_fit_impl._finalise import predictors_summary


def test_dcd_swap_records_in_the_predictor_log_are_skipped():
    """Regression: a DCD swap appends ``{"dcd_swap": True, ...}`` (no name, no gain) to the predictor log; the verbose summary indexed ``el['name']`` and every
    verbose fit whose screen swapped an anchor for an aggregate raised KeyError at the very end of the fit."""
    log = [
        {"name": "e1_24", "indices": (24,), "gain": 0.71784},
        {"dcd_swap": True, "anchor": 24, "new_col_idx": 101, "aggregate_name": "_dcd_pc1_e1", "n_members": 11},
        {"dcd_swap": True, "dcd_swap_branch": "member", "anchor": 72, "new_col_idx": 3, "aggregate_name": "", "n_members": 4},
        {"name": "e2_3", "indices": (53,), "gain": 0.25},
    ]
    assert predictors_summary(log) == "e1_24: 0.7178, e2_3: 0.2500"
    assert predictors_summary([]) == "" and predictors_summary(None) == ""
