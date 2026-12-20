"""The objects that hold a side thread of a fit (the streamed collinearity pass, the early honest spec) pickle: the pickle waits for the thread and keeps its outcome, not the thread."""

import pickle

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters._mrmr_degenerate import _PendingCollinearPass
from mlframe.feature_selection.filters._mrmr_fit_impl._fit_impl_stages._honest_spec_early import EarlyHonestSpec


def test_a_pending_collinear_pass_pickles_with_its_verdicts():
    """A pass pickled right after it started is restored with the verdicts its thread returned."""
    restored = pickle.loads(pickle.dumps(_PendingCollinearPass(lambda: {"b": "collinear with a"})))  # nosec B301 -- round-trip of a locally-created, trusted object
    assert restored._thread is None
    assert restored.result() == {"b": "collinear with a"}


def test_a_failed_collinear_pass_pickles_with_its_exception():
    """The exception of a failed pass is the outcome kept through the pickle, for the reader to record."""

    def boom() -> dict:
        """A pass that fails."""
        raise ValueError("no basis")

    out = pickle.loads(pickle.dumps(_PendingCollinearPass(boom))).result()  # nosec B301 -- round-trip of a locally-created, trusted object
    assert isinstance(out, ValueError) and str(out) == "no basis"


def test_an_early_honest_spec_pickles_with_its_outcome():
    """The spec built on the side thread survives the pickle: ``take`` gives the same answer before and after."""
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"a": rng.standard_normal(400), "b": rng.standard_normal(400)})
    y = (frame["a"].to_numpy() > 0).astype(np.int64)
    args = (y, 8, "mdlp")
    early = EarlyHonestSpec(frame, ["a", "b"], args)
    before = early.take(["a", "b"], args)
    restored = pickle.loads(pickle.dumps(early))  # nosec B301 -- round-trip of a locally-created, trusted object
    assert restored._thread is None
    after = restored.take(["a", "b"], args)
    assert before[0] is True and isinstance(before[1], dict)  # the build succeeded, so the pickle carries a real spec
    assert after[0] is True and after[1].keys() == before[1].keys()
    assert restored.take(["b", "a"], args) == (False, None)  # another column order is still refused
