"""Friedman-2 and Friedman-3 beds implement the published latent functions through dedicated basis kinds."""

import numpy as np
import pytest

from mlframe.data.datasets._links import basis_term_value
from mlframe.data.datasets.scenarios._reference import friedman2_spec, friedman3_spec
from mlframe.data.datasets.spec import BasisTerm


def _columns() -> dict:
    """Return four positive columns on the published Friedman ranges."""
    rng = np.random.default_rng(0)
    return {
        "x0": rng.uniform(1.0, 100.0, 50),
        "x1": rng.uniform(40 * np.pi, 560 * np.pi, 50),
        "x2": rng.uniform(0.0, 1.0, 50),
        "x3": rng.uniform(1.0, 11.0, 50),
    }


def test_impedance_matches_published_formula() -> None:
    """sqrt(x0^2 + (x1 x2 - 1/(x1 x3))^2) is reproduced exactly."""
    cols = _columns()
    term = BasisTerm(kind="friedman_impedance", columns=("x0", "x1", "x2", "x3"))
    expected = np.sqrt(cols["x0"] ** 2 + (cols["x1"] * cols["x2"] - 1.0 / (cols["x1"] * cols["x3"])) ** 2)
    np.testing.assert_allclose(basis_term_value(term, cols), expected)


def test_phase_matches_published_formula() -> None:
    """atan((x1 x2 - 1/(x1 x3)) / x0) is reproduced exactly while x0 is positive."""
    cols = _columns()
    term = BasisTerm(kind="friedman_phase", columns=("x0", "x1", "x2", "x3"), weight=2.0)
    expected = 2.0 * np.arctan((cols["x1"] * cols["x2"] - 1.0 / (cols["x1"] * cols["x3"])) / cols["x0"])
    np.testing.assert_allclose(basis_term_value(term, cols), expected)


def test_friedman_kinds_need_four_columns() -> None:
    """A wrong operand count is rejected rather than silently computing another formula."""
    with pytest.raises(ValueError, match="four columns"):
        BasisTerm(kind="friedman_phase", columns=("x0", "x1"))


def test_beds_use_the_published_kinds() -> None:
    """The two beds carry the dedicated kinds and no approximation disclaimer."""
    assert [t.kind for t in friedman2_spec().targets[0].link.basis_terms] == ["friedman_impedance"]
    assert [t.kind for t in friedman3_spec().targets[0].link.basis_terms] == ["friedman_phase"]
    assert "NOT the published" not in friedman2_spec().provenance["purpose"]
