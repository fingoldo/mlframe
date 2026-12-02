"""The fused device forms of the unary credit agree with the host ``apply_form`` for every candidate form, on columns with NaN, zeros and negative values."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters._unary_credit_stats import CANDIDATES, apply_form, candidate_forms
from mlframe.feature_selection.filters._unary_form_apply_gpu import FAMILY_CODE, apply_forms_dev


def _columns():
    """Four columns: positive, signed, signed with NaN, positive with zeros."""
    rng = np.random.default_rng(11)
    n = 800
    positive = rng.uniform(0.5, 4.0, n)
    signed = rng.standard_normal(n) * 3.0
    with_nan = signed.copy()
    with_nan[::37] = np.nan
    zeros = positive.copy()
    zeros[::11] = 0.0
    return [positive, signed, with_nan, zeros]


@pytest.mark.parametrize("real,rtol", [("double", 1e-12), ("float", 1e-4)])
def test_device_forms_match_the_host_apply_form(real, rtol):
    """Each row of the fused launch is ``apply_form(form, x)``, including the fill of the non-finite outputs and the ``rankgauss`` table."""
    for x in _columns():
        forms = candidate_forms(x, CANDIDATES)
        if not forms:
            continue
        dev = cp.asnumpy(apply_forms_dev(cp.asarray(x), forms, real=real))
        for k, form in enumerate(forms):
            host = apply_form(form, x)
            np.testing.assert_allclose(dev[k], host, rtol=rtol, atol=rtol * 1e-2, equal_nan=True, err_msg=f"form {form.name} variant={form.variant}")


def test_every_family_code_is_exercised_by_the_candidates():
    """The candidate list covers every kernel family, so the parity test above reaches each branch of the kernel."""
    names = {f.name for f in candidate_forms(_columns()[0], CANDIDATES)}
    assert set(FAMILY_CODE) <= names
