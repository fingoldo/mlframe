"""``retry_after_oom`` reruns a step that ran out of device memory and lets a persistent failure through."""

import pytest

cp = pytest.importorskip("cupy")


def test_a_step_that_fails_twice_then_succeeds_returns_its_result(monkeypatch):
    """Two out-of-memory raises are absorbed; the third call's value comes back."""
    from mlframe.feature_selection.filters import _oom_retry as R

    monkeypatch.setattr(R, "_WAITS", (0.0, 0.0, 0.0))
    calls = []

    def step():
        """Raise out-of-memory twice, then answer."""
        calls.append(1)
        if len(calls) < 3:
            raise cp.cuda.memory.OutOfMemoryError(1, 1)
        return 7

    assert R.retry_after_oom(cp, step) == 7 and len(calls) == 3


def test_a_persistent_failure_propagates(monkeypatch):
    """After the waits are spent the last call's error reaches the caller, which then takes its host path."""
    from mlframe.feature_selection.filters import _oom_retry as R

    monkeypatch.setattr(R, "_WAITS", (0.0,))

    def step():
        """Always out of memory."""
        raise cp.cuda.memory.OutOfMemoryError(1, 1)

    with pytest.raises(cp.cuda.memory.OutOfMemoryError):
        R.retry_after_oom(cp, step)


def test_other_errors_are_not_retried():
    """A non-memory error raises at once, once."""
    from mlframe.feature_selection.filters import _oom_retry as R

    calls = []

    def step():
        """Fail with a value error."""
        calls.append(1)
        raise ValueError("x")

    with pytest.raises(ValueError):
        R.retry_after_oom(cp, step)
    assert len(calls) == 1
