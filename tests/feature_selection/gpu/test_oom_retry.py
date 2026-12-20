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


def test_oom_resilient_reruns_an_entry_that_swallows_the_error_into_its_host_fallback(monkeypatch):
    """The entry's fallback ``except`` calls ``reraise_oom``: the decorated entry is repeated with narrowed room, and only its last attempt falls to the host."""
    from mlframe.feature_selection.filters import _oom_retry as R
    from mlframe.feature_selection.filters._device_budget import fit_items

    monkeypatch.setattr(R, "_WAITS", (0.0, 0.0, 0.0))
    seen = []

    @R.oom_resilient
    def entry(fail_times):
        """Device path that blocks by ``fit_items`` and fails ``fail_times`` times; its fallback returns ``None``."""
        try:
            seen.append(fit_items(10**9, 10**6))
            if len(seen) <= fail_times:
                raise cp.cuda.memory.OutOfMemoryError(1, 1)
            return "device"
        except Exception as exc:
            R.reraise_oom(exc)
            return None

    assert entry(2) == "device" and seen[0] > seen[1] > seen[2]
    seen.clear()
    assert entry(10) is None and len(seen) == 3
    assert R.room_scale() == 1.0

def test_nested_oom_resilient_entries_do_not_multiply_the_attempts(monkeypatch):
    """A device step nested in a resilient entry makes one attempt per outer attempt: a persistent out-of-memory costs the outer loop's three attempts, not inner x outer (12 before)."""
    from mlframe.feature_selection.filters import _oom_retry as R

    monkeypatch.setattr(R, "_WAITS", (0.0, 0.0, 0.0))
    device_runs = []

    @R.oom_resilient
    def inner():
        """Device step with no host path of its own: the out-of-memory escapes."""
        device_runs.append(1)
        raise cp.cuda.memory.OutOfMemoryError(1, 1)

    @R.oom_resilient
    def outer():
        """Entry point whose fallback re-raises while an attempt is left, else answers from the host."""
        try:
            return inner()
        except cp.cuda.memory.OutOfMemoryError as exc:
            R.reraise_oom(exc)
            return "host"

    assert outer() == "host"
    assert len(device_runs) == 3, f"{len(device_runs)} device runs; the nested retry loop multiplied the attempts"


def test_a_host_memory_error_inside_a_device_entry_is_retried_after_a_pool_release(monkeypatch):
    """A host ``MemoryError`` (the commit limit, which the pools' idle blocks count against on Windows) is retried like a device out-of-memory: the pools are released and the entry runs again
    with narrowed room before its host fallback."""
    from mlframe.feature_selection.filters import _oom_retry as R

    monkeypatch.setattr(R, "_WAITS", (0.0, 0.0, 0.0))
    released, scales, calls = [], [], []
    monkeypatch.setattr(R, "_release_pools", lambda _cp: released.append(1))
    monkeypatch.setattr(R, "_idle_pool_bytes", lambda: 1 << 30)  # the pools hold idle blocks whose release gives the commit back

    @R.oom_resilient
    def entry():
        """Fail host allocation once, then answer; the fallback ``except`` hands the error to the retry."""
        calls.append(1)
        scales.append(R.room_scale())
        try:
            if len(calls) == 1:
                raise MemoryError("Unable to allocate 9.44 MiB")
            return "device"
        except Exception as exc:
            R.reraise_oom(exc)
            return "host"

    assert entry() == "device"
    assert len(calls) == 2 and released == [1] and scales == [1.0, 0.5]


def test_retry_after_oom_absorbs_a_host_memory_error(monkeypatch):
    """``retry_after_oom`` releases the pools and reruns a step that hit the host commit limit."""
    from mlframe.feature_selection.filters import _oom_retry as R

    monkeypatch.setattr(R, "_WAITS", (0.0, 0.0))
    monkeypatch.setattr(R, "_idle_pool_bytes", lambda: 1 << 30)
    calls = []

    def step():
        """Fail host allocation once, then answer."""
        calls.append(1)
        if len(calls) == 1:
            raise MemoryError("host")
        return 3

    assert R.retry_after_oom(cp, step) == 3 and len(calls) == 2


def test_a_host_memory_error_without_idle_pool_blocks_takes_the_fallback_at_once(monkeypatch):
    """With nothing idle in the pools a release gives no commit back: the entry's own fallback answers on the first attempt, and ``retry_after_oom`` lets the error through."""
    from mlframe.feature_selection.filters import _oom_retry as R

    monkeypatch.setattr(R, "_WAITS", (0.0, 0.0, 0.0))
    monkeypatch.setattr(R, "_idle_pool_bytes", lambda: 0)
    calls = []

    @R.oom_resilient
    def entry():
        """Fail host allocation every time; the fallback ``except`` answers from the host."""
        calls.append(1)
        try:
            raise MemoryError("host")
        except Exception as exc:
            R.reraise_oom(exc)
            return "host"

    assert entry() == "host" and len(calls) == 1

    def step():
        """Fail host allocation."""
        calls.append(1)
        raise MemoryError("host")

    with pytest.raises(MemoryError):
        R.retry_after_oom(cp, step)
    assert len(calls) == 2
