"""The parse caches of the meta-tests keep what fits in the memory the host has free, and drop everything when it runs short.

The caches held every tree of the corpus for the whole session: 5.2 GB in one process, twice that with two xdist workers, more than the 8 GB some hosts have free.
"""

from __future__ import annotations

import ast
import sys
import types

import pytest

from tests.test_meta import _memory_governor as governor
from tests.test_meta import _shared_ast_cache as cache_module

_GB = 2**30


@pytest.fixture(autouse=True)
def _isolated_governor(monkeypatch):
    """Each test sees a governor with nothing held, no OS answer remembered, and its own list of registered caches."""
    monkeypatch.setattr(governor, "_held", 0)
    monkeypatch.setattr(governor, "_kept_since_check", 0)
    monkeypatch.setattr(governor, "_last_check", float("-inf"))
    monkeypatch.setattr(governor, "_last_available", None)
    monkeypatch.setattr(governor, "_kept_ids", set())
    monkeypatch.setattr(governor, "_clearers", [])
    monkeypatch.delenv("MLFRAME_META_CACHE_MB", raising=False)
    monkeypatch.delenv("PYTEST_XDIST_WORKER_COUNT", raising=False)
    monkeypatch.delenv("MLFRAME_META_ASSUME_FREE_MB", raising=False)
    monkeypatch.setattr(governor, "DEFAULT_CAP_BYTES", 100 * _GB)  # out of the way of the free-memory rules; the cap has its own test


def _free_memory(monkeypatch, available_bytes: int) -> None:
    """Make the OS report ``available_bytes`` of free memory."""
    monkeypatch.setattr(governor, "_available_bytes", lambda: available_bytes)


def test_an_explicit_budget_keeps_until_it_is_full_and_never_evicts(monkeypatch):
    """With ``MLFRAME_META_CACHE_MB=1`` two 300 KB objects do not both fit (half of the megabyte is the own share): the first is kept, the second is refused, and the first stays."""
    monkeypatch.setenv("MLFRAME_META_CACHE_MB", "1")
    assert governor.may_keep(300_000) is True
    assert governor.may_keep(300_000) is False
    assert governor.held_bytes() == 300_000


def test_zero_megabytes_means_no_limit(monkeypatch):
    """``MLFRAME_META_CACHE_MB=0`` keeps everything, as the caches did before the governor."""
    monkeypatch.setenv("MLFRAME_META_CACHE_MB", "0")
    assert all(governor.may_keep(50 * _GB) for _ in range(3))


def test_the_free_memory_is_split_between_the_workers(monkeypatch):
    """3 GB free, 1 GB reserve: one worker may keep a 1.5 GB object, two workers may not (each gets 1 GB)."""
    _free_memory(monkeypatch, 3 * _GB)
    assert governor.may_keep(int(1.5 * _GB)) is True
    monkeypatch.setattr(governor, "_held", 0)
    monkeypatch.setenv("PYTEST_XDIST_WORKER_COUNT", "2")
    assert governor.may_keep(int(1.5 * _GB)) is False


def test_plenty_of_free_memory_does_not_raise_the_cap(monkeypatch):
    """With 64 GB free the caches still stop at the cap, half for the meta-tests and half for py_ci_shared; an explicit budget overrides it."""
    monkeypatch.setattr(governor, "DEFAULT_CAP_BYTES", 512 * 2**20)
    _free_memory(monkeypatch, 64 * _GB)
    assert governor.may_keep(200 * 2**20) is True
    assert governor.may_keep(100 * 2**20) is False
    assert governor.parse_cache_share_mb() == 256
    monkeypatch.setenv("MLFRAME_META_CACHE_MB", "4096")
    assert governor.may_keep(100 * 2**20) is True
    assert governor.parse_cache_share_mb() == 2048


def test_free_memory_below_the_reserve_drops_every_registered_cache(monkeypatch):
    """Under pressure the registered caches are cleared at once, the held count goes back to 0 and the new object is refused."""
    cache = {"a": 1}
    governor.register(cache.clear)
    monkeypatch.setattr(governor, "_held", 10 * _GB)
    _free_memory(monkeypatch, _GB // 2)
    assert governor.may_keep(1000) is False
    assert cache == {}
    assert governor.held_bytes() == 0


def test_a_burst_of_keeps_lowers_the_stale_answer_of_the_os(monkeypatch):
    """The OS is asked once per interval; what was kept since is subtracted, so the budget cannot be overshot between two answers."""
    fake_psutil = types.SimpleNamespace(virtual_memory=lambda: types.SimpleNamespace(available=int(2.2 * _GB)))
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)
    monkeypatch.setattr(governor.time, "monotonic", lambda: 100.0)
    kept = 0
    while governor.may_keep(100 * 2**20):
        kept += 1
        assert kept < 100
    assert 8 <= kept <= 12, "about 1.2 GB of headroom is 12 objects of 100 MB"


def test_the_free_memory_is_asked_of_the_os_at_most_once_per_interval(monkeypatch):
    """Two keeps inside the interval make one ``virtual_memory`` call."""
    calls: list[int] = []

    def virtual_memory():
        """A stand-in for ``psutil.virtual_memory`` that counts its calls."""
        calls.append(1)
        return types.SimpleNamespace(available=8 * _GB)

    monkeypatch.setitem(sys.modules, "psutil", types.SimpleNamespace(virtual_memory=virtual_memory))
    monkeypatch.setattr(governor.time, "monotonic", lambda: 50.0)
    governor.may_keep(10)
    governor.may_keep(10)
    assert len(calls) == 1


def test_the_share_given_to_the_parse_cache_of_py_ci_shared_follows_the_free_memory(monkeypatch):
    """4 GB free, 1 GB reserve, 1 worker: half of 3 GB goes to py_ci_shared's own cache; two workers halve that; an explicit budget wins."""
    _free_memory(monkeypatch, 4 * _GB)
    assert governor.parse_cache_share_mb() == 1536
    monkeypatch.setenv("PYTEST_XDIST_WORKER_COUNT", "2")
    assert governor.parse_cache_share_mb() == 768
    monkeypatch.setenv("MLFRAME_META_CACHE_MB", "400")
    assert governor.parse_cache_share_mb() == 200
    monkeypatch.setenv("MLFRAME_META_CACHE_MB", "0")
    assert governor.parse_cache_share_mb() == 0


def test_a_tree_that_does_not_fit_is_returned_correct_and_not_kept(tmp_path, monkeypatch):
    """With a budget for one tree, the second module is parsed for the caller, equal to a plain parse, and is parsed again on the next ask."""
    from tests.test_meta import conftest as meta_conftest

    monkeypatch.setattr(cache_module, "_SOURCES", {})
    monkeypatch.setattr(cache_module, "_TREES", {})
    monkeypatch.setattr(meta_conftest, "_PARSED", {})
    monkeypatch.setattr(meta_conftest, "_SHARED_IDS", set())
    first_text = "def f(a):\n    return a + 1\n" * 625
    second_text = first_text + "tail = 2\n"
    first, second = tmp_path / "first.py", tmp_path / "second.py"
    first.write_text(first_text, encoding="utf-8")
    second.write_text(second_text, encoding="utf-8")
    monkeypatch.setenv("MLFRAME_META_CACHE_MB", "2")  # own share 1 MB: one tree costs about 0.7 MB, two do not fit
    kept_first = cache_module.parsed_ast(first)  # one-parse-ok: tests the parse cache on tmp files
    refused = cache_module.parsed_ast(second)  # one-parse-ok: tests the parse cache on tmp files
    assert cache_module.parsed_ast(first) is kept_first  # one-parse-ok: tests the parse cache on tmp files
    assert ast.dump(refused) == ast.dump(ast.parse(second_text))  # one-parse-ok: tests the parse cache on tmp files
    assert cache_module.parsed_ast(second) is not refused, "a tree the budget refused is parsed again, not remembered"  # one-parse-ok: tests the parse cache on tmp files
    assert second not in cache_module._TREES


def test_an_assumed_free_memory_shrinks_with_the_growth_of_the_process(monkeypatch):
    """``MLFRAME_META_ASSUME_FREE_MB=3000`` reports 3000 MB free at the first answer, less what the process has grown by since."""
    sizes = iter([100 * 2**20, 100 * 2**20, 600 * 2**20])
    fake = types.SimpleNamespace(Process=lambda: types.SimpleNamespace(memory_info=lambda: types.SimpleNamespace(rss=next(sizes))))
    monkeypatch.setitem(sys.modules, "psutil", fake)
    monkeypatch.setattr(governor, "_first_rss", None)
    monkeypatch.setenv("MLFRAME_META_ASSUME_FREE_MB", "3000")
    times = iter([10.0, 20.0])
    monkeypatch.setattr(governor.time, "monotonic", lambda: next(times))
    assert governor._available_bytes() == 3000 * 2**20
    assert governor._available_bytes() == 2500 * 2**20


def test_a_simulated_small_host_caps_the_code_audit_pool_and_a_real_host_does_not(monkeypatch):
    """The audit pool is sized by py_ci_shared from the real free memory, so a simulation has to cap it itself: 2 GiB free leaves room for one worker."""
    assert governor.audit_workers_cap() is None
    monkeypatch.setenv("MLFRAME_META_ASSUME_FREE_MB", "2048")
    assert governor.audit_workers_cap() == 1
    monkeypatch.setenv("MLFRAME_META_ASSUME_FREE_MB", "9216")
    assert governor.audit_workers_cap() == 4


def test_giving_the_heap_back_shrinks_the_resident_set_and_drops_the_kept_trees():
    """After a heap of freed objects the resident set falls to a fraction of it, and the caches the governor holds are released with it."""
    import ast
    import gc

    import psutil

    trees = [ast.parse("def f(a, b):\n    return [a + i * b for i in range(10)]\n" * 40) for _ in range(4000)]  # one-parse-ok: tests the parse cache on tmp files
    del trees
    gc.collect()
    before = psutil.Process().memory_info().rss
    governor.give_back_heap()
    assert governor.held_bytes() == 0
    assert psutil.Process().memory_info().rss < before * 0.8 or sys.platform != "win32"
