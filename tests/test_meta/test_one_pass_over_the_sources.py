"""The shared pass parses each file once for all checks and keeps no tree afterwards."""

from __future__ import annotations

import ast
import gc
import weakref

import pytest

from tests.test_meta._one_pass import OnePass


def _files(tmp_path, count):
    """The files this check reads."""
    paths = []
    for i in range(count):
        path = tmp_path / f"m{i}.py"
        path.write_text(f"x{i} = {i}\n", encoding="utf-8")
        paths.append(path)
    return paths


def test_two_checks_get_one_tree_and_the_tree_is_dropped(tmp_path):
    """Two checks of a file are handed the same tree, and it is gone once the file is done."""
    paths = _files(tmp_path, 3)
    runner = OnePass()
    seen: list[weakref.ref] = []

    def first(path):
        """Keep the tree the first check was handed."""
        tree = ast.parse(path.read_text(encoding="utf-8"))
        gc.collect()
        assert all(ref() is None for ref in seen), "a tree of an earlier file is still alive"
        seen.append(weakref.ref(tree))
        return id(tree)

    def second(path):
        """Keep the tree the second check was handed."""
        return id(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)))

    a = runner.scan(lambda: paths, first)
    b = runner.scan(lambda: paths[1:], second)
    assert [b.results()[p] for p in paths[1:]] == [a.results()[p] for p in paths[1:]]
    assert list(a.results()) == paths
    gc.collect()
    assert seen[-1]() is None


def test_results_follow_the_listing_of_their_own_scan(tmp_path):
    """Each scan reports its files in the order of its own listing."""
    paths = _files(tmp_path, 3)
    runner = OnePass()
    runner.scan(lambda: paths[2:], lambda path: path.stem)
    all_of_them = runner.scan(lambda: paths, lambda path: path.stem)
    assert list(all_of_them.results()) == paths


def test_a_failing_check_fails_only_its_own_scan(tmp_path):
    """A check that raises fails its own scan and leaves the others' results."""
    paths = _files(tmp_path, 2)
    real_parse = ast.parse
    runner = OnePass()

    def boom(path):
        """A check that fails on every file."""
        raise ValueError(path.name)

    bad = runner.scan(lambda: paths, boom)
    good = runner.scan(lambda: paths, lambda path: path.stem)
    assert list(good.results().values()) == ["m0", "m1"]
    with pytest.raises(ValueError, match="m0.py"):
        bad.results()
    assert ast.parse is real_parse
