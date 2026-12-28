"""The shared listing of the repository answers what ``rglob`` answers, from one walk."""

from __future__ import annotations

from py_ci_shared._core.corpus import listings_shared
from tests.test_meta import _repo_files
from tests.test_meta._repo_files import REPO_ROOT, repo_files


def test_it_lists_what_rglob_lists():
    """For a folder of the repository, with either pattern; while a shared pass prepares its checks, a file is the same object in every list."""
    with listings_shared():
        one = repo_files(REPO_ROOT / "tests" / "test_meta")
        assert one and all(a is b for a, b in zip(one, repo_files(REPO_ROOT / "tests" / "test_meta")))
    for root, pattern in ((REPO_ROOT / "tests" / "test_meta", "test_*.py"), (REPO_ROOT / "src" / "mlframe" / "training", "*.py")):
        found = repo_files(root, pattern)
        assert len(found) > 100
        assert found == sorted(root.rglob(pattern))


def test_a_folder_whose_name_starts_like_another_is_not_mixed_in(tmp_path, monkeypatch):
    """``pkg`` is not ``pkg_extra``, and the listing does not leave the folder it was asked for."""
    for name in ("src/pkg/a.py", "src/pkg_extra/b.py"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("", encoding="utf-8")
    monkeypatch.setattr(_repo_files, "REPO_ROOT", tmp_path)
    _repo_files._tree_files.cache_clear()
    try:
        assert repo_files(tmp_path / "src" / "pkg") == [tmp_path / "src" / "pkg" / "a.py"]
    finally:
        _repo_files._tree_files.cache_clear()


def test_a_temporary_tree_is_walked_every_time(tmp_path):
    """A test that writes a file after the first listing sees it in the second."""
    assert repo_files(tmp_path) == []
    (tmp_path / "late.py").write_text("", encoding="utf-8")
    assert repo_files(tmp_path) == [tmp_path / "late.py"]
