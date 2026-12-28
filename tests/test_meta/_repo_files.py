"""One listing of the repository's files for all meta-tests: each file is one ``Path`` object, however many gates list it.

Every gate used to walk ``src`` or ``tests`` by itself. Eighty walks over 12 000 files are about four million calls to the file system and eighty copies of every path,
all held at once by the gates of the shared pass.
"""

from __future__ import annotations

import fnmatch
import functools
import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

from py_ci_shared._core.corpus import one_path

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_DIR = REPO_ROOT / "src" / "mlframe"  # a path, not ``mlframe.__file__``: importing the package takes numpy, numba and 50 MB in every worker


def imported_package_dir() -> Path:
    """The folder that ``import mlframe`` would read, found without importing it."""
    spec = importlib.util.find_spec("mlframe")
    assert spec is not None and spec.origin is not None, "`import mlframe` finds no package"
    return Path(spec.origin).resolve().parent


@functools.cache
def module_from_file(path: Path) -> ModuleType:
    """The module in *path* without the packages above it, for one that needs only the standard library."""
    folder = ModuleType("_read_from_" + "_".join(path.parent.relative_to(REPO_ROOT).parts))  # stands for the package, so that ``from .sibling import`` works
    folder.__path__ = [str(path.parent)]
    sys.modules[folder.__name__] = folder
    spec = importlib.util.spec_from_file_location(f"{folder.__name__}.{path.stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module.__name__] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


@functools.cache
def _tree_files(top: str) -> tuple[str, ...]:
    """The name of every Python file under one top-level folder of the repository, in the order of ``Path``."""
    found = []
    for folder, dirs, names in os.walk(REPO_ROOT / top):
        dirs[:] = [name for name in dirs if name != "__pycache__"]
        found.extend(os.path.join(folder, name) for name in names if name.endswith(".py"))
    return tuple(sorted(found, key=lambda name: os.path.normcase(name).split(os.sep)))


def repo_files(root: Path, pattern: str = "*.py") -> list[Path]:
    """``sorted(root.rglob(pattern))`` for Python files, from the one listing when *root* is part of this repository; a temporary tree of a test is walked anew."""
    try:
        parts = root.relative_to(REPO_ROOT).parts
    except ValueError:
        parts = ()
    if not parts or not pattern.endswith(".py"):
        return sorted(root.rglob(pattern))
    prefix = os.path.join(REPO_ROOT, *parts, "")  # spelled as the listing is, whatever the case of the drive in *root*
    return [one_path(name) for name in _tree_files(parts[0]) if name.startswith(prefix) and fnmatch.fnmatchcase(name[name.rindex(os.sep) + 1 :], pattern)]
