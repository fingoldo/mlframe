"""Remove numba on-disk caches that a changed callee in ANOTHER file has made stale.

numba's ``cache=True`` invalidates a function when its own source file changes, but not when a function it calls lives in a different file and changed: the cached caller keeps the old
callee compiled in and silently runs the old code. This happened in this repository (a split-search change in ``supervised_binning`` never reached the tree in ``_numba_utils_cross_module``).

For every module of a package that defines a ``cache=True`` kernel, a stamp is kept in the package's ``__pycache__``: the hash of the module's own source plus the sources of the sibling
modules it imports (transitively). When the stamp differs from the stored one, the module's ``.nbi`` / ``.nbc`` files are deleted, so numba recompiles it on the next call. Modules whose stamp is
unchanged keep their caches (an edit costs the recompile of the modules that depend on it, not of the whole package).
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
from pathlib import Path

_STAMP_DIR_NAME = "__pycache__"
_STAMP_FILE = "mlframe_numba_dependency_stamps.txt"
_RELATIVE_MODULE_IMPORT = re.compile(r"^\s*from\s+\.+(\w+)\s+import", re.MULTILINE)
# ``from . import b, c`` imports sibling modules as names; the module-form pattern above missed it (audit 29-F17).
_RELATIVE_NAME_IMPORT = re.compile(r"^\s*from\s+\.+\s*import\s+([^\n(]+|\([^)]*\))", re.MULTILINE)


def _unlink_quietly(path: Path) -> None:
    """Delete ``path``; a file another process holds or removed first is left alone (the guard is a convenience)."""
    with contextlib.suppress(OSError):
        path.unlink()


def _defines_cached_kernel(source: str) -> bool:
    """True when the source declares an ``njit`` / ``jit`` with ``cache=True``."""
    return "cache=True" in source and "njit" in source


def _absolute_sibling_imports(source: str, package: str) -> set[str]:
    """Sibling stems imported absolutely: ``from a.<package>.x import``, ``import a.<package>.x`` and ``from a.<package> import x, y`` (53-F8)."""
    pkg = re.escape(package)
    found = set(re.findall(rf"^\s*from\s+(?:\w+\.)*{pkg}\.(\w+)(?:\.\w+)*\s+import", source, re.MULTILINE))
    found |= set(re.findall(rf"^\s*import\s+(?:\w+\.)*{pkg}\.(\w+)", source, re.MULTILINE))
    for names in re.findall(rf"^\s*from\s+(?:\w+\.)*{pkg}\s+import\s+([^\n(]+|\([^)]*\))", source, re.MULTILINE):
        for part in names.strip("()").split(","):
            token = part.strip().split(" ")[0].strip()
            if token:
                found.add(token)
    return found


def _sibling_modules(source: str, known: set[str], package: str = "") -> set[str]:
    """Names of sibling modules of the package imported by relative ``from .x import ...`` / ``from . import x, y`` or (with ``package``) absolute statements."""
    found = set(_RELATIVE_MODULE_IMPORT.findall(source))
    if package:
        found |= _absolute_sibling_imports(source, package)
    for names in _RELATIVE_NAME_IMPORT.findall(source):
        for part in names.strip("()").split(","):
            token = part.strip().split(" ")[0].strip()
            if token:
                found.add(token)
    return {m for m in found if m in known}


def _stamps(package_dir: Path) -> dict[str, str]:
    """``{module: hash of its source and of its transitive sibling imports}`` for the modules that define cached kernels."""
    sources = {p.stem: p.read_text(encoding="utf-8", errors="ignore") for p in package_dir.glob("*.py")}
    known = set(sources)
    deps = {name: _sibling_modules(text, known, package_dir.name) for name, text in sources.items()}
    out: dict[str, str] = {}
    for name, text in sources.items():
        if not _defines_cached_kernel(text):
            continue
        seen: set[str] = set()
        stack = [name]
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            stack.extend(deps.get(cur, ()))
        digest = hashlib.sha256()
        for dep in sorted(seen):
            digest.update(dep.encode())
            digest.update(sources[dep].encode("utf-8", errors="ignore"))
        out[name] = digest.hexdigest()
    return out


def invalidate_stale_numba_caches(package_dir: "str | Path") -> list[str]:
    """Delete the numba cache files of the modules of ``package_dir`` whose dependency stamp changed since the last call; returns the module names cleared (a first call only records the stamps)."""
    package_dir = Path(package_dir)
    cache_dir = package_dir / _STAMP_DIR_NAME
    stamp_path = cache_dir / _STAMP_FILE
    current = _stamps(package_dir)
    previous: dict[str, str] = {}
    if stamp_path.exists():
        for line in stamp_path.read_text(encoding="utf-8").splitlines():
            name, _, digest = line.partition(" ")
            if digest:
                previous[name] = digest
    cleared: list[str] = []
    # numba writes its cache under NUMBA_CACHE_DIR when that is set (every CI workflow sets it), not under __pycache__; clearing only
    # __pycache__ left the stale entries in place and the guard did nothing there. Search both places.
    search_roots = [cache_dir]
    env_cache_dir = os.environ.get("NUMBA_CACHE_DIR", "").strip()
    if env_cache_dir and Path(env_cache_dir).is_dir():
        search_roots.append(Path(env_cache_dir))
    if previous:
        for name, digest in current.items():
            if previous.get(name, digest) != digest and cache_dir.is_dir():
                for root in search_roots:
                    for pattern in (f"{name}.*.nbi", f"{name}.*.nbc"):
                        for stale in root.rglob(pattern):
                            _unlink_quietly(stale)
                cleared.append(name)
    cache_dir.mkdir(exist_ok=True)
    text = "\n".join(f"{name} {digest}" for name, digest in sorted(current.items())) + "\n"
    # Written to a temporary name and renamed over the stamp: another process reads this file, and a crash or a second writer must not leave it truncated
    # (a partial stamp reads as "no change" and would let a stale numba cache survive).
    tmp_path = stamp_path.with_name(f"{stamp_path.name}.{os.getpid()}.tmp")
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, stamp_path)
    except OSError:
        _unlink_quietly(tmp_path)
    return cleared
