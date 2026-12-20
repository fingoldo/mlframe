"""Makes numba's on-disk cache notice edits to a kernel's callees in OTHER mlframe source files.

numba stamps a ``cache=True`` kernel's cache index with the mtime and size of the kernel's OWN source file only. A kernel that calls another
``@njit`` function defined in a different file keeps serving the machine code compiled against the callee's old body after the callee is edited,
so the edit silently has no effect until the caller's own file is touched or the cache directory is wiped.

A cache locator installed ahead of numba's own widens that stamp: it appends the (mtime, size) of every mlframe file that the kernel's file reaches
through ``from <mlframe module> import <jit function>`` (followed transitively, re-exports included). Editing a callee file then invalidates exactly
the kernels that depend on it, and nothing else. Kernels reaching a callee through a module attribute (``mod.func``) are not tracked.
"""
from __future__ import annotations

import atexit
import getpass
import hashlib
import os
import re
import tempfile
import threading
from typing import Any, Dict, List, NamedTuple, Optional, Set, Tuple
import logging

logger = logging.getLogger(__name__)

# top-level package name -> its source directory; kernels in tracked packages get the dependency-aware stamp.
_PACKAGES: Dict[str, str] = {"mlframe": os.path.dirname(os.path.abspath(__file__))}
_LOCK = threading.RLock()
_INSTALLED = False


# Decorators at any indent (kernels defined under ``if _NUMBA_AVAILABLE:``) and under a leading-underscore alias (``@_njit``).
_JIT_DECORATOR_RE = re.compile(r"^[ \t]*@(?:\w+\.)*_*(?:njit|jit|vectorize|guvectorize|stencil|cfunc)\b", re.MULTILINE)
_DEF_RE = re.compile(r"^[ \t]*def (\w+)\(", re.MULTILINE)
_FROM_IMPORT_RE = re.compile(r"^[ \t]*from[ \t]+([\w.]+)[ \t]+import[ \t]+(\([^)]*\)|[^\n]*)", re.MULTILINE)
_COMMENT_RE = re.compile(r"#[^\n]*")


class _Import(NamedTuple):
    """One ``from <module> import <name> as <local>`` of an mlframe module."""

    local: str
    name: str
    module: str


class _FileFacts(NamedTuple):
    """Parsed view of one source file: its top-level jit functions and its from-imports of mlframe names."""

    jit_names: frozenset
    imports: Tuple[_Import, ...]


# path -> (stamp, facts); facts are re-derived when the file's stamp moves.
_FACTS: Dict[str, Tuple[Tuple[float, int], _FileFacts]] = {}


#: Facts parsed by an earlier process, kept as JSON in the temp directory under ``MLFRAME_NUMBA_FACTS_CACHE`` (``0`` or empty value after the name turns it off). An entry is used only when the file's
#: (mtime, size) still equals the stored stamp, so an edited file is parsed again and the entry replaced; reading a few hundred sources by regex cost about 0.45 s per process on one subpackage.
_FACTS_FILE_ENV = "MLFRAME_NUMBA_FACTS_CACHE"
_FACTS_ON_DISK: Dict[str, Any] = {}
_FACTS_DISK_LOADED = False
_FACTS_DISK_DIRTY = False


def _user_tag() -> str:
    """The login of the process owner (or its numeric id), so two users of one machine do not share a facts file in the shared temp directory."""
    try:
        return re.sub(r"[^A-Za-z0-9_.-]", "_", getpass.getuser())
    except (KeyError, OSError, ImportError) as _exc:
        logger.debug("login of the process owner unavailable (%s); the facts file is keyed by the process id", type(_exc).__name__)
        return str(os.getpid())


def _facts_file() -> Optional[str]:
    """The JSON file of persisted facts, or None when the persistence is turned off."""
    raw = os.environ.get(_FACTS_FILE_ENV)
    if raw is not None and raw.strip().lower() in ("", "0", "false", "off", "no"):
        return None
    if raw:
        return raw
    tag = hashlib.sha1(_PACKAGES["mlframe"].encode(), usedforsecurity=False).hexdigest()[:12]  # one file per source tree: two checkouts do not share facts
    return os.path.join(tempfile.gettempdir(), f"mlframe_numba_facts_v1_{_user_tag()}_{tag}.json")  # tmp-path-ok: the name carries the login of the process owner


def _load_facts_from_disk() -> None:
    """Read the persisted facts once per process; an unreadable or malformed file is ignored."""
    global _FACTS_DISK_LOADED
    _FACTS_DISK_LOADED = True
    path = _facts_file()
    if path is None:
        return
    try:
        import orjson

        with open(path, "rb") as f:
            data = orjson.loads(f.read())
        if isinstance(data, dict):
            _FACTS_ON_DISK.update(data)
    except (OSError, ValueError) as _exc:
        logger.debug("persisted numba facts not loaded after %s", type(_exc).__name__)


def _save_facts_to_disk() -> None:
    """Write the facts of this process next to those of earlier ones (atomic replace); runs at exit when a file was parsed."""
    path = _facts_file()
    if path is None or not _FACTS_DISK_DIRTY:
        return
    try:
        import orjson

        with _LOCK:
            merged = dict(_FACTS_ON_DISK)
            for fpath, (stamp, facts) in _FACTS.items():
                merged[fpath] = [stamp[0], stamp[1], sorted(facts.jit_names), [list(i) for i in facts.imports]]
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "wb") as f:
            f.write(orjson.dumps(merged))
        os.replace(tmp, path)
    except (OSError, TypeError, ValueError) as _exc:
        logger.debug("numba facts not persisted after %s", type(_exc).__name__)


def _facts_from_disk(path: str, stamp: Tuple[float, int]) -> Optional[_FileFacts]:
    """The persisted facts of ``path`` when its stored (mtime, size) equals ``stamp``."""
    if not _FACTS_DISK_LOADED:
        _load_facts_from_disk()
    entry = _FACTS_ON_DISK.get(path)
    try:
        if entry is None or float(entry[0]) != stamp[0] or int(entry[1]) != stamp[1]:
            return None
        return _FileFacts(frozenset(entry[2]), tuple(_Import(str(i[0]), str(i[1]), str(i[2])) for i in entry[3]))
    except (TypeError, ValueError, IndexError) as _exc:
        logger.debug("persisted numba facts of %s malformed (%s)", path, type(_exc).__name__)
        return None


def _stamp(path: str) -> Optional[Tuple[float, int]]:
    """(mtime, size) of ``path`` or None when it cannot be stat'ed."""
    try:
        st = os.stat(path)
    except OSError as _exc:
        logger.debug("_stamp fell back to its default after %s", type(_exc).__name__)
        return None
    return (st.st_mtime, st.st_size)


def _package_of(path: str) -> Optional[str]:
    """Name of the tracked package whose directory contains ``path``."""
    full = os.path.normcase(os.path.abspath(path))
    for name, root in _PACKAGES.items():
        prefix = os.path.normcase(root)
        if full == prefix or full.startswith(prefix + os.sep):
            return name
    return None


def _module_name_for(path: str) -> str:
    """Dotted module name of a file under a tracked package ('' when outside all of them)."""
    pkg = _package_of(path)
    if pkg is None:
        return ""
    rel = os.path.relpath(os.path.abspath(path), os.path.dirname(_PACKAGES[pkg]))
    name = rel[:-3].replace(os.sep, ".")
    return name[: -len(".__init__")] if name.endswith(".__init__") else name


def _module_path(module: str) -> Optional[str]:
    """Source file of a tracked-package module, resolved without importing it."""
    root = _PACKAGES.get(module.split(".")[0])
    if root is None:
        return None
    base = os.path.join(os.path.dirname(root), *module.split("."))
    for candidate in (base + ".py", os.path.join(base, "__init__.py")):
        if os.path.isfile(candidate):
            return candidate
    return None


def _import_target(module_text: str, module_name: str, is_pkg: bool) -> str:
    """Absolute dotted module a ``from <module_text> import ...`` statement refers to."""
    level = len(module_text) - len(module_text.lstrip("."))
    if not level:
        return module_text
    parts = module_name.split(".")
    base = ".".join(parts[: max(len(parts) - (level - (1 if is_pkg else 0)), 0)])
    rest = module_text[level:]
    return f"{base}.{rest}" if rest else base


def _facts(path: str) -> Optional[_FileFacts]:
    """Facts for ``path`` (memoised on the file stamp); read by regex because parsing every kernel file's AST costs seconds at import."""
    stamp = _stamp(path)
    if stamp is None:
        return None
    with _LOCK:
        cached = _FACTS.get(path)
        if cached is not None and cached[0] == stamp:
            return cached[1]
        persisted = _facts_from_disk(path, stamp)
        if persisted is not None:
            _FACTS[path] = (stamp, persisted)
            return persisted
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                text = f.read()
        except OSError as _exc:
            logger.debug("_facts fell back to its default after %s", type(_exc).__name__)
            return None
        module_name = _module_name_for(path)
        is_pkg = os.path.basename(path) == "__init__.py"
        jit_names = set()
        for deco in _JIT_DECORATOR_RE.finditer(text):
            fn = _DEF_RE.search(text, deco.end())
            if fn is not None:
                jit_names.add(fn.group(1))
        imports: List[_Import] = []
        for m in _FROM_IMPORT_RE.finditer(text):
            target = _import_target(m.group(1), module_name, is_pkg)
            if target.split(".")[0] not in _PACKAGES:
                continue
            for item in _COMMENT_RE.sub("", m.group(2)).strip("() \t\r\n").split(","):
                pieces = item.split()
                if pieces and pieces[0] != "*":
                    imports.append(_Import(pieces[-1], pieces[0], target))
        facts = _FileFacts(frozenset(jit_names), tuple(imports))
        _FACTS[path] = (stamp, facts)
        global _FACTS_DISK_DIRTY
        if not _FACTS_DISK_DIRTY:
            _FACTS_DISK_DIRTY = True
            atexit.register(_save_facts_to_disk)
    return facts


def _resolve_jit(module: str, name: str, seen: Set[Tuple[str, str]]) -> Optional[str]:
    """Source file defining jit function ``name`` as reached through ``module`` (following re-exports), or None."""
    if (module, name) in seen:
        return None
    seen.add((module, name))
    path = _once("module_path", module, _module_path)
    facts = _once("facts", path, _facts) if path is not None else None
    if path is None or facts is None:
        return None
    if name in facts.jit_names:
        return str(path)
    for imp in facts.imports:
        if imp.local == name:
            hit = _resolve_jit(imp.module, imp.name, seen)
            if hit is not None:
                return hit
    return None


_WALK_MEMO: dict = {}  # per-process memo of the module paths, facts and stamps the dependency walks read: the walks of different kernel files share most of
# their files, and each read stat-ed the file again (5190 facts reads and 5546 stats, 1.5 s of a 100000 x 500 fit); sources do not change under a running process
_WALK_MISSING = object()


def _once(kind: str, key: str, fn: Any) -> Any:
    """``fn(key)`` computed once per process for the dependency walks (``clear_dependency_memos`` forgets it)."""
    with _DEPENDENCY_LOCK:
        got = _WALK_MEMO.get((kind, key), _WALK_MISSING)
        if got is _WALK_MISSING:
            got = fn(key)
            _WALK_MEMO[(kind, key)] = got
        return got


_DEPENDENCY_FILES: dict = {}  # per-process memo: numba asks for the dependency list on every kernel cache load, and the walk stats every file each time
_DEPENDENCY_LOCK = threading.RLock()  # one lock across the memo test and its write: the walk runs under it, so a concurrent caller waits instead of duplicating it


def dependency_files(py_file: str) -> List[str]:
    """Other mlframe source files whose jit functions the kernels of ``py_file`` import, transitively (sorted, ``py_file`` excluded)."""
    start = os.path.abspath(py_file)
    with _DEPENDENCY_LOCK:
        memo = _DEPENDENCY_FILES.get(start)
        if memo is not None:
            return list(memo)
        found: Set[str] = set()
        queue = [start]
        visited: Set[str] = set()
        while queue:
            current = queue.pop()
            if current in visited:
                continue
            visited.add(current)
            facts = _once("facts", current, _facts)
            if facts is None:
                continue
            for imp in facts.imports:
                dep = _resolve_jit(imp.module, imp.name, set())
                if dep is not None:
                    dep = os.path.abspath(dep)
                    if dep != start and dep not in found:
                        found.add(dep)
                        queue.append(dep)
        _DEPENDENCY_FILES[start] = sorted(found)
        return list(_DEPENDENCY_FILES[start])


_DEPENDENCY_DIGESTS: dict = {}  # per-process memo of ``dependency_digest``: numba asks for the stamp on every kernel cache load, and each ask stat-ed every dependency file (1048 asks, 2.3 s of a 21 s 10000 x 5 fit)


def clear_dependency_memos() -> None:
    """Forget the per-process dependency lists and digests (a test that edits a dependency file in place, or a session that reloads sources)."""
    with _DEPENDENCY_LOCK:
        _DEPENDENCY_FILES.clear()
        _DEPENDENCY_DIGESTS.clear()
        _WALK_MEMO.clear()


def dependency_digest(py_file: str) -> str:
    """Digest of the (path, mtime, size) of every dependency file of ``py_file``; empty string when there are none. Taken once per process for each file: the sources a running process imports do not change under it,
    and the next process stamps them again."""
    start = os.path.abspath(py_file)
    with _DEPENDENCY_LOCK:
        got = _DEPENDENCY_DIGESTS.get(start)
        if got is not None:
            return str(got)
        deps = dependency_files(py_file)
        if not deps:
            _DEPENDENCY_DIGESTS[start] = ""
            return ""
        h = hashlib.sha1(usedforsecurity=False)
        for dep in deps:
            h.update(f"{_module_name_for(dep)}|{_once('stamp', dep, _stamp)}".encode())
        _DEPENDENCY_DIGESTS[start] = h.hexdigest()
        return str(_DEPENDENCY_DIGESTS[start])


def track_package(name: str, root: str) -> None:
    """Also give kernels under ``root`` (the directory of top-level package ``name``) the dependency-aware stamp."""
    with _LOCK:
        _PACKAGES[name] = os.path.abspath(root)
    with _DEPENDENCY_LOCK:
        _WALK_MEMO.clear()  # module paths are memoised by dotted name, which now resolves under the new root


#: ``(locator class, source directory) -> bool``: whether that numba locator accepted a kernel of a file in that directory. numba's ``from_function`` makes the cache directory and writes a
#: test temp file into it for EVERY kernel (1082 times in a 100000 x 1000 fit, 1.2 s under load, while the device waited); the answer depends only on the class and the directory.
_LOCATOR_OK: "dict[tuple, bool]" = {}


def _inner_locator(base: Any, py_func: Any, py_file: str) -> Any:
    """``base.from_function(py_func, py_file)``, with the directory probe done once per ``(base, directory)``: a known-good pair builds the locator directly, a known-bad one returns ``None``."""
    with _LOCK:
        key = (base, os.path.dirname(os.path.abspath(py_file)))
        ok = _LOCATOR_OK.get(key)
        if ok is None:
            inner = base.from_function(py_func, py_file)
            _LOCATOR_OK[key] = inner is not None
            return inner
        if not ok:
            return None
        return base(py_func, py_file)


def _make_locator_class() -> type:
    """Build the locator class (deferred so importing this module does not import numba)."""
    from numba.core import caching

    class DependencyAwareLocator(caching._CacheLocator):
        """Delegates paths to numba's regular locators but widens the source stamp with the cross-file dependency digest."""

        def __init__(self, inner: Any, py_file: str) -> None:
            self._inner = inner
            self._py_file = py_file

        def get_cache_path(self) -> str:
            """Cache directory chosen by the delegate locator."""
            return str(self._inner.get_cache_path())

        def get_source_stamp(self) -> object:
            """The delegate's (mtime, size) of the kernel's own file plus the digest of its callee files."""
            return (self._inner.get_source_stamp(), dependency_digest(self._py_file))

        def get_disambiguator(self) -> str:
            """Disambiguator chosen by the delegate locator."""
            return str(self._inner.get_disambiguator())

        @classmethod
        def from_function(cls, py_func: Any, py_file: str) -> Optional["DependencyAwareLocator"]:
            """A locator for kernels in mlframe files, wrapping the first regular numba locator that accepts the function."""
            if _package_of(py_file) is None:
                return None
            if not os.path.exists(py_file):
                return None
            # numba before 0.6x names some locators with a leading underscore (_UserProvidedCacheLocator); the floor build has only those, so look up both spellings
            names = ("UserProvidedCacheLocator", "InTreeCacheLocator", "UserWideCacheLocator")
            for base in (getattr(caching, nm, getattr(caching, "_" + nm, None)) for nm in names):
                if base is None:
                    continue
                inner = _inner_locator(base, py_func, py_file)
                if inner is not None:
                    return cls(inner, py_file)
            return None

    return DependencyAwareLocator


def install() -> bool:
    """Put the dependency-aware locator ahead of numba's own; idempotent. Returns True once installed, False when numba is unavailable."""
    global _INSTALLED
    with _LOCK:
        if _INSTALLED:
            return True
        try:
            from numba.core import caching
        except ImportError as _exc:
            logger.debug("install fell back to its default after %s", type(_exc).__name__)
            return False
        locators = getattr(caching.CacheImpl, "_locator_classes", None)
        if locators is None:
            return False
        locators.insert(0, _make_locator_class())
        _INSTALLED = True
        return True
