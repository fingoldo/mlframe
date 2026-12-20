"""Find every registered kernel tuner without running the package's benchmark scripts.

A tuner registers itself when its module is imported, so finding them used to mean importing EVERY module of the package - thousands of them, including benchmark and profiling
scripts that change the process at import: ``CUDA_VISIBLE_DEVICES=''`` (the GPU disappears), ``NUMBA_DISABLE_CUDA=1``, ``MLFRAME_FE_GPU_STRICT=1``, ``MLFRAME_MI_BACKEND=njit``,
``OMP_NUM_THREADS=1``, ``sys.modules["cupy"] = None``. The process that was supposed to measure the GPU then saw none: its hardware fingerprint read "no-gpu", sweeps built no GPU
variants and persisted zero regions, and tunings landed under the wrong fingerprint.

So the files are read, not run. A module is imported only if its syntax tree contains a call to ``kernel_tuner`` - about thirty library modules - and nothing else is touched.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import logging
import os
import sys
from pathlib import Path
from typing import Iterator

from pyutilz.performance.kernel_tuning.registry import get_registry

__all__ = ["MODULES_ENV", "discover_specs", "last_discovered_modules", "registering_modules"]

logger = logging.getLogger(__name__)

# Modules a registering module's import chain might block and a sweep needs.
_GUARDED = ("cupy",)

# The module whose ``kernel_tuner`` decorator registers a tuner; ``<this>.kernel_tuner(...)`` and its import aliases count as registrations.
_REGISTRY_MODULE = "pyutilz.performance.kernel_tuning.registry"

# A parent that already walked the package hands the result to its sweep children through this variable (comma-separated dotted names), so each child
# imports the registering modules directly instead of re-reading every ``.py`` file of the package (audit 31-F8).
MODULES_ENV = "MLFRAME_KERNEL_TUNER_MODULES"
_LAST_DISCOVERED: tuple[str, ...] | None = None


def _registers_a_tuner(path: Path) -> bool:
    """Whether the file calls ``kernel_tuner(...)``, also under an import alias (a docstring or comment that merely mentions it does not count)."""
    try:
        text = path.read_text(encoding="utf-8")
        if "kernel_tuner" not in text and "column_entry" not in text:
            return False
        tree = ast.parse(text, filename=str(path))
    except (OSError, SyntaxError, UnicodeDecodeError) as exc:
        logger.warning("tuner discovery: cannot read %s (%s: %s); any tuner it registers is skipped", path, type(exc).__name__, exc)
        return False
    names = {"kernel_tuner", "column_entry", "_column_entry"}  # ``column_entry`` (filters/_ktc_entry) registers a tuner for the module that calls it
    registry_modules = {_REGISTRY_MODULE}
    for node in ast.walk(tree):  # `from ...registry import kernel_tuner as _ktuner` registers under another name
        if isinstance(node, ast.ImportFrom):
            names.update(alias.asname for alias in node.names if alias.name == "kernel_tuner" and alias.asname)
            for alias in node.names:  # `from pyutilz.performance.kernel_tuning import registry [as reg]`
                if f"{node.module}.{alias.name}" == _REGISTRY_MODULE:
                    registry_modules.add(alias.asname or alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:  # `import pyutilz.performance.kernel_tuning.registry as reg`
                if alias.name == _REGISTRY_MODULE and alias.asname:
                    registry_modules.add(alias.asname)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                if func.id in names:
                    return True
            elif isinstance(func, ast.Attribute) and func.attr == "kernel_tuner" and _dotted(func.value) in registry_modules:
                return True  # `registry.kernel_tuner(...)`; `obj.kernel_tuner(...)` on anything else is not a registration
    return False


def _dotted(node: ast.AST) -> str:
    """``a.b.c`` for a chain of names and attributes, ``""`` for anything else."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return ""


def last_discovered_modules() -> tuple[str, ...] | None:
    """The registering modules the latest ``discover_specs("mlframe")`` call found, or None before any such call."""
    return _LAST_DISCOVERED


def registering_modules(package: str = "mlframe") -> Iterator[str]:
    """Dotted names of the modules under ``package`` that register a tuner: the list a parent process passed in ``MODULES_ENV``, else found by reading their source."""
    preset = os.environ.get(MODULES_ENV)
    if preset is not None and package == "mlframe":
        yield from (name for name in preset.split(",") if name)
        return
    yield from _scan_registering_modules(package)


def _scan_registering_modules(package: str) -> Iterator[str]:
    """Walk ``package``'s files and yield the dotted names of those that register a tuner."""
    spec = importlib.util.find_spec(package)
    if spec is None or not spec.submodule_search_locations:
        return
    for base in spec.submodule_search_locations:
        base_path = Path(base)
        for dirpath, dirnames, filenames in os.walk(base_path):
            dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
            for filename in sorted(filenames):
                if not filename.endswith(".py"):
                    continue
                path = Path(dirpath) / filename
                if not _registers_a_tuner(path):
                    continue
                parts = list(path.relative_to(base_path).with_suffix("").parts)
                if parts and parts[-1] == "__init__":
                    parts.pop()
                yield ".".join([package, *parts])


_NOT_LOADED = object()


def _capture(name: str):
    """The state of a guarded module before discovery: what ``sys.modules`` holds for it (``None`` means the caller blocked it on purpose), or ``_NOT_LOADED`` when it
    is not loaded. Discovery never imports it just to protect it: that import was itself a change to the process the module's docstring forbids (audit 31-F7).
    """
    if name in sys.modules:
        return sys.modules[name]
    return _NOT_LOADED


def _import_guarded(modname: str, real: dict) -> None:
    """Import one module; a failure is logged and skipped, and a guarded dependency its import chain blocked is put back either way."""
    try:
        importlib.import_module(modname)
    except (Exception, SystemExit) as exc:  # one broken module must not stop the others
        logger.warning("tuner discovery: could not import %s (%s: %s); its kernels are not tuned", modname, type(exc).__name__, exc)
    finally:
        for name, module in real.items():
            if module is not None and module is not _NOT_LOADED and sys.modules.get(name) is None:
                sys.modules[name] = module


def discover_specs(package: str = "mlframe") -> dict:
    """Import the modules that register tuners and return ``{kernel_name: TunerSpec}``.

    A guarded dependency (cupy) that was blocked before the call stays blocked - an explicit CPU-only choice is the caller's - and one that was usable stays usable.
    """
    global _LAST_DISCOVERED
    real = {name: _capture(name) for name in _GUARDED}
    modules = tuple(registering_modules(package))
    if package == "mlframe":
        _LAST_DISCOVERED = modules
    for modname in modules:
        _import_guarded(modname, real)
    return get_registry()
