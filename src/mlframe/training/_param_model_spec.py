"""Shared machinery of the generated strict-parameter packages (``fs_params``, ``calibration_params``).

A ``SelectorSpec`` names a callable (a class or a function); a package's ``_generate`` renders one module per spec from the callable's signature
with ``pyutilz.dev.signature_models``, so the config models cannot drift from the signatures (a sync test per package fails when they do).
Enum-like parameters are constrained with the callee's OWN accepted-value tuples, so the allowed values have one source.
"""

from __future__ import annotations

import argparse
import importlib
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

from pyutilz.dev.signature_models import render_model_source

# Annotations naming a class from any other module are written as ``Any``: the generated modules must not import the callee's package
# (MRMR alone takes seconds), which is the whole point of generating them instead of validating against the live signature.
LIGHT_MODULES = ("collections", "numpy", "pandas", "sklearn")

#: ``[tool.black] line-length`` of pyproject.toml.
BLACK_LINE_LENGTH = 160


def literal_source(values: Tuple[Any, ...]) -> str:
    """``Literal[...]`` source for ``values``; a ``None`` member makes the whole annotation ``Optional``."""
    present = tuple(v for v in values if v is not None)
    text = f"Literal[{', '.join(repr(v) for v in present)}]"
    return f"Optional[{text}]" if None in values else text


@dataclass(frozen=True)
class SelectorSpec:
    """One selector: where its constructor lives, which parameters the suite owns (excluded), and the enum / constraint overrides."""

    key: str
    class_name: str
    target_module: str
    target_attr: str
    exclude: Tuple[str, ...] = ()
    enums: Callable[[], Dict[str, Tuple[Any, ...]]] = field(default=lambda: {})
    overrides: Dict[str, str] = field(default_factory=dict)
    #: Defaults written as a shared constant instead of their value: parameter name -> ``(module, constant name)``. The rendered module imports the constant,
    #: and the render checks the constant still equals the constructor's default.
    named_defaults: Dict[str, Tuple[str, str]] = field(default_factory=dict)

    def target(self) -> Any:
        """The selector class (imported lazily; MRMR alone costs seconds)."""
        return getattr(importlib.import_module(self.target_module), self.target_attr)

    def all_overrides(self) -> Dict[str, str]:
        """Enum-derived ``Literal`` annotations plus the hand-written ``overrides`` (the latter win)."""
        out = {name: literal_source(values) for name, values in self.enums().items()}
        out.update(self.overrides)
        return out


def _split_top_level(text: str) -> "list[str]":
    """``text`` split at the commas that are not inside brackets."""
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        if ch in "[(":
            depth += 1
        elif ch in "])":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(text[start:i].strip())
            start = i + 1
    parts.append(text[start:].strip())
    return [p for p in parts if p]


def to_pep604(source: str) -> str:
    """``source`` with every ``Optional[X]`` written ``X | None`` and every ``Union[A, B]`` written ``A | B``, and the typing import line trimmed to the names still used.

    ``typing._type_repr`` renders an optional annotation as ``Optional[X]`` up to Python 3.13 and as ``X | None`` from 3.14, so a module rendered on one interpreter differed from the committed one
    rendered on another and the ``--check`` of the generator failed. The generated modules use the PEP 604 form on every interpreter."""
    pattern = re.compile(r"\b(Optional|Union)\[")
    while True:
        m = pattern.search(source)
        if m is None:
            break
        depth, i = 1, m.end()
        while depth and i < len(source):
            depth += {"[": 1, "]": -1}.get(source[i], 0)
            i += 1
        inner = source[m.end() : i - 1]
        parts = _split_top_level(inner)
        joined = " | ".join(parts) + (" | None" if m.group(1) == "Optional" else "")
        source = source[: m.start()] + joined + source[i:]
    lines = source.split("\n")
    for k, line in enumerate(lines):
        if line.startswith("from typing import "):
            names = [n.strip() for n in line[len("from typing import ") :].split(",")]
            rest = "\n".join(lines[:k] + lines[k + 1 :])
            kept = [n for n in names if re.search(r"\b" + re.escape(n) + r"\b", rest)]
            lines[k] = f"from typing import {', '.join(kept)}" if kept else ""
            break
    return "\n".join(lines)


def _name_defaults(source: str, spec: SelectorSpec) -> str:
    """``source`` with each default of ``spec.named_defaults`` written as its constant, and the constants imported after the pydantic import."""
    import inspect

    params = inspect.signature(spec.target()).parameters
    lines = source.split("\n")
    imports = []
    for name, (module, const) in spec.named_defaults.items():
        value = getattr(importlib.import_module(module), const)
        if params[name].default != value:
            raise ValueError(f"{spec.key}.{name}: the constructor default {params[name].default!r} is not {module}.{const} = {value!r}")
        prefix = f"    {name}:"
        hits = [i for i, line in enumerate(lines) if line.startswith(prefix) and " = " in line]
        if len(hits) != 1:
            raise ValueError(f"{spec.key}.{name}: expected one rendered field line, found {len(hits)}")
        lines[hits[0]] = lines[hits[0]].rsplit(" = ", 1)[0] + f" = {const}"
        imports.append(f"from {module} import {const}")
    at = next(i for i, line in enumerate(lines) if line.startswith("from pydantic import"))
    return "\n".join([*lines[: at + 1], "", *sorted(set(imports)), *lines[at + 1 :]])


def render_spec(spec: SelectorSpec, regenerate_hint: str) -> str:
    """Source of the module for one spec."""
    source = str(
        render_model_source(
            spec.target(),
            spec.class_name,
            exclude=spec.exclude,
            overrides=spec.all_overrides(),
            regenerate_hint=regenerate_hint,
            allowed_modules=LIGHT_MODULES,
        )
    )
    import black

    if spec.named_defaults:
        source = _name_defaults(source, spec)
    source = to_pep604(source)
    # Formatted the way the repository formats its code, so the committed module equals the render byte for byte and ``--check`` stays exact.
    return black.format_str(source, mode=black.Mode(line_length=BLACK_LINE_LENGTH))


def run_generator(specs: Sequence[SelectorSpec], package_dir: Path, module_name: str, argv: Optional[Sequence[str]] = None) -> int:
    """Write (or with ``--check`` verify) one module per spec in ``package_dir``; ``--check`` returns 1 and names the stale files."""
    from mlframe.training.io import atomic_write_bytes

    prog = f"python -m {module_name}"
    parser = argparse.ArgumentParser(prog=prog)
    parser.add_argument("--check", action="store_true", help="do not write; exit 1 if a module is out of date")
    args = parser.parse_args(argv)
    stale = []
    for spec in specs:
        path = package_dir / f"{spec.key}.py"
        source = render_spec(spec, prog)
        if args.check:
            current = path.read_text(encoding="utf-8").replace("\r\n", "\n") if path.exists() else ""
            if current != source:
                stale.append(path.name)
        else:
            atomic_write_bytes(str(path), lambda fh, text=source: fh.write(text.encode("utf-8")))  # type: ignore[misc]
    if stale:
        sys.stdout.write(f"out of date: {', '.join(stale)}; run {prog}\n")
        return 1
    return 0
