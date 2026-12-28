"""What the package declares (config fields, name lists, defaults), read from its source.

The meta-tests used to import the package for these names: numpy, pandas, numba and pydantic, about 300 MB in every pytest worker, to learn a few hundred strings.
``tests/core/test_declared_names_match_the_live_package.py`` compares every answer given here with the imported package, so the two cannot drift apart.
"""

from __future__ import annotations

import ast
import functools
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from py_ci_shared._core import nodes_of
from py_ci_shared._core.source import parse_file

from tests.test_meta._repo_files import PACKAGE_DIR

_TRAINING = PACKAGE_DIR / "training"
CONFIGS_FILE = _TRAINING / "configs.py"
TRANSFORM_REGISTRIES = (
    (_TRAINING / "composite" / "transforms" / "registry.py", "_TRANSFORMS_REGISTRY"),
    (_TRAINING / "composite" / "transforms" / "_registry_extended.py", "_TRANSFORMS_REGISTRY_EXTENDED"),
)


def _assigned(path: Path, name: str) -> ast.expr:
    """The value that a module-level assignment gives to *name*."""
    for node in parse_file(path).body:  # one-parse-ok: one named module
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        if any(isinstance(target, ast.Name) and target.id == name for target in targets) and node.value is not None:
            value: ast.expr = node.value
            return value
    raise LookupError(f"{path} assigns no module-level {name}")


def literal(path: Path, name: str) -> Any:
    """The literal that a module assigns to *name*; ``frozenset({...})`` and the like count as their argument."""
    value = _assigned(path, name)
    if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id in {"frozenset", "set", "tuple"} and len(value.args) == 1:
        value = value.args[0]
    return ast.literal_eval(value)


def dict_keys(path: Path, name: str) -> list[str]:
    """The keys of the dict literal that a module assigns to *name*, whatever its values are."""
    value = _assigned(path, name)
    assert isinstance(value, ast.Dict), f"{name} in {path} is no dict literal"
    keys = [ast.literal_eval(key) for key in value.keys if key is not None]
    assert len(keys) == len(value.keys), f"{name} in {path} unpacks another dict, whose keys are not read"
    return keys


def strings(path: Path, name: str) -> set[str]:
    """Every string in the expression that a module assigns to *name*."""
    return {node.value for node in nodes_of(_assigned(path, name), ast.Constant) if isinstance(node.value, str)}


def transform_names() -> frozenset[str]:
    """The names in ``TRANSFORMS_REGISTRY``."""
    return frozenset(key for path, name in TRANSFORM_REGISTRIES for key in dict_keys(path, name))


def parameter_default(path: Path, class_name: str, method: str, parameter: str) -> Any:
    """The literal default of one parameter of a method."""
    for cls in nodes_of(parse_file(path), ast.ClassDef):  # one-parse-ok: one named module
        for function in cls.body if cls.name == class_name else ():
            if isinstance(function, ast.FunctionDef) and function.name == method:
                spec = function.args
                positional = [*spec.posonlyargs, *spec.args]
                pairs = [*zip(positional[len(positional) - len(spec.defaults) :], spec.defaults), *zip(spec.kwonlyargs, spec.kw_defaults)]
                for arg, default in pairs:
                    if arg.arg == parameter and default is not None:
                        return ast.literal_eval(default)
    raise LookupError(f"{class_name}.{method} in {path} has no default for {parameter}")


def mrmr_default(parameter: str) -> Any:
    """The default of one parameter of ``MRMR.__init__``."""
    return parameter_default(PACKAGE_DIR / "feature_selection" / "filters" / "mrmr" / "_mrmr_class.py", "MRMR", "__init__", parameter)


class _NoLiteral:
    """Stands for a default that is an expression or a factory."""


NO_LITERAL = _NoLiteral()


@dataclass(frozen=True)
class ConfigField:
    """One field of a config class. It answers what the ``FieldInfo`` of pydantic is asked for."""

    type_names: frozenset[str]  # every name in the annotation
    choices: tuple[str, ...]  # the strings of its ``Literal[...]``
    default: Any  # ``NO_LITERAL`` when the source does not spell it out
    required: bool

    def is_required(self) -> bool:
        """Whether the field has no default at all, or none that can be read."""
        return self.required or self.default is NO_LITERAL


@dataclass(frozen=True)
class ConfigClass:
    """One pydantic model of ``mlframe.training.configs``."""

    name: str
    doc: str
    model_fields: dict[str, ConfigField]


def _field(annotation: ast.expr, value: ast.expr | None, constants: dict[str, ast.expr]) -> ConfigField:
    """The field that ``name: annotation = value`` declares; *constants* are the module-level names that a default may use."""
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        annotation = ast.parse(annotation.value, mode="eval").body  # one-parse-ok: a quoted annotation, not a file
    choices: list[str] = []
    for part in nodes_of(annotation, ast.Subscript):
        if isinstance(part.value, ast.Name) and part.value.id == "Literal":
            choices += [node.value for node in nodes_of(part.slice, ast.Constant) if isinstance(node.value, str)]
    required = value is None
    if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "Field":
        named = {keyword.arg: keyword.value for keyword in value.keywords}
        given = value.args[0] if value.args else named.get("default")
        required = (given is None and "default_factory" not in named) or (isinstance(given, ast.Constant) and given.value is ...)
        value = given
    if isinstance(value, ast.Name):
        value = constants.get(value.id, value)
    default: Any = NO_LITERAL
    if value is not None and not required:
        try:
            default = ast.literal_eval(value)
        except ValueError:  # an expression or a call: only the import would know its value
            default = NO_LITERAL
    return ConfigField(frozenset(node.id for node in nodes_of(annotation, ast.Name)), tuple(choices), default, required)


def _own_fields(cls: ast.ClassDef, constants: dict[str, ast.expr]) -> dict[str, ConfigField]:
    """The fields that the body of a class declares."""
    found = {}
    for node in cls.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and not node.target.id.startswith("_") and node.target.id != "model_config":
            field = _field(node.annotation, node.value, constants)
            if "ClassVar" not in field.type_names:
                found[node.target.id] = field
    return found


@functools.cache
def _models() -> dict[str, ConfigClass]:
    """Every pydantic model defined in ``configs.py`` or in a module of its folder that one of these takes a base from, by name."""
    defined: dict[str, ast.ClassDef] = {}
    constants: dict[str, ast.expr] = {}
    pending, seen = [CONFIGS_FILE], set()
    while pending:
        path = pending.pop()
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        tree = parse_file(path)  # one-parse-ok: the few modules that one name leads through
        defined.update({node.name: node for node in tree.body if isinstance(node, ast.ClassDef)})
        constants.update({node.targets[0].id: node.value for node in tree.body if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)})
        pending += [_TRAINING / f"{node.module}.py" for node in tree.body if isinstance(node, ast.ImportFrom) and node.level == 1 and "config" in (node.module or "")]
    models: dict[str, ConfigClass] = {}

    def model(name: str) -> ConfigClass | None:
        """The model of that name with the fields it inherits, or None for a class that is no model."""
        node = defined.get(name)
        if node is None:
            return None
        if name not in models:
            bases = [base.id for base in node.bases if isinstance(base, ast.Name)]
            parents = [parent for parent in map(model, bases) if parent is not None]
            if not parents and "BaseModel" not in bases:
                return None
            fields: dict[str, ConfigField] = {}
            for parent in reversed(parents):
                fields.update(parent.model_fields)
            models[name] = ConfigClass(name, ast.get_docstring(node, clean=False) or "", {**fields, **_own_fields(node, constants)})
        return models[name]

    for name in defined:
        model(name)
    return models


@functools.cache
def config_classes() -> tuple[ConfigClass, ...]:
    """The pydantic models that ``mlframe.training.configs`` defines or re-exports, sorted by name."""
    tree = parse_file(CONFIGS_FILE)  # one-parse-ok: one named module
    exported = {alias.asname or alias.name for node in tree.body if isinstance(node, ast.ImportFrom) for alias in node.names}
    exported |= {node.name for node in tree.body if isinstance(node, ast.ClassDef)}
    found = tuple(cls for name, cls in sorted(_models().items()) if name in exported)
    assert len(found) >= 25, f"only {len(found)} config classes read from {CONFIGS_FILE}: the reader no longer follows its imports"
    return found


def config_class(name: str) -> ConfigClass:
    """One config class by name."""
    return next(cls for cls in config_classes() if cls.name == name)
