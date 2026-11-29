"""AST views of a benchmark script, for tests that pin what a script does without reading its text.

A test reads the parse tree, never the source string: it asks which names a script uses, which modules it imports, which calls it makes with which keyword values, which
constants and documentation strings it holds. Renaming a variable, reflowing a line or editing a comment moves none of these answers; deleting the call or restoring the
old import does.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Union


def parse_script(path: Union[str, Path]) -> ast.Module:
    """The parse tree of the script at ``path``."""
    return ast.parse(Path(path).read_bytes(), filename=str(path))


def referenced_names(tree: ast.AST) -> set[str]:
    """Every identifier the script loads or stores: plain names and attribute names (``mod.attr`` contributes ``mod`` and ``attr``)."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
    return names


def imported_modules(tree: ast.AST) -> set[str]:
    """The dotted modules the script imports (``import a.b`` gives ``a.b``; ``from a.b import c`` gives ``a.b`` and ``a.b.c``)."""
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module)
            mods.update(f"{node.module}.{alias.name}" for alias in node.names)
    return mods


def imported_names(tree: ast.AST) -> set[str]:
    """The names a ``from x import name [as alias]`` statement binds, under the name the script uses (the alias when there is one)."""
    return {alias.asname or alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) for alias in node.names}


def string_literals(tree: ast.AST) -> list[str]:
    """Every string constant of the script, docstrings and f-string pieces included (comments are not in the tree)."""
    return [node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str)]


def holds_text(tree: ast.AST, fragment: str) -> bool:
    """Whether some string constant of the script (a docstring, a message, a label) contains ``fragment``."""
    return any(fragment in s for s in string_literals(tree))


def _terminal_name(func: ast.expr) -> str:
    """``f`` for ``f(...)`` and ``attr`` for ``obj.attr(...)``; empty for anything else."""
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def calls_to(tree: ast.AST, name: str) -> list[ast.Call]:
    """Every call whose callee is ``name`` or ``<expr>.name``."""
    return [node for node in ast.walk(tree) if isinstance(node, ast.Call) and _terminal_name(node.func) == name]


def keyword_values(call: ast.Call) -> dict[str, object]:
    """The constant keyword arguments of ``call`` by name (a non-constant value reads as the source of its expression)."""
    return {kw.arg: (kw.value.value if isinstance(kw.value, ast.Constant) else ast.unparse(kw.value)) for kw in call.keywords if kw.arg}


def assigned_expressions(tree: ast.AST, target: str) -> list[str]:
    """The right-hand sides, unparsed, of every assignment to the plain name ``target``."""
    out: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == target for t in node.targets):
            out.append(ast.unparse(node.value))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == target and node.value is not None:
            out.append(ast.unparse(node.value))
    return out


def find_calls(tree: ast.AST, func: str, *, args: "list[str] | None" = None, arg_contains: "tuple[int, str] | None" = None, keyword: "tuple[str, object] | None" = None) -> list[ast.Call]:
    """The calls of the dotted callee ``func`` (``np.array_equal``, ``fn``, ``F.early_a_arm_label``) that match every given constraint.

    ``args`` is the exact list of positional arguments as expressions (``["Xtr", "ytr"]``); ``arg_contains=(i, name)`` asks that positional argument ``i`` mention the identifier ``name``;
    ``keyword=(name, value)`` asks for that constant keyword argument.
    """
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or ast.unparse(node.func) != func:
            continue
        if args is not None and [ast.unparse(a) for a in node.args] != args:
            continue
        if arg_contains is not None and not (len(node.args) > arg_contains[0] and arg_contains[1] in referenced_names(node.args[arg_contains[0]])):
            continue
        if keyword is not None and keyword_values(node).get(keyword[0], object()) != keyword[1]:
            continue
        found.append(node)
    return found


def arg_expression(call: ast.Call, index: int) -> str:
    """Positional argument ``index`` of ``call`` as an expression, for comparing two call sites argument by argument."""
    return ast.unparse(call.args[index])


def loops_over(tree: ast.AST, iterable: str) -> list[ast.For]:
    """The ``for`` loops whose iterable is the expression ``iterable`` (``enumerate(te)``)."""
    return [n for n in ast.walk(tree) if isinstance(n, ast.For) and ast.unparse(n.iter) == iterable]


def subscripts(tree: ast.AST, base: str, index: str) -> list[ast.Subscript]:
    """The subscript expressions ``base[index]``."""
    return [n for n in ast.walk(tree) if isinstance(n, ast.Subscript) and ast.unparse(n.value) == base and ast.unparse(n.slice) == index]


def membership_tests(tree: ast.AST, constant: object, container: str) -> list[ast.Compare]:
    """The comparisons ``constant in container`` (``"--parallel" in sys.argv``)."""
    return [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Compare)
        and isinstance(n.left, ast.Constant)
        and n.left.value == constant
        and isinstance(n.ops[0], ast.In)
        and ast.unparse(n.comparators[0]) == container
    ]


def branch_raises(tree: ast.AST, condition: str, exception: str) -> bool:
    """Whether some ``if <condition>:`` branch raises ``exception`` (``SystemExit(1)``)."""
    return any(
        isinstance(r, ast.Raise) and r.exc is not None and ast.unparse(r.exc) == exception
        for node in ast.walk(tree)
        if isinstance(node, ast.If) and ast.unparse(node.test) == condition
        for r in ast.walk(node)
    )


def divisions_of(tree: ast.AST, left_name: str) -> list[ast.BinOp]:
    """The expressions ``left_name / <anything>``."""
    return [n for n in ast.walk(tree) if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div) and isinstance(n.left, ast.Name) and n.left.id == left_name]


def keyword_uses(tree: ast.AST, name: str, value: object) -> list[ast.Call]:
    """The calls, whatever their callee, that pass the constant keyword argument ``name=value``."""
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call) and keyword_values(n).get(name, object()) == value]
