"""Every keyed sort in composite discovery and the composite phases goes through ``rank_specs`` or is listed with why it does not order specs.

``rank_specs`` refuses to order scores of different units, splits or estimators, or a score measured for another transform:
the defect class behind the cross-target budget sorting RMSE fractions against MI nats and the rerank mixing honest and CV
RMSE. A bare ``sorted(..., key=...)``, ``.sort(key=...)`` or ``np.lexsort`` bypasses that check, so each one is listed here.
"""

from __future__ import annotations

from tests.test_meta._repo_files import PACKAGE_DIR
from tests.test_meta._scan_guard import assert_scanned_enough

import ast
from pathlib import Path

import pytest
from tests.test_meta._gates_pass import pass_scan, text_of, tree_of

pytestmark = pytest.mark.timeout(3600)  # the first test of the shared pass runs this worker's part of it

_TRAINING = PACKAGE_DIR / "training"

# (file, enclosing function) -> why the sort does not rank specs.
ALLOWED = {
    ("__init__.py", "_rank_bases_by_mi_for_cap"): "base columns by MI(y, base), before any spec exists",
    ("_auto_base.py", "_auto_base_step4_getattr_self_config"): "base columns by their auto-base score (stage helper carved out of _auto_base)",
    ("_auto_base.py", "_auto_base_step5_last_resort"): "base columns by their auto-base score (stage helper carved out of _auto_base)",
    ("_filter.py", "_filter_features"): "leak-dropped feature columns by |corr| for the log line",
    ("_grouped_causal_bases.py", "_segment_order"): "row order by (group, time) for causal bases",
    ("_interaction_bases.py", "score_interaction_pairs"): "feature-pair candidates by MI gain, before they become bases",
    ("_per_base_x.py", "base_ordered"): "spec indices grouped by base for cache locality; results return to spec order",
    ("auto_detect.py", "detect_time_column_candidates"): "candidate time columns by detection score",
    ("auto_detect.py", "detect_group_column_candidates"): "candidate group columns by detection score",
    ("auto_detect.py", "detect_cat_columns"): "candidate categorical columns by detection score",
    ("_phase_composite_discovery_gates.py", "_per_target_discovery_config"): "feature-ablation hints by delta_pct",
}


def keyed_sorts(source: str, tree: "ast.Module | None" = None) -> set[str]:
    """Enclosing function names of the keyed sorts in ``source``."""
    found: set[str] = set()
    stack: list[str] = []

    class Visitor(ast.NodeVisitor):
        """Records the enclosing function of every keyed sort."""
        def visit_FunctionDef(self, node):
            """Track the enclosing function name while visiting its body."""
            stack.append(node.name)
            self.generic_visit(node)
            stack.pop()

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_Call(self, node):
            """Record a keyed ``sorted``/``.sort`` or an ``np.lexsort`` call."""
            f, kw = node.func, {k.arg for k in node.keywords}
            if ((isinstance(f, ast.Name) and f.id == "sorted" and "key" in kw) or (isinstance(f, ast.Attribute) and f.attr == "sort" and "key" in kw)
                    or (isinstance(f, ast.Attribute) and f.attr == "lexsort")):
                found.add(stack[-1] if stack else "<module>")
            self.generic_visit(node)

    Visitor().visit(tree if tree is not None else ast.parse(source))  # one-parse-ok: a synthetic snippet; the corpus passes its tree
    return found


def _scanned_files() -> list[Path]:
    """The composite discovery modules and core composite phases whose sorts are checked."""
    discovery = [p for p in (_TRAINING / "composite" / "discovery").glob("*.py") if p.name != "_score.py"]
    files = sorted(discovery + list((_TRAINING / "core").glob("_phase_composite*.py")))
    assert_scanned_enough(len(files), "composite discovery + core phases", minimum=30)
    return files


_SCAN = pass_scan(_scanned_files, lambda path: keyed_sorts(text_of(path), tree=tree_of(path)))


def test_every_keyed_sort_is_rank_specs_or_listed():
    """Every keyed sort of specs goes through rank_specs, or is listed with the reason it does not rank specs."""
    hits = {(p.name, fn) for p, fns in _SCAN.results().items() for fn in fns}
    unlisted = sorted(hits - set(ALLOWED))
    assert not unlisted, f"route these through discovery._score.rank_specs, or list them with the reason they do not rank specs: {unlisted}"
    stale = sorted(set(ALLOWED) - hits)
    assert not stale, f"no keyed sort left here; drop the entry: {stale}"


def test_the_scan_sees_each_sort_shape():
    """The scan finds sorted(key=), .sort(key=) and np.lexsort, and ignores a plain sorted()."""
    src = '''
def a(specs):
    return sorted(specs, key=lambda s: s.mi_gain)
def b(specs):
    specs.sort(key=lambda s: s.rmse)
def c(names, scores):
    return np.lexsort((names, scores))
def d(names):
    return sorted(names)
'''
    assert keyed_sorts(src) == {"a", "b", "c"}
