"""Public surface for mlframe.feature_selection.

The individual submodules are the source of truth; this file curates what
downstream code should depend on so internal refactors (e.g. splitting
``filters.py``) don't break imports silently.

Constructor shape: ``RFECV`` is the sole selector in the ``wrappers`` family that mixes three grouped
pydantic config objects (``search_config``/``fi_config``/``robustness_config``) with ~60 additional flat
kwargs for the same/overlapping settings (documented back-compat rationale at its own constructor). Every
sibling selector (``BorutaShap``, ``HybridSelector``, ``ACESelector``) uses purely flat kwargs -- prefer
that simpler, consistent pattern for any new selector rather than following ``RFECV``'s hybrid shape.
"""

from __future__ import annotations

import importlib
import sys
from types import ModuleType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mlframe.feature_selection.general import estimate_features_relevancy, run_efs, benchmark_mi_algos
    from mlframe.feature_selection.mi import grok_compute_mutual_information, chatgpt_compute_mutual_information, deepseek_compute_mutual_information
    from mlframe.feature_selection.wrappers import RFECV, OptimumSearch, VotesAggregation
    from mlframe.feature_selection.hybrid_selector import HybridSelector
    from mlframe.feature_selection.compare_selectors import compare_selectors, SelectorComparison, extract_selected, support_mask_from_selector
    from mlframe.feature_selection.structure_discovery import discover_structure, StructureReport, DiscoveredRelation
    from mlframe.feature_selection.ace import ace_select, ACEResult, ACESelector
    from mlframe.feature_selection.functional_adapters import ForwardSelectSelector, GreedyBackwardEliminationSelector, ZeroImportancePruningSelector, CascadeSelectSelector
    from mlframe.feature_selection.forward_select import forward_select, ForwardSelectReport, MarginalGainStep
    from mlframe.feature_selection.cascade_select import cascade_select
    from mlframe.feature_selection.cascade_select_stability import cascade_select_stable
    from mlframe.feature_selection.ridge_forward_prefilter import ridge_coefficient_prefilter
    from mlframe.feature_selection.unanimous_permutation_prune import unanimous_permutation_prune
    from mlframe.feature_selection.drop_noninformative_vs_reference import drop_noninformative_vs_reference
    from mlframe.feature_selection.drop_near_noise_univariate_auc import drop_near_noise_univariate_auc
    from mlframe.feature_selection.drop_raw_after_embedding import drop_raw_after_embedding
    from mlframe.feature_selection.greedy_backward_elimination import greedy_backward_elimination
    from mlframe.feature_selection.zero_importance_pruning import iterative_zero_importance_pruning
    from mlframe.feature_selection.stochastic_bandit_selection import stochastic_bandit_selection
    from mlframe.feature_selection.stochastic_bandit_selection_ensemble import stochastic_bandit_selection_ensemble, EnsembleSelectionResult
    from mlframe.feature_selection.varying_size_top_k_subsets import varying_size_top_k_subsets
    from mlframe.feature_selection.hetero_vote import heterogeneous_relevance_vote
    from mlframe.feature_selection.importance import compute_permutation_importances

__all__ = [
    # general
    "estimate_features_relevancy",
    "run_efs",
    "benchmark_mi_algos",
    # mi kernels
    "grok_compute_mutual_information",
    "chatgpt_compute_mutual_information",
    "deepseek_compute_mutual_information",
    # wrappers
    "RFECV",
    "OptimumSearch",
    "VotesAggregation",
    # hybrid (compute-once-share-many composition of MRMR/RFECV/BorutaShap/ShapProxiedFS)
    "HybridSelector",
    # read-only diagnostics: compare what each selector keeps (agreement / Jaccard / consensus)
    "compare_selectors",
    "SelectorComparison",
    # support extraction off any fitted selector: names as reported, and a strict names->boolean-mask map
    "extract_selected",
    "support_mask_from_selector",
    # structure discovery / EDA: surface hidden discrete relationships (gcd / modular / regime-switch / argmax) in (X, y)
    "discover_structure",
    "StructureReport",
    "DiscoveredRelation",
    # artificial-contrast feature significance (parametric t-test vs permuted-contrast importances + masking loop)
    "ace_select",
    "ACEResult",
    "ACESelector",
    # sklearn-compatible adapters over the functional search loops (forward, backward, zero-importance pruning, 3-stage cascade)
    "ForwardSelectSelector",
    "GreedyBackwardEliminationSelector",
    "ZeroImportancePruningSelector",
    "CascadeSelectSelector",
    # forward selection + 3-stage cascade (Boruta screen -> forward select -> permutation backward elimination)
    "forward_select",
    "ForwardSelectReport",
    "MarginalGainStep",
    "cascade_select",
    "cascade_select_stable",
    # cheap Ridge-coefficient fast pre-filter ahead of MRMR/RFECV, for thousands of raw candidate features
    "ridge_coefficient_prefilter",
    # strict all-folds-must-agree permutation-importance pruning
    "unanimous_permutation_prune",
    "greedy_backward_elimination",
    "iterative_zero_importance_pruning",
    "stochastic_bandit_selection",
    # opt-in multi-seed union/stability variant of stochastic_bandit_selection
    "stochastic_bandit_selection_ensemble",
    "EnsembleSelectionResult",
    # drop features that don't distinguish a reference/control cohort from the rest (KS-test)
    "drop_noninformative_vs_reference",
    # cheap univariate-AUC near-noise prescreen before MRMR/DCD
    "drop_near_noise_univariate_auc",
    # drop a raw high-cardinality categorical once its derived embedding/encoding columns are present
    "drop_raw_after_embedding",
    # varying-size top-k feature subsets from a ranked importance list, for stacking diversity
    "varying_size_top_k_subsets",
    # multi-panel (heterogeneous estimator family) relevance vote, optional CV-skill weighting
    "heterogeneous_relevance_vote",
    # sklearn permutation importance as a sorted polars frame; lazy because its module pulls matplotlib
    "compute_permutation_importances",
]

# Every exported name -> the submodule that defines it. Importing a submodule of this package must not load the whole package, so the names resolve
# on first access (PEP 562) and are then cached in the module namespace.
_LAZY_EXPORTS = {
    "estimate_features_relevancy": "mlframe.feature_selection.general",
    "run_efs": "mlframe.feature_selection.general",
    "benchmark_mi_algos": "mlframe.feature_selection.general",
    "grok_compute_mutual_information": "mlframe.feature_selection.mi",
    "chatgpt_compute_mutual_information": "mlframe.feature_selection.mi",
    "deepseek_compute_mutual_information": "mlframe.feature_selection.mi",
    "RFECV": "mlframe.feature_selection.wrappers",
    "OptimumSearch": "mlframe.feature_selection.wrappers",
    "VotesAggregation": "mlframe.feature_selection.wrappers",
    "HybridSelector": "mlframe.feature_selection.hybrid_selector",
    "compare_selectors": "mlframe.feature_selection.compare_selectors",
    "SelectorComparison": "mlframe.feature_selection.compare_selectors",
    "extract_selected": "mlframe.feature_selection.compare_selectors",
    "support_mask_from_selector": "mlframe.feature_selection.compare_selectors",
    "discover_structure": "mlframe.feature_selection.structure_discovery",
    "StructureReport": "mlframe.feature_selection.structure_discovery",
    "DiscoveredRelation": "mlframe.feature_selection.structure_discovery",
    "ace_select": "mlframe.feature_selection.ace",
    "ACEResult": "mlframe.feature_selection.ace",
    "ACESelector": "mlframe.feature_selection.ace",
    "ForwardSelectSelector": "mlframe.feature_selection.functional_adapters",
    "GreedyBackwardEliminationSelector": "mlframe.feature_selection.functional_adapters",
    "ZeroImportancePruningSelector": "mlframe.feature_selection.functional_adapters",
    "CascadeSelectSelector": "mlframe.feature_selection.functional_adapters",
    "forward_select": "mlframe.feature_selection.forward_select",
    "ForwardSelectReport": "mlframe.feature_selection.forward_select",
    "MarginalGainStep": "mlframe.feature_selection.forward_select",
    "cascade_select": "mlframe.feature_selection.cascade_select",
    "cascade_select_stable": "mlframe.feature_selection.cascade_select_stability",
    "ridge_coefficient_prefilter": "mlframe.feature_selection.ridge_forward_prefilter",
    "unanimous_permutation_prune": "mlframe.feature_selection.unanimous_permutation_prune",
    "drop_noninformative_vs_reference": "mlframe.feature_selection.drop_noninformative_vs_reference",
    "drop_near_noise_univariate_auc": "mlframe.feature_selection.drop_near_noise_univariate_auc",
    "drop_raw_after_embedding": "mlframe.feature_selection.drop_raw_after_embedding",
    "greedy_backward_elimination": "mlframe.feature_selection.greedy_backward_elimination",
    "iterative_zero_importance_pruning": "mlframe.feature_selection.zero_importance_pruning",
    "stochastic_bandit_selection": "mlframe.feature_selection.stochastic_bandit_selection",
    "stochastic_bandit_selection_ensemble": "mlframe.feature_selection.stochastic_bandit_selection_ensemble",
    "EnsembleSelectionResult": "mlframe.feature_selection.stochastic_bandit_selection_ensemble",
    "varying_size_top_k_subsets": "mlframe.feature_selection.varying_size_top_k_subsets",
    "heterogeneous_relevance_vote": "mlframe.feature_selection.hetero_vote",
    "compute_permutation_importances": "mlframe.feature_selection.importance",
}

# Submodules that were bound as package attributes by the eager imports this table replaced; ``fs.filters`` etc. keep working without an explicit import.
_LAZY_SUBMODULES = frozenset(
    {
        "_legacy_state",
        "_cv_splitters",
        "_selection_log",
        "wrappers",
        "filters",
        "_fdr_bh",
        "mi",
        "general",
        "hybrid_selector_corr",
        "hybrid_selector",
        "structure_discovery",
        "cv_policy",
        "_linear_masking",
        "ace",
        "zero_importance_pruning",
        "functional_adapters",
        "cascade_select_stability",
        "ridge_forward_prefilter",
        "hetero_vote",
    }
)


def __getattr__(name: str) -> Any:
    """Resolve an exported name (or a formerly eagerly bound submodule) on first access."""
    module_path = _LAZY_EXPORTS.get(name)
    if module_path is not None:
        value = getattr(importlib.import_module(module_path), name)
    elif name in _LAZY_SUBMODULES:
        value = importlib.import_module(f"{__name__}.{name}")
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """The lazily resolved names are listed before they are first accessed."""
    return sorted(set(globals()) | set(_LAZY_EXPORTS) | _LAZY_SUBMODULES)


class _PackageModule(ModuleType):
    """Keeps an exported function that shares its submodule's name (``forward_select``) bound to the function, whichever is imported first.

    Importing ``mlframe.feature_selection.forward_select`` makes the import system bind the submodule as a package attribute; the eager package
    init used to rebind the function right after, so ``from mlframe.feature_selection import forward_select`` always gave the function."""

    def __setattr__(self, name: str, value: Any) -> None:
        """Bind ``value`` unless it is the submodule of an exported name, in which case bind the exported object it defines."""
        if name in _LAZY_EXPORTS and isinstance(value, ModuleType) and value.__name__ == f"{__name__}.{name}":
            value = getattr(value, name)
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _PackageModule
