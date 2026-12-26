"""Copies of one function must not drift apart.

A helper copy-pasted into several modules keeps working, so nothing forces the copies to stay in step and a later fix reaches whichever ones the author happened
to open. That is how eight modules of the residual-band transformer cluster each ended up with their own ``_fit_baseline_predict``, four of them returning
honest out-of-fold predictions and four still fitting and predicting on the same rows -- mean
|residual| 0.2092 in-sample against 0.2968 out-of-fold, with 244 of 400 rows landing in a different
quintile band, and every column those modules emit derived from that judgement.

The groups below are the ones the check reports today, and they are now of two kinds, each labelled:

* CONSOLIDATED -- the bodies already delegate to one shared implementation and differ only in the arguments they pass. The check still reports them because it
  groups by body SHAPE, and a parameterised wrapper looks like its siblings. This is the intended end state, not work left over.
* DELIBERATE -- copies that must NOT be merged, because something about the copy is load-bearing. Each names
  the test that fails if someone consolidates it anyway.

A name with neither label is a consolidation candidate. Adding a name without a reason is visibly wrong.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.test_meta._gates_pass import gates

pytestmark = [pytest.mark.timeout(3600), pytest.mark.xdist_group("shared_gates")]  # the first gate test runs the whole shared pass, on one worker

REPO_ROOT = Path(__file__).resolve().parents[2]

# name -> why it is still a copy. Every entry is a consolidation candidate, tracked in
# audits/full_audit_2026-09-05/_TRACKER.md; none of them is a judged-legitimate duplicate.
KNOWN_DUPLICATE_GROUPS = {
    # NOT A COPY -- typing.overload stubs: two annotation-only declarations plus the implementation share one name by design, so the scanner reads them as three
    # variants of one function. DELIBERATE -- trainer's pickers read USE_*_SHIM from THEIR OWN module, which is what makes `monkeypatch.setattr(trainer,
    # "USE_LGB_DATASET_REUSE_SHIM", False)` flip dispatch. Delegating to the factory would silently detach that documented toggle; pinned by
    # tests/training/test_trainer_local_shim_pickers_are_deliberate.py.
    "_xgb_classifier_cls": "DELIBERATE: reads the trainer-local shim constant so the documented monkeypatch toggle works",
    "_xgb_regressor_cls": "DELIBERATE: same trainer-local binding as _xgb_classifier_cls",
    # DELIBERATE -- already the right shape: two thin wrappers over the shared composite/_booster_margin.inner_raw_margin, differing in every argument (classifier vs
    # regressor attrs, keep_2d True vs False).
    "_inner_raw_margin": "DELIBERATE: thin wrappers over the shared inner_raw_margin, differing in every argument",
    # CONSOLIDATED -- one implementation each; the wrappers differ only in what they pass to it.
    "_fit_bgmm_and_sample": "CONSOLIDATED into transformer/_bgmm_sample.fit_bgmm_and_sample; wrappers pass only the caller label",
    "_register": "DELIBERATE: each TreeSHAP / score-margin / subset-rank tuner module registers its own kernel_tuner entry in its own text: the tuning-cache discovery reads the syntax tree of each module for a kernel_tuner call and the FE GPU contract looks for it there, so the call cannot move into a shared helper",
    "_frame_columns": "CONSOLIDATED into composite/_frame_columns; the _incremental wrapper wraps the shared list in a set for O(1) membership",
    # DELIBERATE -- the PEP 562 lazy-facade idiom. Each one has to read ITS OWN module's ``globals()``, which a shared helper cannot do (``globals()`` inside the
    # helper is the helper's module), and they draw their lazy names from different places: two import a submodule and list its public attributes, two union a
    # module-level constant. What is left to share is a single set-union, so a common implementation would take a callable per caller and read worse than the four
    # lines it replaced.
    "__dir__": "DELIBERATE: PEP 562 lazy-facade dir(); each must close over its own module globals and its own lazy-name source",
    # DELIBERATE -- the same PEP 562 idiom for attribute access: each facade resolves names against ITS OWN lazy table and writes the
    # result into ITS OWN module's globals(), so a shared helper would need a table, a globals dict and an error-message module name
    # per caller and would read worse than the handful of lines it replaced.
    "__getattr__": "DELIBERATE: PEP 562 lazy-facade __getattr__; each resolves its own lazy table and caches into its own module globals",
    # DELIBERATE -- command-line entry points. Each ``main`` parses its own tool's flags and calls that tool's own function; the
    # shared shape is argparse boilerplate, and a common helper would have to take every flag definition as a parameter.
    "main": "DELIBERATE: per-tool CLI entry points sharing only argparse boilerplate",
    "render": "DELIBERATE: the calibration_params and fs_params generators each render their own table schema to its own module text",
    # DELIBERATE -- the compile points of the GPU kernels. tests/test_meta/test_cuda_kernel_register_pressure.py and the offline per-arch test resolve each registered kernel by
    # ``module.attribute`` through a factory ``kernel(cp, real)`` / ``kernel_<stage>(cp, real)`` / ``_kernel`` that compiles THAT module's own source for the given dtype; the factories
    # share only the get-or-compile-under-a-lock shape, the source, the entry name, the build options and the cache key differ per module, so a common helper would take all four.
    "kernel": "DELIBERATE: registry compile point of each kernel module (register-pressure and offline per-arch tests resolve module.kernel); only the cache shape is shared",
    "_kernel": "DELIBERATE: module-private compile point of one kernel source, named by the registry entry of its module",
    "_entry": "DELIBERATE: one-line entry-point getters over each module's own compiled-module cache",
    "kernel_power": "DELIBERATE: registry compile point of the power-iteration kernel of each ALS family module",
    "kernel_deflate": "DELIBERATE: registry compile point of the deflation kernel of each ALS family module",
    "kernel_gram": "DELIBERATE: registry compile point of the Gram kernel of each ALS family module",
    "kernel_solve": "DELIBERATE: registry compile point of the small-solve kernel of each ALS family module",
    # DELIBERATE -- the tuner callback of each kernel_tuner entry. Every module sweeps ITS OWN backends over ITS OWN grid (rows x columns x classes, the variants it compares, the equivalence
    # tolerance of its outputs) and the tuning-cache discovery reads the syntax tree of the module that registers the entry; the bodies share only the one call into the shared
    # ``pyutilz.dev.benchmarking.sweep_backend_grid``, which is where the common work already lives.
    "_run_sweep": "DELIBERATE: per-module kernel_tuner sweep callback (own backends, grid and tolerance); the shared work is sweep_backend_grid",
    # DELIBERATE -- the per-module hooks of the twin / kernel-tuning-cache pattern. Each is a one-screen function over THAT module's own source, outputs or inputs; what is common already lives in a shared helper
    # (``column_entry``, ``sweep_backend_grid``, ``register_pressure_release``), and the tuning-cache discovery and the register-pressure test resolve them by ``module.attribute``.
    "_sweep_inputs": "DELIBERATE: the synthetic inputs of one kernel's own tuning sweep (its own shapes, dtypes and seed), passed to column_entry",
    "_pack": "DELIBERATE: flattens the outputs of one kernel's own result tuple into the vector its sweep compares",
    "_fallback": "DELIBERATE: the host fallback of one route entry, bound to that module's own host function and argument order",
    "_sweep_host": "DELIBERATE: the host side of one module's host_device_sweep, bound to that module's own host function, its inputs and its output dtype (the solver twins whose bodies were identical share fit_sweep_pair)",
    "_kernels": "DELIBERATE: module-private compile point of the kernels of one twin (own source, entry names and cache), resolved by the register-pressure test",
    "_mods": "DELIBERATE: module-private get-or-compile cache of the RawModules of one twin (own sources and keys)",
    "_module": "DELIBERATE: module-private compile of one twin's kernel source for the value type, under that module's own lock",
    "_register_pressure_release": "DELIBERATE: registers this module's own release callback (its own name and eviction function) with the shared pressure registry",
}

#: Names whose detection depends on the interpreter, so they are reported on some CI shards and not others.
#: Similarity is computed on ``ast.dump`` output, and that text changes between Python versions: the four
#: ``__dir__`` facades measure 0.909 on 3.12 (reported, threshold 0.90) and 0.8325 on 3.14 (not reported),
#: from identical source. An entry here still has to earn its place in KNOWN_DUPLICATE_GROUPS; this set only
#: stops the staleness check below from calling it archaeology on the interpreters that do not report it.
INTERPRETER_SENSITIVE = {"__dir__", "__getattr__", "_run_sweep"}


def _scan_drifted_gate():
    """Call the shared gate; registered for the shared pass."""
    from py_ci_shared.drifted_duplicate_functions import assert_no_drifted_duplicate_functions, find_drifted_duplicate_functions

    reported = {g.name for g in find_drifted_duplicate_functions([REPO_ROOT / "src"], exclude=("_benchmarks", "_cpx36_baseline"))}
    allow = [name for name in KNOWN_DUPLICATE_GROUPS if name in reported or name not in INTERPRETER_SENSITIVE]
    assert_no_drifted_duplicate_functions([REPO_ROOT / "src"], exclude=("_benchmarks", "_cpx36_baseline"), allow=allow)


_drifted_gate = gates.add(_scan_drifted_gate)


def test_no_new_drifted_duplicate_functions():
    """Fail on any near-duplicate group beyond the ones recorded above.

    `_benchmarks` and the frozen `_cpx36_baseline` are excluded: a frozen copy is meant to keep the shape it
    was frozen with, which is the entire point of comparing against it.
    """
    _drifted_gate()


def _scan_drifted_found():
    """Call the shared gate; registered for the shared pass."""
    from py_ci_shared.drifted_duplicate_functions import find_drifted_duplicate_functions

    return find_drifted_duplicate_functions([REPO_ROOT / "src"], exclude=("_benchmarks", "_cpx36_baseline"))


_drifted_found = gates.add(_scan_drifted_found)


def test_the_recorded_groups_still_exist():
    """A name that no longer drifts must be removed from the list, or it stops being a shrink list.

    Without this the dict only ever grows: a consolidation would silently leave a dead entry behind, and the
    next reader could not tell which names are real work and which are archaeology.
    """
    reported = {g.name for g in _drifted_found()}
    stale = sorted(set(KNOWN_DUPLICATE_GROUPS) - reported - INTERPRETER_SENSITIVE)
    assert not stale, (
        f"these are no longer reported as near-duplicates: {stale}. Either they were consolidated -- in which "
        "case drop them from KNOWN_DUPLICATE_GROUPS -- or the copies DRIFTED APART far enough to stop matching, "
        "which is the failure this whole file exists to catch. Check which before editing the list."
    )


def test_every_recorded_group_carries_a_reason():
    """An entry without a reason is a baseline entry, which is how the original eight-copy group survived."""
    missing = sorted(name for name, reason in KNOWN_DUPLICATE_GROUPS.items() if not reason.strip())
    assert not missing, f"recorded without a reason: {missing}"
