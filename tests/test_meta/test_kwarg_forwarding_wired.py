"""Wrappers under src/mlframe/training forward the options of what they wrap (py_ci_shared.kwarg_forwarding).

The discovery variants once dropped ``time_ordering`` / ``val_df`` / ``val_y`` on their way to ``fit`` (DSC-14), and the
per-group delegate ran without the rerank groups and hint strengths the suite injects (DSC-27). On a tree with those shapes
restored the scanners report exactly them; here they must report nothing beyond the reasoned allow table.
"""

from __future__ import annotations

from tests.test_meta._scan_guard import assert_scanned_enough

from pathlib import Path

import pytest

from py_ci_shared._core.perfile import checked_per_file, run_check

from tests.test_meta._gates_pass import gates
from tests.test_meta._repo_files import repo_files

pytestmark = pytest.mark.timeout(3600)  # the first test of the shared pass runs this worker's part of it

REPO_ROOT = Path(__file__).resolve().parents[2]
_D = "src/mlframe/training/composite/discovery/"
_T = "src/mlframe/training/"

# Variants whose base lives in another module (the discovery methods are bound onto the class from their own modules).
DELEGATES = {
    _D + "_stacked.py::fit_stacked": _D + "_fit.py::fit",
    _D + "_stacked.py::fit_stacked_on_residual": _D + "_fit.py::fit",
    _D + "_stability_check.py::fit_with_stability_check": _D + "_fit.py::fit",
}

# Deliberate omissions, keyed as the scanner keys them, each with the reason.
ALLOWED = {
    f"available_not_passed:{_D}_stacked.py::fit_stacked->{_D}_fit.py::fit:val_df": "pass 2 adds OOF columns to the train frame only; the val frame lacks them, so pass 2 cannot be scored on it",
    f"available_not_passed:{_D}_stacked.py::fit_stacked->{_D}_fit.py::fit:val_y": "goes with val_df above",
    f"available_not_passed:{_D}_stacked.py::fit_stacked_on_residual->{_D}_fit.py::fit:val_df": "pass 2 fits the residual target, so the raw-target val split does not apply",
    f"available_not_passed:{_D}_stacked.py::fit_stacked_on_residual->{_D}_fit.py::fit:val_y": "goes with val_df above",
    f"available_not_passed:{_T}feature_drift_report.py::_compute_drift_invariant->{_T}feature_drift_report.py::compute_categorical_drift_psi:feature_names": "the call sits in the feature_names-is-None branch; the restricted case passes the categorical subset above it",
    f"available_not_passed:{_T}pipeline/_entity_time_composite_fe.py::replay_entity_time_composite_fe->{_T}pipeline/_entity_time_composite_fe.py::apply_entity_time_composite_fe:metadata": "a predict-time replay reads fit-time state from metadata; passing it would let the replay overwrite that state",
    f"available_not_passed:{_T}pipeline/_event_proximity_decay_composite_fe.py::replay_event_proximity_decay_composite_fe->{_T}pipeline/_event_proximity_decay_composite_fe.py::apply_event_proximity_decay_composite_fe:metadata": "same predict-time replay contract as the entity-time replay",
    f"available_not_passed:{_T}pipeline/_ma_crossover_composite_fe.py::replay_ma_crossover_composite_fe->{_T}pipeline/_ma_crossover_composite_fe.py::apply_ma_crossover_composite_fe:metadata": "same predict-time replay contract as the entity-time replay",
    f"lost_through_helper:{_T}_feature_importances.py::get_model_feature_importances->{_T}_feature_importances.py::_permutation_feature_importances:return_std": "the helper always asks for the spread and returns it; get_model_feature_importances drops it itself when its caller did not ask",
    f"available_not_passed:{_T}composite/_heteroscedastic.py::HeteroscedasticCompositeEstimator.fit->{_T}composite/_heteroscedastic.py::HeteroscedasticCompositeEstimator._fit_calibration:sample_weight": "the calibration holdout (X_cal) is a different row set from the training rows sample_weight indexes; the holdout carries no weights of its own",
}


def _files():
    """Every source file under src/mlframe/training except the benchmarks."""
    files = sorted(p for p in repo_files(REPO_ROOT / "src" / "mlframe" / "training") if "_benchmarks" not in p.parts)
    assert_scanned_enough(len(files), "src/mlframe/training", minimum=200)
    return files


def _dropped_options_check():
    """The per-file form of :func:`_scan_dropped_options`."""
    from py_ci_shared import kwarg_forwarding as kwf

    return kwf.find_dropped_variant_params.per_file(_files(), REPO_ROOT, delegates=DELEGATES)


@checked_per_file(_dropped_options_check)
def _scan_dropped_options():
    """Call the shared gate; registered for the shared pass."""
    return run_check(_dropped_options_check())


def _args_not_passed_check():
    """The per-file form of :func:`_scan_args_not_passed`."""
    from py_ci_shared import kwarg_forwarding as kwf

    return kwf.find_available_but_not_passed.per_file(_files(), REPO_ROOT, delegates=DELEGATES)


@checked_per_file(_args_not_passed_check)
def _scan_args_not_passed():
    """Call the shared gate; registered for the shared pass."""
    return run_check(_args_not_passed_check())


def _delegate_state_loss_check():
    """The per-file form of :func:`_scan_delegate_state_loss`."""
    from py_ci_shared import kwarg_forwarding as kwf

    return kwf.find_delegate_state_loss.per_file(_files(), REPO_ROOT)


@checked_per_file(_delegate_state_loss_check)
def _scan_delegate_state_loss():
    """Call the shared gate; registered for the shared pass."""
    return run_check(_delegate_state_loss_check())


_dropped_options = gates.add(_scan_dropped_options)
_args_not_passed = gates.add(_scan_args_not_passed)
_delegate_state_loss = gates.add(_scan_delegate_state_loss)


def test_wrappers_forward_what_they_wrap():
    """No dropped variant option, no in-scope argument left out and no delegate state lost, beyond the allow table."""
    found = [*_dropped_options(), *_args_not_passed(), *_delegate_state_loss()]
    unexpected = [repr(f) for f in found if f.key not in ALLOWED]
    assert not unexpected, "forward the argument, or allow it here with the reason: " + "; ".join(unexpected)
    stale = sorted(set(ALLOWED) - {f.key for f in found})
    assert not stale, f"allow-table entries that no longer occur: {stale}"
    assert all(str(r).strip() for r in ALLOWED.values())
