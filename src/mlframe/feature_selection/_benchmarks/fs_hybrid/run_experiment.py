"""Phase 0 runner for the pre-registered feature-selection benchmark (`docs/BENCHMARK_PREREGISTRATION.md`).

This benchmark is designed and run by the author of one of the arms it judges. The scenario distribution
is not a sample from any real problem population.

What one cell is::

    outer:  honest holdout, cut ONCE per (scenario, dataset_seed)
    arm:    arm.fit(train)  ->  a feature ranking (see `_matched_k`)
    score:  downstream PANEL {logistic, LightGBM} on the holdout, at matched K = 1x/2x/5x the target-set
            size, plus the arm's self-chosen K reported separately

`all-features` is the null hypothesis, not a baseline row: it is run as an arm on every single cell so
that every other arm has a paired partner on the identical holdout. The aggregation in `analyze.py` scores
each arm as a paired per-`dataset_seed` difference against it and reports every scenario where nothing
clears it as `FS does not pay here`.

Cost is `n_model_fits`, which is deterministic. Wall-clock is recorded but advisory: this host routinely
runs over a hundred python processes, so every figure using it must say so.

Results are JSONL, one object per cell, resumable: the cell key is a sha256 over the canonically encoded
cell spec, and a cell that fails writes its status (`error` / `timeout` / `crashed` / `oom`) rather than
disappearing from the file.
"""

from __future__ import annotations

import copy
import logging
from collections import Counter
import os
import time
import traceback
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ._anchor import measure_anchor
from ._runner_pool import resolve_workers
from ._tiers import TIER_NAMES, estimate, format_estimate, get_tier, scenarios_for
from ._cell_store import JsonlCellStore
from ._memo import drain_memo_caches
from ._manifest import build_manifest, load_manifest, write_manifest
from ._leaderboard import NULL_ARM
from ._matched_k import SELF_CHOSEN_K, Ranking, cut_at_k, k_grid_for_bed, ranking_from_arm_result
from ._panel import PANEL_MEMBERS, assert_wrapper_estimator_differs, base_rate_scores, fit_and_score_panel, normalized_skill
from ._protocol_types import PROTOCOL_VERSION, CellSpec, classify_exception

logger = logging.getLogger(__name__)

__all__ = ["OUT_DIR", "RESULTS_PATH", "build_arm_roster", "run_cell", "run_grid", "main"]

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_results")
RESULTS_PATH = os.path.join(OUT_DIR, "protocol_results.jsonl")

# Development range per the pre-registration's reserved seeds; [1000..1099] is report-only.
DEV_DATASET_SEEDS: Tuple[int, ...] = (0, 1, 2)
# `cv_seed` is a NUISANCE axis: replication budget never goes here. More than one value only buys the
# selection-instability spread reported alongside the headline.
CV_SEEDS: Tuple[int, ...] = (0,)

HOLDOUT_FRACTION = 0.4

ScenarioGen = Callable[[int], Tuple[pd.DataFrame, np.ndarray, Dict[str, Any]]]


def compute_auc_mean(aucs: Dict[str, Optional[float]]) -> Optional[float]:
    """Return the mean of the panel's non-``None`` AUCs, or ``None`` when every model failed.

    The gate is "any value is not None", never ``any(aucs.values())``. A model that legitimately scores
    exactly 0.0 -- a systematically inverted classifier, rare but real -- is falsy, so the truthy form
    reports ``None`` for a cell that produced a genuine result and drops the only surviving measurement.

    Restored after a refactor removed it while its regression test kept importing it. That is a COLLECTION
    error, and pytest-split collects the whole tree in every shard, so one missing name failed all of them
    rather than the single shard that owns the test.
    """
    present = [value for value in aucs.values() if value is not None]
    if not present:
        return None
    return round(float(np.mean(present)), 4)


def _declared_target_size(truth: Dict[str, Any], n_features: int) -> Optional[int]:
    """Return the predeclared primary target-set size, or `None` when the bed declares none.

    Synthetic beds carry it in `truth["base"]`; a bed may also state it outright as
    `truth["declared_target_size"]`. A real bed has no ground truth and declares neither -- that is not an
    error, it selects the absolute K grid instead (pre-registration section 3a). What stays forbidden is
    GUESSING a target size from the data, which would let the K grid be chosen after seeing results.
    """
    base = truth.get("base")
    if base is not None:
        return len(base)
    declared = truth.get("declared_target_size")
    if declared is None:
        return None
    return int(min(int(declared), n_features))


def build_arm_roster(n_features: int, *, k: Optional[int] = None, random_state: int = 0, relevant: Optional[Sequence[str]] = None) -> Dict[str, Callable[[], Any]]:
    """Return `{arm_name: factory}` from the real roster in `_arms`, with `all-features` as the null hypothesis.

    Delegates rather than duplicating: `_arms` is where each arm's verified `score_kind` lives, and a second
    roster here would drift from it silently -- the arm would keep running while its declared score kind no
    longer matched what it returns, which is exactly what the `ArmResult` contract exists to make impossible.
    """
    from ._arms import build_arm_roster as _real_roster

    roster: Dict[str, Callable[[], Any]] = dict(_real_roster(n_features, k=k, random_state=random_state, relevant=relevant))
    if NULL_ARM not in roster:
        raise ValueError(f"the arm roster must contain the null hypothesis {NULL_ARM!r}; got {sorted(roster)}")
    return roster


def _fit_arm(factory: Callable[[], Any], x_train: pd.DataFrame, y_train: np.ndarray, cv_seed: int) -> Tuple[Any, float, float]:
    """Fit one arm, returning `(result_or_fitted_selector, wall_seconds, process_seconds)`.

    An arm exposing a `cv_seed` attribute receives the nuisance seed; the rest simply ignore it.

    Two shapes are accepted. `_arms.BaseArm` exposes `run(X, y) -> ArmResult` and times itself around the
    selector call only, so its own numbers are tighter than anything measured out here and are preferred.
    A bare sklearn-style object exposing `fit` is timed here and returned as-is, which is what the protocol
    tests use; without that fallback every duck-typed test double would have to grow a `run`.
    """
    arm = factory()
    if hasattr(arm, "cv_seed"):
        arm.cv_seed = cv_seed
    runner = getattr(arm, "run", None)
    if callable(runner):
        result = runner(x_train, y_train)
        return result, float(getattr(result, "wall_time_s", 0.0)), float(getattr(result, "process_time_s", 0.0))
    wall0, proc0 = time.perf_counter(), time.process_time()
    arm.fit(x_train, y_train)
    return arm, time.perf_counter() - wall0, time.process_time() - proc0


def _selection_sets(ranking: Ranking, target_size: Optional[int], n_features: int, constant_selection: bool = False) -> Tuple[Dict[str, Optional[List[str]]], str]:
    """Build `({K label: selected columns}, k_grid_mode)` for the matched-K grid plus the self-chosen-K row.

    `constant_selection` is for the `all-features` null hypothesis, whose selection is the whole column
    set at every K label: it is the paired partner every other arm is differenced against, so it must
    carry a value in every matched-K row rather than being skipped as unrankable.

    The mode is returned, not just used, because a synthetic `2k` and a real `k20` label answer different
    questions -- pooling them would average over two different denominators.
    """
    sets: Dict[str, Optional[List[str]]] = {SELF_CHOSEN_K: list(ranking.selected)}
    grid, mode = k_grid_for_bed(target_size, n_features)
    for label, k in grid.items():
        sets[label] = list(ranking.selected) if constant_selection else cut_at_k(ranking, k)
    return sets, mode


# A selection wider than this is not stored column by column: the analyses that read selections (stability
# across seeds, support recovery) are about narrow sets, and a 5000-name list per cell would dominate the
# results file without answering a question anyone asks of it.
MAX_STORED_SELECTION = 500


def _selection_payload(selection_sets: Dict[str, Optional[List[str]]], constant_selection: bool) -> Dict[str, Any]:
    """Return the per-`K` selections in a form worth storing, marking what was deliberately not stored."""
    out: Dict[str, Any] = {}
    for label, cols in selection_sets.items():
        if cols is None:
            out[label] = {"status": "no_ranking"}
        elif constant_selection:
            # The null hypothesis selects every column at every label; naming them adds nothing.
            out[label] = {"status": "all_features", "n": len(cols)}
        elif len(cols) > MAX_STORED_SELECTION:
            out[label] = {"status": "omitted_too_large", "n": len(cols)}
        else:
            out[label] = {"status": "ok", "columns": list(cols)}
    return out


def _declared_relevant(truth: Dict[str, Any]) -> Optional[List[str]]:
    """Return the scenario's declared relevant columns, or `None` when the bed declares no truth.

    A real bed has no ground truth, and `None` says so; an empty list would claim the truth is "nothing
    is relevant", which is a different and false statement.
    """
    relevant = truth.get("relevant")
    base = truth.get("base")
    names = {str(c) for c in (relevant or [])} | {str(c) for c in (base or [])}
    return sorted(names) if names else None


def _recordable_cell_errors() -> tuple:
    """Exceptions a cell records as its status: ordinary errors plus the pytest outcomes a platform guard raises.

    ``pytest.skip`` raises ``Skipped``, a ``BaseException``, and the skip must reach the test that ran the cell
    (see ``tests/feature_selection/_fs_hybrid_cell_skip.py``). ``KeyboardInterrupt`` and ``SystemExit`` are not recorded.
    """
    try:
        import pytest
    except ImportError:
        return (Exception,)
    return (Exception, pytest.skip.Exception, pytest.fail.Exception)


def run_cell(
    spec: CellSpec,
    factory: Callable[[], Any],
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_test: pd.DataFrame,
    y_test: np.ndarray,
    truth: Dict[str, Any],
) -> Dict[str, Any]:
    """Run one cell and return its record. A failure is recorded with its status; an interrupt propagates."""
    record: Dict[str, Any] = dict(spec.as_dict())
    record["cell_key"] = spec.key()
    record["host_contended"] = True
    record["panel"] = list(PANEL_MEMBERS)
    try:
        # Keyed by the names the roster actually builds; a hand-written copy here once went stale and made this
        # guard return "not a wrapper" for every real arm. Imported lazily, as the roster itself is.
        from ._roster import WRAPPER_INTERNAL_ESTIMATOR

        assert_wrapper_estimator_differs(spec.arm, WRAPPER_INTERNAL_ESTIMATOR.get(spec.arm))
        feature_names = [str(c) for c in x_train.columns]
        target_size = _declared_target_size(truth, len(feature_names))
        record["target_size"] = target_size

        # Both of these happen BEFORE the fit and both exist to make its timing quotable. The drain
        # removes the memoized fit that this benchmark's own design guarantees a hit on; the anchor
        # records how fast this machine is at this instant, so the wall-clock can be expressed as a ratio
        # rather than as a second. A cell that cannot verify its drain carries `memo_drained=False`, which
        # invalidates its timing instead of publishing a dictionary lookup as an arm's cost.
        record.update(drain_memo_caches().as_dict())
        record.update(measure_anchor().as_dict())

        arm, wall_s, proc_s = _fit_arm(factory, x_train, y_train, spec.cv_seed)
        record["wall_time_s"] = round(wall_s, 3)
        record["process_time_s"] = round(proc_s, 3)

        # Tie-breaking is seeded per cell rather than left to column order: an arm that ties every
        # survivor would otherwise inherit the spec's column order, which on a generated bed is the
        # answer key itself.
        # Derived from both seeds jointly: ``dataset * 1000 + cv`` collided once cv_seed reached 1000 (12-F100).
        tie_seed = int(np.random.SeedSequence([int(spec.dataset_seed), int(spec.cv_seed)]).generate_state(1)[0])
        ranking = ranking_from_arm_result(arm, feature_names, tie_break_seed=tie_seed)
        record["score_kind"] = ranking.score_kind
        record["ranking_coverage"] = round(ranking.coverage, 4)
        record["largest_tie_group"] = int(ranking.largest_tie_group)
        # The arm's own internal optimum, kept so the winner's-curse column can compare it against the
        # honest holdout. An arm that reports none records None: unknown is not zero optimism.
        selection_score = getattr(arm, "selection_score", None)
        record["selection_score"] = None if selection_score is None else float(selection_score)
        metric = getattr(arm, "selection_metric", None)
        record["selection_metric"] = None if metric is None else str(metric)
        record["n_selected_self"] = len(ranking.selected)

        base_rate = base_rate_scores(y_train, y_test)
        record["base_rate"] = base_rate

        scores: Dict[str, Any] = {}
        # The field on ArmResult is `n_model_fits`, no trailing underscore. Reading the sklearn-style name
        # made the ARM term silently zero, so the pre-registered primary cost axis was measuring the
        # downstream panel alone -- rfecv and variance-sort reported the same cost while their wall-clock
        # differed by four orders of magnitude. Unmeasured is recorded as unknown, never as zero: an arm
        # whose fits nobody counted is not a free arm.
        arm_fits = getattr(arm, "n_model_fits", None)
        arm_fits_known = arm_fits is not None
        total_fits = int(arm_fits) if arm_fits is not None else 0
        selection_sets, k_grid_mode = _selection_sets(ranking, target_size, len(feature_names), constant_selection=(spec.arm == NULL_ARM))
        record["k_grid_mode"] = k_grid_mode
        # Identical column lists (the null arm's constant selection at every K label) score identically: fit the panel
        # once per distinct list and reuse the block, counting its fits once (12-F72).
        panel_blocks: Dict[Tuple[str, ...], Dict[str, Any]] = {}
        for label, cols in selection_sets.items():
            if cols is None:
                # `score_kind == "none"`: the arm supplies no order, so it has no matched-K row at all.
                # Synthesising one would silently compare a different statistic against every other arm.
                scores[label] = {"skipped": "no_ranking"}
                continue
            cols_key = tuple(str(c) for c in cols)
            if cols_key in panel_blocks:
                scores[label] = copy.deepcopy(panel_blocks[cols_key])
                continue
            block = fit_and_score_panel(x_train, y_train, x_test, y_test, cols)
            block["n_features"] = len(cols)
            block["skill"] = {member: normalized_skill(metrics["brier"], base_rate["brier"]) for member, metrics in block["models"].items() if "brier" in metrics}
            block["auc_mean"] = compute_auc_mean({member: metrics.get("roc_auc") for member, metrics in block["models"].items()})
            total_fits += int(block.pop("n_model_fits", 0))
            block.pop("base_rate", None)
            scores[label] = block
            panel_blocks[cols_key] = block

        record["scores"] = scores
        # Selections are persisted, not just their sizes: stability across seeds and support recovery
        # against the declared truth are both properties of WHICH columns were chosen, and neither can be
        # recovered from a count afterwards. A selection too wide to be worth storing is marked as omitted
        # rather than dropped, so an analysis can tell "not stored" from "nothing selected".
        record["selected"] = _selection_payload(selection_sets, spec.arm == NULL_ARM)
        record["truth_relevant"] = _declared_relevant(truth)
        # The bed's pre-run prediction about which arms it defeats, carried into the results so the
        # report can score the forecast without a second source that could disagree with the run.
        record["expected_to_break"] = sorted(str(arm) for arm in (truth.get("expected_to_break") or ()))
        # The bed's structural hash, so a result can be replayed against the library months later and the
        # replay can say whether the bed was edited in between rather than silently rebuilding a different one.
        record["spec_hash"] = truth.get("spec_hash")
        record["n_model_fits"] = total_fits if arm_fits_known else None
        record["n_model_fits_panel_only"] = not arm_fits_known
        # Split, because the total is the same for every arm up to its own contribution: the downstream
        # panel is paid identically by all of them, so a total makes a free filter and a costly one look
        # alike (both read 8 on a two-model panel) and the cost axis stops discriminating.
        own_fits = int(arm_fits) if arm_fits is not None else 0
        record["n_model_fits_arm"] = own_fits if arm_fits_known else None
        record["n_model_fits_panel"] = total_fits - own_fits
        record["status"] = "ok"
    except _recordable_cell_errors() as exc:  # a crashed cell is data, not an absence -- record and continue
        record["status"] = classify_exception(exc)
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc()[-2000:]
        logger.warning("cell %s/%s seed=%s failed (%s): %s", spec.scenario, spec.arm, spec.dataset_seed, record["status"], exc)
    return record


def _default_scenarios() -> List[Tuple[str, ScenarioGen]]:
    """Return the scenario list: the synthetic beds by default, real cached beds when requested."""
    spec = os.environ.get("FS_HYBRID_SCENARIOS", "default").strip()
    if spec in ("", "default"):
        from .synth import make_dataset

        return [("default", lambda seed: make_dataset(n_samples=5000, seed=seed))]

    if spec in ("real", "real_all"):
        from ._real_beds import real_bed_scenarios

        return list(real_bed_scenarios(include_ineligible=(spec == "real_all")))

    if spec == "adversarial":
        from .scenarios import ADVERSARIAL_SCENARIOS, make

        return [(name, (lambda nm: (lambda seed: make(nm, seed)))(name)) for name in ADVERSARIAL_SCENARIOS]

    from .hard_synth2 import HARD_SCENARIOS

    names = list(HARD_SCENARIOS) if spec == "all" else [s.strip() for s in spec.split(",") if s.strip()]
    out: List[Tuple[str, ScenarioGen]] = []
    for name in names:
        if name not in HARD_SCENARIOS:
            raise SystemExit(f"unknown scenario {name!r}; available: default, all, {list(HARD_SCENARIOS)}")
        out.append((name, (lambda fn: (lambda seed: fn(seed)))(HARD_SCENARIOS[name])))
    return out


def _log_status_summary(status_counts: "Counter[str]") -> Optional[str]:
    """Log, and return, how many cells of this run ended in a non-ok status; ``None`` when all were ok.

    A failed cell is recorded as data and the grid carries on, and on a resumed run those keys count as done unless ``--retry-failed`` is passed, so a
    fixed bug was never re-run and the failures were visible only as one WARNING line each. One summary at the end says how many there were (12-F74).
    """
    failed = {status: n for status, n in status_counts.items() if status != "ok"}
    if not failed:
        return None
    message = (
        f"{sum(failed.values())} of {sum(status_counts.values())} cells executed in this run did not finish ok ({', '.join(f'{k}={v}' for k, v in sorted(failed.items()))}); "
        "on a resumed run these keys count as done unless --retry-failed is passed"
    )
    logger.warning("run_grid: %s", message)
    return message


def _record_failed_bed(
    store: JsonlCellStore,
    done: set,
    scenario_name: str,
    dataset_seed: int,
    cv_seeds: Sequence[int],
    exc: BaseException,
) -> List[str]:
    """Record a bed that could not be generated or split as one failed null-arm cell per cv seed; returns the status of each record written."""
    statuses: List[str] = []
    for cv_seed in cv_seeds:
        spec = CellSpec(
            scenario=scenario_name,
            arm=NULL_ARM,
            dataset_seed=dataset_seed,
            cv_seed=int(cv_seed),
            protocol_version=PROTOCOL_VERSION,
            config={"holdout_fraction": HOLDOUT_FRACTION, "panel": list(PANEL_MEMBERS)},
        )
        if spec.key() in done:
            continue
        record = dict(spec.as_dict())
        record["cell_key"] = spec.key()
        record["status"] = classify_exception(exc)
        record["error"] = f"bed setup failed: {type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc()[-2000:]
        store.append(record)
        statuses.append(str(record["status"]))
    return statuses


def _narrow_roster_to_arms(cell_roster: Dict[str, Callable[[], Any]], arms: Sequence[str], scenario_name: str, n_columns: int) -> Dict[str, Callable[[], Any]]:
    """Keep the requested arms plus the null hypothesis; a name no roster builds at any width is a typo and raises."""
    wanted = set(arms) | {NULL_ARM}
    missing = wanted - set(cell_roster)
    # Two different absences. A name no roster builds at ANY width is a typo and must stop the run. A
    # quadratic wrapper is simply not built past its width cap, and skipping it on this bed is the tier
    # doing what it declared -- raising would make every wide bed unrunnable for any grid naming one.
    unknown = missing - set(build_arm_roster(1, relevant=["_"]))
    if unknown:
        raise ValueError(f"these arms were requested but the roster has no such name: {sorted(unknown)}")
    if missing:
        logger.info("bed %s (%d columns): width-gated arms not built here: %s", scenario_name, n_columns, sorted(missing))
    return {name: factory for name, factory in cell_roster.items() if name in wanted}


def run_grid(
    scenarios: Optional[Sequence[Tuple[str, ScenarioGen]]] = None,
    roster: Optional[Dict[str, Callable[[], Any]]] = None,
    dataset_seeds: Sequence[int] = DEV_DATASET_SEEDS,
    cv_seeds: Sequence[int] = CV_SEEDS,
    results_path: str = RESULTS_PATH,
    resume: bool = True,
    retry_failed: bool = False,
    arms: Optional[Sequence[str]] = None,
) -> int:
    """Run the whole grid, appending one JSONL record per cell. Returns the number of cells executed.

    `arms` narrows the roster by name, for a tier that runs a subset. The null hypothesis is kept whatever
    the filter says: every other arm is scored as a paired difference against it, so a grid without it has
    no comparator at all and its cells cannot be analysed.
    """
    if len(set(int(s) for s in cv_seeds)) != 1:
        # CellSpec.key() includes cv_seed, so several of them would write the same (arm, scenario, dataset_seed) once per
        # cv_seed and double-count it in every per-dataset_seed analysis (12-F75).
        raise ValueError(f"run_grid takes exactly one cv_seed, got {list(cv_seeds)!r}; run the grid once per cv_seed")
    scenarios = list(scenarios if scenarios is not None else _default_scenarios())
    if roster is not None and NULL_ARM not in roster:
        raise ValueError(f"the roster must contain the null hypothesis {NULL_ARM!r} on every cell")

    store = JsonlCellStore(results_path)
    # A failure caused by a fixed adapter bug must be retried, or the arm keeps carrying a reliability penalty
    # and a seed count it no longer deserves. A deterministic crash simply re-pays its cost; that is the trade
    # this flag makes explicit instead of deciding it for the caller.
    done = store.completed_keys({"ok"} if retry_failed else None) if resume else set()
    executed = 0
    status_counts: Counter = Counter()
    manifest_written = False

    for scenario_name, gen in scenarios:
        for dataset_seed in dataset_seeds:
            try:
                x_all, y_all, truth = gen(int(dataset_seed))
                x_train, x_test, y_train, y_test = train_test_split(x_all, y_all, test_size=HOLDOUT_FRACTION, random_state=int(dataset_seed), stratify=y_all)
                # Built per scenario, not once for the grid: the fixed-cardinality arms (random-k, variance-sort)
                # need this bed's feature count, and a roster carried over from a wider bed would ask them for
                # more columns than exist here.
                cell_roster = dict(roster) if roster is not None else build_arm_roster(int(x_all.shape[1]), random_state=int(dataset_seed), relevant=_declared_relevant(truth))
            except _recordable_cell_errors() as exc:
                # A bed that cannot be generated or split (a single-class draw, a failing generator) is recorded as a failed
                # cell of the null arm and the grid carries on, instead of aborting every later bed (12-F73).
                for status in _record_failed_bed(store, done, scenario_name, int(dataset_seed), cv_seeds, exc):
                    executed += 1
                    status_counts[status] += 1
                logger.warning("bed %s seed=%s could not be set up (%s: %s); recorded as a failed null-arm cell", scenario_name, dataset_seed, type(exc).__name__, exc)
                continue
            if arms is not None:
                cell_roster = _narrow_roster_to_arms(cell_roster, arms, scenario_name, int(x_all.shape[1]))
            if NULL_ARM not in cell_roster:
                raise ValueError(f"the roster must contain the null hypothesis {NULL_ARM!r} on every cell")
            if not manifest_written:
                # Written once, on the first roster, and never rewritten: a resumed run that redeclared
                # itself would declare exactly the seeds it ended up running, which is the opposite of a
                # declaration. An existing manifest is left alone for the same reason.
                manifest_written = True
                if load_manifest(results_path) is None:
                    write_manifest(
                        results_path,
                        build_manifest(
                            results_path=results_path,
                            scenarios=[name for name, _ in scenarios],
                            arms=sorted(cell_roster),
                            dataset_seeds=dataset_seeds,
                            cv_seeds=cv_seeds,
                            protocol_version=PROTOCOL_VERSION,
                        ),
                    )
            for arm_name, factory in cell_roster.items():
                for cv_seed in cv_seeds:
                    spec = CellSpec(
                        scenario=scenario_name,
                        arm=arm_name,
                        dataset_seed=int(dataset_seed),
                        cv_seed=int(cv_seed),
                        protocol_version=PROTOCOL_VERSION,
                        config={"holdout_fraction": HOLDOUT_FRACTION, "panel": list(PANEL_MEMBERS)},
                    )
                    if spec.key() in done:
                        continue
                    record = run_cell(spec, factory, x_train, np.asarray(y_train), x_test, np.asarray(y_test), truth)
                    store.append(record)
                    executed += 1
                    status_counts[str(record.get("status"))] += 1
                    logger.info(
                        "cell %s/%s seed=%s cv=%s -> %s (fits=%s)",
                        scenario_name,
                        arm_name,
                        dataset_seed,
                        cv_seed,
                        record["status"],
                        record.get("n_model_fits"),
                    )
    _log_status_summary(status_counts)
    return executed


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Run one tier of the grid, or price it without running anything.

    `--dry-run` exists because the difference between the tiers is the difference between a coffee break
    and two days, and that is not a thing to discover forty hours in. It prices the chosen tier from the
    per-arm medians of whatever run is already on disk and prints the prediction, naming the arms it could
    not price so the figure reads as the floor it is.
    """
    import argparse

    parser = argparse.ArgumentParser(description="Run the pre-registered feature-selection benchmark")
    parser.add_argument("--tier", default="nightly", choices=list(TIER_NAMES), help="run size; see `_tiers` for what each is for")
    parser.add_argument("--dry-run", action="store_true", help="price the tier from an earlier run's medians and exit without running a cell")
    parser.add_argument("--results", default=RESULTS_PATH)
    parser.add_argument("--no-resume", action="store_true", help="re-run cells already present in the results file")
    parser.add_argument("--retry-failed", action="store_true", help="re-run cells recorded with a non-ok status")
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    os.makedirs(OUT_DIR, exist_ok=True)
    tier = get_tier(str(args.tier))

    scenarios = scenarios_for(tier.source)
    if tier.scenarios is not None:
        wanted = set(tier.scenarios)
        # A tier naming a bed its own source does not have is a stale tier, not a smaller run.
        missing = wanted - {name for name, _ in scenarios}
        if missing:
            raise SystemExit(f"tier {tier.name!r} names beds the {tier.source!r} source does not provide: {sorted(missing)}")
        scenarios = [pair for pair in scenarios if pair[0] in wanted]

    store = JsonlCellStore(args.results)
    if args.dry_run:
        history = store.load()
        roster_names = sorted(build_arm_roster(50)) if tier.arms is None else list(tier.arms)
        for line in format_estimate(estimate(tier, [name for name, _ in scenarios], roster_names, history, workers=resolve_workers())):
            print(line)
        return

    # Refuses rather than warns: the two halves of a mixed-schema file disagree about what a field means,
    # and resume is exactly where nobody is watching the output.
    store.assert_single_schema_version()
    executed = run_grid(
        scenarios=scenarios,
        dataset_seeds=tier.dataset_seeds,
        cv_seeds=tier.cv_seeds,
        results_path=str(args.results),
        resume=not args.no_resume,
        retry_failed=bool(args.retry_failed),
        arms=tier.arms,
    )
    logger.info("DONE tier=%s executed=%d results=%s", tier.name, executed, args.results)


if __name__ == "__main__":
    main()
