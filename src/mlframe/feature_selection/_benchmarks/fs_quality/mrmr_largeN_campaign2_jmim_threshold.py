"""Large-n MRMR CAMPAIGN #2 -- can a stricter stopping floor fix jmim's over-selection? (checkpointed / resumable)

MOTIVATION (from campaign #1, mrmr_largeN_campaign.py)
------------------------------------------------------
Campaign #1 found ``redundancy_aggregator='jmim'`` (Bennasar 2015) WINS downstream holdout (33/1/26 paired) yet LOSES F1
(9/51) at large n: JMIM preserves synergy CMIM discards, so it keeps recalling genuine drivers -- but it ALSO keeps adding
low-marginal-gain features (the correlated decoys), tanking precision. jmim was shipped as an opt-in, not a default, precisely
because of that over-selection. This campaign tests the obvious remedy: pair jmim with a STRICTER SELECTION STOPPING FLOOR so
the decoy tail is cut while the synergy-preserving recall is kept -- i.e. recover jmim's holdout win AT a precision that finally
clears the default on F1 too. If a (jmim + floor) pair wins the MAJORITY of paired cells on BOTH holdout AND F1 across the
majority of (scenario, n) groups, it is a genuine default-flip candidate; otherwise jmim stays an opt-in and we say so with data.

THE KNOB (chosen after a calibration probe -- NOT the relevance floor)
----------------------------------------------------------------------
The intuitive lever -- raising the marginal-gain stopping floor ``min_relevance_gain_frac`` -- was PROBED and REJECTED: jmim's
over-selected decoys are driver-COPIES (driver + small noise), so they carry HIGH marginal relevance and the floor (which cuts
LOW-gain noise) leaves them untouched (jmim_floor2x/5x selected an identical set to jmim across seeds). The decoy problem is a
REDUNDANCY/uniqueness problem, not a relevance-magnitude one, so we use the levers that actually bit in the probe:

  * ``bur_lambda`` (MRwMR-BUR unique-relevance bonus, Gao 2022): additive bonus for relevance that NO already-selected feature can
    explain. A decoy's relevance is fully explained by the driver it copies -> ~zero unique relevance -> demoted below the genuine
    drivers. Probe (n=4000, seeds 0-2): ``bur_lambda=0.5`` dropped every decoy -> precision 1.0 (vs jmim 0.67), recall kept.
  * ``cmi_perm_stop`` (CMI-permutation stopping, Yu-Principe 2019): replaces the floor with a permutation null test on each
    candidate's conditional MI. Probe: bit jmim's tail variably, occasionally ideal (full driver recovery, prec=rec=1.0).
  * ``relaxmrmr_alpha`` (RelaxMRMR 3-D redundancy) was probed at 0.5/1.0 and was INERT (identical to jmim) -> excluded.

VARIANTS SWEPT (bounded, single-knob deltas on jmim; all verified to change selection AND time-bounded at n=100k: ~140-266s)
---------------------------------------------------------------------------------------------------------------------------
  * ``default``       -- production defaults. Baseline every variant is scored against (reused from campaign #1 semantics).
  * ``jmim``          -- ``redundancy_aggregator='jmim'``. Reproduces campaign #1's holdout-winning-but-over-selecting jmim.
  * ``jmim_bur05``  -- jmim + ``bur_lambda=0.5`` (unique-relevance bonus; the leading precision-fix hypothesis).
  * ``jmim_cmiperm``  -- jmim + ``cmi_perm_stop=True`` (permutation-null stopping; the alternative tail-cutter).

DGP / METRICS / SPLIT / CHECKPOINT are REUSED VERBATIM from mrmr_largeN_campaign.py (same known-ground-truth drivers + decoys +
mixed-cardinality noise; exact precision/recall vs the driver set; disjoint-holdout GBM R2/AUC; per-cell JSONL append + fsync +
resume-skip). Only the variant set and the result file differ, so campaign #1 and #2 results never collide and stay comparable.

BOUNDED COMPUTE
---------------
fits = variants(4) x scenarios(2) x n(2: 20k,100k) x p(1: 300) x seeds(15) = 240 fits (~5 h wall, inside the authorized budget).
Smoke: --smoke (n=2000, p=40, 2 seeds, regression only). Resume: re-run the same command. Summarize: --summarize.
"""
from __future__ import annotations
from typing import Any

import argparse
import functools
import os
import sys
from pathlib import Path


from mlframe.feature_selection._benchmarks.fs_quality._bench_shared import build_mrmr, cell_key, evaluate_cell, load_rows, print_campaign_summary, run_cells

# Reuse campaign #1's DGP, downstream scorer, checkpoint I/O and F1 helper verbatim -- identical evaluation, comparable results.
from mlframe.feature_selection._benchmarks.fs_quality.mrmr_largeN_campaign import (
    _append_row,
    _downstream_score,
    _f1,
    _load_done,
    _make_dgp,
)

RESULTS_DIR = Path(__file__).resolve().parent / "_results"
FULL_JSONL = RESULTS_DIR / "mrmr_largeN_campaign2_jmim_threshold.jsonl"
SMOKE_JSONL = RESULTS_DIR / "mrmr_largeN_campaign2_jmim_threshold_smoke.jsonl"

# Single-knob deltas layered on the shared base kwargs. ``default`` is the baseline.
VARIANTS: dict[str, dict] = {
    "default": {},
    "jmim": {"redundancy_aggregator": "jmim"},
    "jmim_bur05": {"redundancy_aggregator": "jmim", "bur_lambda": 0.5},
    "jmim_cmiperm": {"redundancy_aggregator": "jmim", "cmi_perm_stop": True},
}

SCENARIOS = ("regression", "classification")


_build_mrmr = functools.partial(build_mrmr, variants=VARIANTS)


def _run_cell(variant: str, scenario: str, n: int, p: int, seed: int) -> dict:
    return evaluate_cell(variant, scenario, n, p, seed, _make_dgp, _build_mrmr, _downstream_score)


_cell_key = cell_key


def run_campaign(smoke: bool) -> None:
    path = SMOKE_JSONL if smoke else FULL_JSONL
    n_values: Any
    p_values: Any
    seeds: Any
    scenarios: Any
    if smoke:
        n_values, p_values, seeds, scenarios = (2000,), (40,), list(range(2)), ("regression",)
    else:
        n_values = (20000, 100000)
        p_values = (150, 300) if os.environ.get("FULL_P_SWEEP") else (300,)
        seeds, scenarios = list(range(15)), SCENARIOS

    cells = [(v, s, n, p, seed) for v in VARIANTS for s in scenarios for n in n_values for p in p_values for seed in seeds]
    run_cells("campaign2", cells, path, _run_cell, _load_done, _append_row, smoke, width=13)


def summarize(smoke: bool) -> None:
    path = SMOKE_JSONL if smoke else FULL_JSONL
    if not path.exists():
        print(f"[summarize] no results file: {path}")
        return
    rows = load_rows(path)
    if not rows:
        print(f"[summarize] empty: {path}")
        return
    print_campaign_summary(
        rows,
        VARIANTS,
        _f1,
        width=13,
        verdict_lines=[
            "[verdict] A (jmim + floor) variant is a DEFAULT-FLIP candidate only if it wins the MAJORITY of paired cells on BOTH",
            "          holdout AND F1 across the majority of (scenario, n) groups. The whole point: keep jmim's holdout win while",
            "          the stricter floor lifts F1 over default. Single-seed / single-group wins do NOT count (selectors are high-variance).",
        ],
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Large-n MRMR campaign #2: jmim x stricter stopping floor (checkpointed / resumable).")
    ap.add_argument("--smoke", action="store_true", help="Tiny smoke run (n=2000, p=40, 2 seeds, regression only).")
    ap.add_argument("--summarize", action="store_true", help="Aggregate the JSONL into a verdict-ready table (no fitting).")
    args = ap.parse_args(argv)
    if args.summarize:
        summarize(smoke=args.smoke)
        return 0
    run_campaign(smoke=args.smoke)
    return 0


if __name__ == "__main__":
    sys.exit(main())
