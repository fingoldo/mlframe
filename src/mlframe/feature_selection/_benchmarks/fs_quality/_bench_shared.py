"""Shared helpers for the ``mrmr_*`` fs_quality benchmark family: small utilities independently
duplicated across those scripts, consolidated here so a fix can't silently drift out of sync
across copies. Each benchmark script stays independently runnable from this same
``_benchmarks/fs_quality/`` directory -- only the literal duplicated bodies move here.
"""
from __future__ import annotations

from typing import Any
import numpy as np


def build_mrmr(variant, seed: int, variants):
    """Build an MRMR instance for ``variant`` (raw-index-only support_, exact precision/recall against a known
    driver index set): fixed base kwargs overridden by ``variants[variant]``."""
    from mlframe.feature_selection.filters import MRMR

    base: dict[str, Any] = dict(
        fe_max_steps=0,
        interactions_max_order=1,
        full_npermutations=3,
        baseline_npermutations=2,
        random_seed=seed,
        use_gpu=False,
        n_jobs=1,
        verbose=0,
        cv=2,
    )
    base.update(variants[variant])
    return MRMR(**base)


def cell_key(row: dict) -> tuple:
    """Group-by key for one campaign result row: (variant, scenario, n, p, seed)."""
    return (row["variant"], row["scenario"], int(row["n"]), int(row["p"]), int(row["seed"]))


def mean_or_nan(vals) -> float:
    """Mean of the non-None values in ``vals``, or NaN if all are None."""
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else float("nan")


def evaluate_cell(variant, scenario, n, p, seed, make_dgp, build, downstream) -> dict:
    """Run one campaign cell: draw the DGP, split 70/30 train/holdout, fit the selector on train, score precision, recall and holdout.

    ``make_dgp(n=, p=, scenario=, seed=)`` returns ``(X, y, relevant)``; ``build(variant, scenario, seed)`` returns the selector;
    ``downstream(X_tr, y_tr, X_ho, y_ho, sel_idx, scenario)`` returns the holdout score. Shared by both largeN campaigns so a change
    to the evaluation reaches both (12-F80).
    """
    import time

    X, y, relevant = make_dgp(n=n, p=p, scenario=scenario, seed=seed)
    # Disjoint train / holdout split. The selector fits on TRAIN; the downstream model trains on TRAIN-selected and scores on HOLDOUT.
    rng = np.random.default_rng(seed + 7919)
    perm = rng.permutation(n)
    cut = int(0.7 * n)
    tr_idx, ho_idx = perm[:cut], perm[cut:]
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_ho, y_ho = X[ho_idx], y[ho_idx]

    sel = build(variant, scenario, seed)
    t0 = time.perf_counter()
    sel.fit(X_tr, y_tr)
    fit_s = time.perf_counter() - t0

    sel_idx = sorted(int(i) for i in sel.get_support(indices=True).tolist())
    relevant_set, sel_set = set(relevant), set(sel_idx)
    tp = len(sel_set & relevant_set)
    precision = tp / len(sel_set) if sel_set else 0.0
    recall = tp / len(relevant_set) if relevant_set else 0.0
    holdout = downstream(X_tr, y_tr, X_ho, y_ho, sel_idx, scenario)
    return {
        "variant": variant, "scenario": scenario, "n": n, "p": p, "seed": seed,
        "n_selected": len(sel_idx), "selected": sel_idx, "relevant": relevant,
        "tp": tp, "precision": precision, "recall": recall, "holdout_score": holdout, "fit_s": fit_s,
    }


def run_cells(tag, cells, path, run_cell, load_done, append_row, smoke, width) -> None:
    """Run the not-yet-done ``cells`` (variant, scenario, n, p, seed) in order, appending each row to ``path`` as it finishes."""
    import time

    done = load_done(path)
    total = len(cells)
    print(f"[{tag}] mode={'smoke' if smoke else 'full'} total_cells={total} already_done={len(done)} -> {path.name}", flush=True)
    for i, (variant, scenario, n, p, seed) in enumerate(cells, 1):
        key = (variant, scenario, n, p, seed)
        if key in done:
            print(f"[{i}/{total}] SKIP (done) {key}", flush=True)
            continue
        t0 = time.perf_counter()
        row = run_cell(variant=variant, scenario=scenario, n=n, p=p, seed=seed)
        append_row(path, row)
        done.add(key)
        print(
            f"[{i}/{total}] {variant:>{width}} {scenario:<14} n={n:<7} p={p:<4} seed={seed:<2} "
            f"prec={row['precision']:.3f} rec={row['recall']:.3f} hold={row['holdout_score']} "
            f"nsel={row['n_selected']} fit={row['fit_s']:.1f}s wall={time.perf_counter() - t0:.1f}s",
            flush=True,
        )
    print(f"[{tag}] complete: {total} cells in {path.name}", flush=True)


def load_rows(path) -> list:
    """Read the JSONL rows of a campaign file, skipping blank and truncated lines."""
    import json

    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return rows


def print_campaign_summary(rows, variants, f1, width, verdict_lines) -> None:
    """Print the per-group means and the paired win/tie/loss counts against ``default``, then ``verdict_lines``."""
    from collections import defaultdict

    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["variant"], r["scenario"], int(r["n"]), int(r["p"]))].append(r)

    print("\n=== per-(variant, scenario, n, p) MEANS ===")
    header = f"{'variant':>{width}} {'scenario':<14} {'n':>7} {'p':>4} {'prec':>6} {'rec':>6} {'F1':>6} {'hold':>7} {'nsel':>5} {'cells':>5}"
    print(header)
    print("-" * len(header))
    for key in sorted(groups):
        g = groups[key]
        prec, rec = mean_or_nan([r["precision"] for r in g]), mean_or_nan([r["recall"] for r in g])
        f1v = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        hold = mean_or_nan([r["holdout_score"] for r in g])
        nsel = mean_or_nan([r["n_selected"] for r in g])
        v, s, n, p = key
        print(f"{v:>{width}} {s:<14} {n:>7} {p:>4} {prec:>6.3f} {rec:>6.3f} {f1v:>6.3f} {hold:>7.4f} {nsel:>5.1f} {len(g):>5}")

    by_cellseed: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        by_cellseed[(r["scenario"], int(r["n"]), int(r["p"]), int(r["seed"]))][r["variant"]] = r

    print("\n=== WIN COUNTS vs 'default' (paired per scenario/n/p/seed) ===")
    win_hold: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])  # [wins, ties, losses]
    win_f1: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for cell_variants in by_cellseed.values():
        if "default" not in cell_variants:
            continue
        base = cell_variants["default"]
        base_hold, base_f1 = base["holdout_score"], f1(base)
        for v, r in cell_variants.items():
            if v == "default":
                continue
            if r["holdout_score"] is not None and base_hold is not None:
                d = r["holdout_score"] - base_hold
                win_hold[v][0 if d > 1e-4 else (2 if d < -1e-4 else 1)] += 1
            df1 = f1(r) - base_f1
            win_f1[v][0 if df1 > 1e-4 else (2 if df1 < -1e-4 else 1)] += 1

    dropped: dict[str, int] = defaultdict(int)  # cells whose downstream fit failed (holdout_score None): they are absent from the holdout W/T/L (12-F79)
    for r in rows:
        if r["holdout_score"] is None:
            dropped[r["variant"]] += 1
    for v in [x for x in variants if x != "default"]:
        w, t, lo = win_hold[v]
        w2, t2, lo2 = win_f1[v]
        print(f"  {v:>{width}}: holdout W/T/L = {w}/{t}/{lo}   |   F1 W/T/L = {w2}/{t2}/{lo2}   |   holdout cells without a score = {dropped[v]}")
    print()
    for line in verdict_lines:
        print(line)
