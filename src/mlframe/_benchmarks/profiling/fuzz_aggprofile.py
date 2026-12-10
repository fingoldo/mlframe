"""Aggregating random-combo profiler + bug-hunt over the fuzz combo space.

Why this exists: ad-hoc profiling that varies only the MODEL (and uses default
configs) never exercises the encoding / imputer / scaler / outlier / MRMR-FE
branches that the fuzz axes route through. This reuses the fuzz harness's exact
per-combo config application (preprocessing / outlier / feature-selection /
mrmr) over many RANDOM non-torch combos, accumulating mlframe-side non-njit
self-time per function across the diverse branches, and reporting any combo
that throws or hangs (a real bug / pathological-cost signal with all axes on).

Robustness: each combo runs in its OWN subprocess with a wall-clock timeout, so
a hanging branch (e.g. O(n^2) outlier detection, or a torch path that slips the
filter) is killed and the sweep continues instead of stalling the whole run.

Usage (from repo root):
    python src/mlframe/_benchmarks/profiling/fuzz_aggprofile.py [N] [--n-rows R] [--timeout T]
    python src/mlframe/_benchmarks/profiling/fuzz_aggprofile.py --one <idx> [--n-rows R]   # internal
"""
from __future__ import annotations
import argparse, io, os, random, subprocess, sys, time, traceback, dataclasses, collections, pstats, cProfile

# Make the package importable whether invoked as a path script or via -m.
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO, os.path.join(_REPO, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Force CPU by default (reproducible orchestration profiling). Opt into the
# GPU -- and thus the neural/torch combos -- with MLFRAME_FUZZ_GPU=1 in the
# environment; it propagates to per-combo worker subprocesses automatically.
if os.environ.get("MLFRAME_FUZZ_GPU", "") != "1":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_TORCH = {"mlp", "lstm", "gru", "transformer", "tabnet", "ft_transformer", "node", "saint"}


def _is_torch(combo) -> bool:
    if any(m in _TORCH for m in combo.models):
        return True
    rec = getattr(combo, "recurrent_model", None) or getattr(combo, "recurrent_model_cfg", None)
    return rec not in (None, "none", "None")


def _build_pool(include_torch: bool = False, master_seed: int = 20260601, target: int = 150):
    """Deterministic shuffled combo pool (identical in runner + worker).

    ``include_torch`` keeps neural combos (need a GPU; run with
    MLFRAME_FUZZ_GPU=1). ``master_seed`` / ``target`` widen exploration into
    fresh or larger samples of the pairwise-covered axis space. Defaults
    reproduce the historical non-torch pool exactly (shuffle seed = seed+1).
    """
    from tests.training._fuzz_combo import enumerate_combos
    combos = enumerate_combos(target=target, master_seed=master_seed)
    pool = list(combos) if include_torch else [c for c in combos if not _is_torch(c)]
    random.Random(master_seed + 1).shuffle(pool)
    return pool


def _run_one(idx: int, n_rows: int, include_torch: bool = False,
             master_seed: int = 20260601, target: int = 150) -> None:
    """Profile a single combo by pool index; emit PROF:/ELAPSED:/ERR: lines."""
    from tests.training._fuzz_combo import build_frame_for_combo
    from tests.training.shared import SimpleFeaturesAndTargetsExtractor
    from tests.training.fuzz.test_fuzz_suite import (
        _preprocessing_for_combo, _config_for_models, _configs_for_combo,
        _custom_pre_pipelines_for_combo, _outlier_detector_for_combo,
    )
    from mlframe.training import FeatureSelectionConfig, OutlierDetectionConfig, OutputConfig
    from mlframe.training.core import train_mlframe_models_suite
    from mlframe.training.configs import TargetTypes as _TT

    pool = _build_pool(include_torch=include_torch, master_seed=master_seed, target=target)
    if idx >= len(pool):
        print("ERR:index out of range", flush=True)
        return
    combo = dataclasses.replace(pool[idx], n_rows=n_rows)
    print(f"COMBO:{combo.short_id()}:{combo.models}:{combo.target_type}:fe={combo.use_mrmr_fs}:ens={combo.use_ensembles}", flush=True)
    t0 = time.time()
    pr = cProfile.Profile()
    try:
        df, tcol, _ = build_frame_for_combo(combo)
        # Faithful FTE construction mirroring tests/training/test_fuzz_suite.py:
        # the extractor MUST be told the target_type (+ ts/group/carrier/weight/
        # extra-target axes), else regression=False collapses multi_target /
        # multilabel / LTR targets to BINARY_CLASSIFICATION and a continuous
        # multi-output target is fed to a classifier (false "Unknown label type"
        # / MultiLogloss failures). multi_target_regression downgrades to
        # REGRESSION when build_frame_for_combo emitted a 1-D target column.
        _eff_tt = combo.target_type
        if combo.target_type == "multi_target_regression" and tcol != "target":
            _eff_tt = "regression"
        _combo_tt = {
            "regression": _TT.REGRESSION, "binary_classification": _TT.BINARY_CLASSIFICATION,
            "multiclass_classification": _TT.MULTICLASS_CLASSIFICATION,
            "multilabel_classification": _TT.MULTILABEL_CLASSIFICATION,
            "learning_to_rank": _TT.LEARNING_TO_RANK, "multi_target_regression": _TT.MULTI_TARGET_REGRESSION,
        }[_eff_tt]
        fte = SimpleFeaturesAndTargetsExtractor(
            target_column=tcol, regression=(combo.target_type == "regression"), target_type=_combo_tt,
            ts_field=("ts" if getattr(combo, "with_datetime_col", False) else None),
            group_field=("qid" if combo.target_type == "learning_to_rank" else None),
            target_carrier=getattr(combo, "target_carrier", "column"),
            weight_schemas=getattr(combo, "weight_schemas", None),
            extra_targets=getattr(combo, "extra_targets", None),
        )
        pr.enable()
        train_mlframe_models_suite(
            df=df, target_name=combo.short_id(), model_name=combo.short_id(),
            features_and_targets_extractor=fte, mlframe_models=list(combo.models),
            hyperparams_config=_config_for_models(combo.models, combo.n_rows, iterations=3,
                                                  early_stopping_rounds=getattr(combo, "early_stopping_rounds_cfg", 0)),
            preprocessing_config=_preprocessing_for_combo(combo),
            outlier_detection_config=OutlierDetectionConfig(detector=_outlier_detector_for_combo(combo)),
            feature_selection_config=FeatureSelectionConfig(
                use_mrmr_fs=combo.use_mrmr_fs,
                custom_pre_pipelines=_custom_pre_pipelines_for_combo(combo) or {},
                mrmr_kwargs=({"verbose": 0, "max_runtime_mins": 5, "n_workers": 1, "quantization_nbins": 5,
                              "use_simple_mode": True, "min_nonzero_confidence": 0.9, "max_consec_unconfirmed": 3,
                              "full_npermutations": 3} if combo.use_mrmr_fs else None),
            ),
            output_config=OutputConfig(data_dir=os.path.join(_REPO, "profiling", "_results", "aggprof"), models_dir="models"),
            use_ordinary_models=True, use_mlframe_ensembles=combo.use_ensembles, verbose=0,
            **_configs_for_combo(combo),
        )
        pr.disable()
        s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats("mlframe", 50)
        for l in s.getvalue().splitlines():
            if ".py:" in l and "mlframe" in l:
                p = l.split(None, 5)
                try:
                    tt = float(p[1])
                    if tt > 0.02 and not any(x in l for x in ("njit", "warmup", "prewarm", "_kernel")):
                        print(f"PROF:{tt:.4f}:{p[5].split(os.sep)[-1].strip()}", flush=True)
                except (ValueError, IndexError):
                    pass
        print(f"ELAPSED:{time.time()-t0:.1f}", flush=True)
    except Exception as e:
        try: pr.disable()
        except Exception: pass
        print(f"ERR:{type(e).__name__}: {e}", flush=True)
        traceback.print_exc()


def _run_sweep(n: int, n_rows: int, timeout: float, include_torch: bool = False,
               master_seed: int = 20260601, target: int = 150) -> None:
    pool = _build_pool(include_torch=include_torch, master_seed=master_seed, target=target)
    n = min(n, len(pool))
    kind = "ALL (incl torch/GPU)" if include_torch else "NON-torch"
    print(f"aggregating profile over {n} {kind} combos @ n={n_rows}, seed={master_seed}, target={target}, per-combo timeout={timeout:.0f}s (pool={len(pool)})", flush=True)
    agg = collections.defaultdict(lambda: [0.0, 0])
    fails = []
    for idx in range(n):
        cmd = [sys.executable, "-u", os.path.abspath(__file__), "--one", str(idx),
               "--n-rows", str(n_rows), "--master-seed", str(master_seed), "--target", str(target)]
        if include_torch:
            cmd.append("--include-torch")
        combo_id = "?"
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=_REPO)
            out = res.stdout
        except subprocess.TimeoutExpired as te:
            out = (te.stdout or b"").decode("utf-8", "replace") if isinstance(te.stdout, bytes) else (te.stdout or "")
            for l in out.splitlines():
                if l.startswith("COMBO:"):
                    combo_id = l.split(":", 2)[1]
            fails.append((combo_id, f"TIMEOUT>{timeout:.0f}s"))
            print(f"  [{idx:2}] TIMEOUT {combo_id} (>{timeout:.0f}s)", flush=True)
            continue
        seen_funcs = []
        elapsed = "?"; err = None
        for l in out.splitlines():
            if l.startswith("COMBO:"): combo_id = l.split(":", 2)[1]
            elif l.startswith("PROF:"):
                _, tt, fn = l.split(":", 2); agg[fn][0] += float(tt); agg[fn][1] += 1
            elif l.startswith("ELAPSED:"): elapsed = l.split(":", 1)[1]
            elif l.startswith("ERR:"): err = l.split(":", 1)[1]
        if err is not None:
            fails.append((combo_id, err))
            print(f"  [{idx:2}] FAIL {combo_id}: {err}", flush=True)
        else:
            print(f"  [{idx:2}] OK   {combo_id} ({elapsed}s)", flush=True)
    print(f"\n=== AGG DONE: {len(fails)} failures / {n} combos ===", flush=True)
    print("=== top mlframe non-njit hotspots (aggregate self-time across combos) ===", flush=True)
    for fn, (tot, nc) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:25]:
        print(f"  {tot:7.3f}s  seen_in={nc:2}  {fn[:62]}", flush=True)
    print("=== FAILURES / TIMEOUTS ===", flush=True)
    for cid, msg in fails:
        print(f"  {cid}: {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n", nargs="?", type=int, default=25)
    ap.add_argument("--one", type=int, default=None)
    # Small n keeps every branch exercised while letting MRMR finish well under
    # its 1-min runtime cap; combos are orchestration-bound (MRMR + ensembles +
    # multi-model), not data-bound, so a generous per-combo timeout matters more
    # than n for letting the heavy combos complete and surface their hotspots.
    ap.add_argument("--n-rows", type=int, default=2000)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--include-torch", action="store_true",
                    help="keep neural combos in the pool (run on GPU; set MLFRAME_FUZZ_GPU=1)")
    ap.add_argument("--master-seed", type=int, default=20260601,
                    help="combo-generation seed; change it to sample fresh axis combinations")
    ap.add_argument("--target", type=int, default=150,
                    help="enumerate_combos target size; larger = more of the axis space")
    a = ap.parse_args()
    if a.one is not None:
        _run_one(a.one, a.n_rows, include_torch=a.include_torch,
                 master_seed=a.master_seed, target=a.target)
    else:
        _run_sweep(a.n, a.n_rows, a.timeout, include_torch=a.include_torch,
                   master_seed=a.master_seed, target=a.target)


if __name__ == "__main__":
    main()
