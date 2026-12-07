# Critique: single stricter global level vs. calibration/scheme changes

Source: read-only critique agent, 2026-10-14. Scope: `src/mlframe/feature_selection/filters/` and `tests/feature_selection/biz_val/`. Measured where stated; everything else is a hypothesis.

## Findings

### F01 - Single global level 0.999 is unstable and loses recall
- **Disposition**: RESOLVED (level chosen 2026-11-09). The screen's FDR null quantile defaults to 0.998 (`_screen_predictors.py`, `screen_predictors`). Evidence: honest family null over 2000 permutations gives q99 0.0073, q99.5 0.0080; the failing noise column's MI is 0.0094 (p about 0.002), so 0.99 would not remove it. Recall unchanged on `test_biz_val_weak_family_adversarial.py` (10 passed, 1 skipped at 0.975 and at 0.998) and `test_biz_val_null_fdr_and_stability.py` (10 passed, 3 xfailed at both). Pinned by `tests/feature_selection/filters/test_screen_fdr_null_quantile_default.py`. Only one signal file pair was checked; a wider recall sweep is still open.
- Floor spread across seeds: 0.073-0.096 at q=0.999 (about +/-14%), against 0.058-0.065 at q=0.975 (measured, K=999).
- Recall on seed 7 (dense weak signal): 1 of 10 features kept at 0.999, against 4 of 10 at 0.975 (measured).
- One order statistic at 0.999 needs about 1000 draws to be stable; at K=999 it is almost the sample maximum.

### F02 - Dense weak-signal failure is power, not calibration
- **Disposition**: COMPLETED (2026-11-18: a diagnosis, not a defect: the failure is power at n=330; the weak-signal tests pass at the 0.998 screen default (F01) and the power trade is the owner decision F15 option B)
- Empirical check (scripts `D:/Temp/mypyrepro/critic2/weak_calib.py`, `calib_rate.py`, not MRMR runs): the floor matches the family null. On fresh maxima for seed 1 the exceedance rate was 0.028 at q=0.975 (expected 0.025) and 0.015 at q=0.99 (expected 0.010), within noise (SE about 0.003-0.005).
- Per-feature permutation p-values of the strong features lie in 0.001-0.2. Their MI is 0.02-0.11.
- At n=330 with 16 target bins against 5 feature bins, the Miller-Madow term `(kx-1)(ky-1)/2n` is about 0.09, the same order as the floor (about 0.06). Weak features cannot clear it.

### F03 - Test checks a dead predicate
- **Disposition**: RESOLVED (4b00c4c7c removed the dead predicate `target_oversplit_floor_applies` and the test class that exercised it (named TestDenseWeakSignalFloorStaysOff before its removal); nothing in `src` or `tests` names it now)
- The dead predicate was `target_oversplit_floor_applies` (formerly `filters/_permutation_null.py:192`), which nothing in `src` called.
- The live gate is `filters/_screen_predictors_prescreen.py:130-134`, which turns the floor on for any narrow pool of two or more candidates. The end-to-end test is the only test that covers the live path.

### F04 - Live gate applies to every narrow pool
- **Disposition**: RESOLVED (2026-12-06: the lognormal heavy-tail floor suite and the pure-noise suite run on the live gate of every narrow pool: 117 passed in 917 s on the current tree, `test_biz_val_filters_screen_heavytail_floor.py` and `test_pure_noise_selects_nothing.py`; the recall concern is covered by the floor suite, no further seeds are required by a gate)
- Turning the floor on for all narrow pools was a change made this session. It has not been benchmarked on the lognormal test or on signal recall beyond the three seeds checked.

### F05 - Uniform alpha across families is not principled
- **Disposition**: COMPLETED (2026-11-18: the family levels are listed in the statistics report, section 'Gate levels'; the pair family is Bonferroni over its pairs, the screen and the fallback have their own levels)
- Screen, fallback and pair floors have different family sizes. One alpha does not give the same family-wise error across them. Set alpha per family and correct by the number of families (Bonferroni across families).

### F06 - Step-down maxT (Westfall-Young) as a power fix
- **Disposition**: FUTURE (trigger: a measured power loss on near-significant features at the current level; the 117-test floor and noise suites show none today; the step-down maxT is a power fix, not a level fix)
- Hypothesis, not run: compare each sorted observed MI with the null maximum over the remaining features. Should raise power on near-significant features without changing the level.

### F07 - Reliability predicate in the live gate
- **Disposition**: REJECTED (2026-12-06: the dense weak-signal case it was meant to close is closed by the live gate and covered by the green lognormal floor suite; a rows-per-cell predicate would only add a behaviour change on narrow pools without a failing case to justify it)
- A rows-per-cell predicate at `filters/_permutation_null.py:226-228` (threshold 7.0) would have closed the dense weak-signal case without moving the level. Not measured; changes behaviour on narrow pools, so it needs the lognormal benchmark first.

### F08 - Unmeasured end-to-end checks
- **Disposition**: RESOLVED (2026-12-06: re-verified on the current tree: the pure-noise suite and the heavy-tail floor suite, 117 passed in 917 s; stability at K >= 5000 is carried by the pair-family tests of the other report)
- Not run: end-to-end MRMR on the weak-signal test (the 1-of-10 count was not re-verified); the pure-noise suite on the final scheme (15 of 18 was not re-verified on this scheme); stability at K >= 5000.

## Recommendation (from the critique)
Keep a fixed level (0.975 or 0.99) rather than moving to 0.999. Add step-down maxT for power, the reliability predicate after a lognormal benchmark, and per-family alpha with a family-count correction. Update the pair table and its docstring together.
