# Known gaps that tests measure (2026-12-27)

Each item is a gap that a test measures with `known_gap(...)`: the test xfails while the gap is open and fails when it closes. The reason in the test names the ID here.

Status values follow the other trackers: RESOLVED, PARTIAL, TODO, REJECTED, FUTURE.

| Status | ID | Area | Finding | Test | Disposition |
|---|---|---|---|---|---|
| **TODO** | GAP27-01 | feature engineering | Row attention does not beat LightGBM on raw features on its own synthetic at n=2000 (needed: AUC +0.03 over raw, +0.01 over the kNN target encoding) | tests/feature_engineering/transformer/test_biz_val_row_attention.py | Fix the estimator or remove the block; the n=6000 test beside it measures whether the sample size is the cause |
| **TODO** | GAP27-02 | suite, learning to rank | The suite does not run MRMR feature selection on the ranker path, and MRMR's MI does not know query groups | tests/feature_selection/biz_val/test_biz_val_e2e_suite_fs_breadth.py | Route use_mrmr_fs through the ranker branch and make the MI group-aware |
| **TODO** | GAP27-03 | MRMR | With n=40 to 80 and p much larger than n, the confirmation gate at 3 permutations misses the informative columns in many seeds | tests/feature_selection/biz_val/test_biz_val_high_dimensional_p_gt_n.py | Measure an n-aware permutation count against false positives |
