# Audit 50: training-11 (read-only)

Partial read of the 67-file slice at master c7cba51dc. Fully read: neural/_mixup.py, neural/_finite_input.py, neural/_ranker_sampler.py. The other files in the manifest were not read in full; grep-level inspection only. This report is not exhaustive.

| ID | Severity | file:line | Class | Finding | Failure scenario | Suggested fix |
|---|---|---|---|---|---|---|
| 50-F1 | P3 | src/mlframe/training/neural/_mixup.py:81 | doc drift / perf | Comment says lam is sampled "on the same device for zero CPU sync", but the next lines call `.item()`, which forces a device sync every mixup step. The Beta sample is also drawn on CPU and then moved. | On a CUDA training loop, each mixup_batch call blocks on a host sync. | Sample lam with numpy or `torch.distributions` on CPU, since lam is used as a Python float anyway, and fix the comment. |
| 50-F2 | P3 | src/mlframe/training/neural/_ranker_sampler.py:70 | doc drift | Comment says "any non-zero = relevant" but the code sums the labels. Mixed-sign labels can cancel to a constant sum, so a query with informative multilabel relevance is dropped from training. | Relevance rows [1,-1] and [0,0] sum to 0 for both, so the query is skipped as having a single distinct value. | Collapse with `(rel_slice != 0).any(axis=1)`, or fix the comment. |

## Checked, no finding
- _mixup.py: shape checks, alpha validation, clamp of lam, categorical-prefix handling (taken whole from the dominant row) and the sequence variant are consistent.
- _finite_input.py: NaN/inf refusal is correct.
- _ranker_sampler.py: group slicing via stable argsort, per-epoch seeding via seed+epoch, and the partition cache are consistent.

- 50-F1: FIXED. _mixup.py now draws lam on the CPU without the .to(device), so there is no host sync, and the comment is corrected. Tests: existing tests/training/neural/test_mixup.py

- 50-F2: FIXED. _ranker_sampler.py now skips a query only when no relevance label differs between its rows, so mixed-sign labels no longer cancel. Behaviour for 1-D relevance is unchanged. Tests: tests/training/neural/test_ranker_sampler_multilabel_relevance.py
