Written for: the maintainers reviewing the 24-hour CUDA kernel profiling task.

# Device cut search on the production holdout (oos_mdlp_cuts_dev_hold), equivalence 2026-12-04

Setup: holdout drawn by holdout_perm_njit (the production Fisher-Yates on numba's generator), same seed on both sides;
device = oos_mdlp_cuts_dev_hold; reference = oos_mdlp_cuts_njit (production CPU path). Binary target, n=1500, holdout 0.3.

- Tie-free data (x with 9 decimals): 10 of 10 seeds give exactly equal cuts.
- Data with ties (x rounded to 2 decimals): 1 of 10 seeds equal.

Root cause of the ties divergence (measured): the production CPU output itself depends on the row order of the input
when x has ties: shuffling rows changes oos_mdlp_cuts_njit's output in 10 of 10 seeds. The CPU path sorts the train rows
with np.argsort (not stable), so the order inside each tie group is arbitrary. The device sorts rows by (x, y), a
deterministic order, so it cannot reproduce the CPU result on tied data.

Consequence: no device path can match production on tied data unless the CPU order is made deterministic (a selection change)
or the device replicates numpy's unstable argsort order (not practical).

Options for the user:
(a) make the CPU sort deterministic (stable, sorted by (x, y)); changes selection on tied data; needs approval.
(b) route only tie-free columns to the device (equivalent to production there, verified 10 of 10); no selection change.

## Production-size timing (tie-free columns, holdout 0.3, binary target)
- n=5000: CPU oos_mdlp_cuts_njit 0.73 ms, device oos_cuts_dev_if_tie_free 5.81 ms
- n=50000: CPU 6.79 ms, device 21.34 ms

Cause: oos_cuts_split_par runs as one block (grid (1,)); the recursion over nodes is serial on the device, while the
numba path is already fast. The device loses at every tested size, so no KTC spec is registered and the production path is not changed.
Next step only if the device cut search is redesigned (per-node parallelism); not planned now.

## Correction: the production reference is the presorted path
The production null path calls oos_mdlp_cuts_presorted_njit (not oos_mdlp_cuts_njit). It dedupes the (x, y) pairs with
oos_dedupe_presorted_njit using a precomputed deterministic order (_presort_columns), and draws the holdout over the distinct pairs.
The earlier 1-of-10 result on tied data compared against oos_mdlp_cuts_njit (unstable argsort), so it was the wrong reference.

Against the presorted production path, the device on the deduplicated sorted pairs with holdout_perm_njit(distinct) equals it
in 10 of 10 cases, with ties (2 decimals, 198-199 distinct pairs) and without (9 decimals, 1500 distinct pairs).
So the tie-free gate is not needed and option (a) (changing the CPU sort) is not needed.

## Correction 2: the presort slice was wrong in the checks above
_presort_columns returns (columns, n). The earlier checks took order = _presort_columns(x.reshape(-1, 1))[:, 0], a length-1
view, so the njit search read order_row out of bounds (undefined behaviour; it also caused the access violation in the sweep).
Both the "10 of 10" and the "12 of 12" results before this correction are invalid.

With order = _presort_columns(x.reshape(-1, 1))[0] (length n): device equals the presorted production path in 12 of 12
cases (n=5000 and 20000 sweep columns; seeds 1-5 at 2 and 9 decimals). The KTC sweep runs in all four placements.

## Share of the cut search in the production per-column step (n=20000, binary target)
- full per-column step (_oos_column_codes: cut search, supervised edges, codes): 1.51 ms median
- cut search alone (oos_mdlp_cuts_presorted_njit): 1.27 ms, about 84% of the step
- dedupe alone: 1.66 ms (it runs inside the cut search; the two timings above are not additive)

Consequence: the cut search is the dominant cost of the production null path, so moving it to a device is worth it only if the
device cut search beats 1.27 ms at this size. Today it does not (device 6-20 ms), so KTC keeps the CPU on this machine; a stronger
GPU can win, and the KTC entry measures that per host.

## Null path: njit versus Python loop (n=20000, 3 continuous columns, 4 permutations, median of 3)
- njit honest_validated_null_columns: 11 ms
- Python loop, CPU cut provider (cpu_cuts): 20 ms (Python overhead per call, about 1.8x)
- Python loop, device cut provider (device_cuts): 109 ms

The Python loop is only worth it when the device provider beats the njit path, which it does not on this GPU. The provider per
column is chosen by the mdlp_oos_cuts_backend KTC entry (cuts_provider_for); on this host it returns cpu_cuts at 5000, 20000 and 100000 rows.
