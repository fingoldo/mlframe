# Host-route thresholds are constants, not measured per machine

Status: proposal, revised after review by two read-only agents (2026-12-04). Not implemented.

## Problem

Five host functions choose between two host implementations (a parallel njit pass and a BLAS/numpy form) with a module constant measured on one development PC:

| Constant | Value | Module | Chooses between |
|---|---|---|---|
| `_NJIT_MAX_COLUMNS` | 64 | `filters/_fe_credit_parsimony.py:49` | njit ridge pass vs BLAS form |
| `NJIT_MAX_COLUMNS` | 24 | `filters/_fe_probe_ridge.py:18` | njit normal equations vs BLAS |
| `_NJIT_GRAM_MAX_P` / `_NJIT_GRAM_MAX_ROWS` | 16 / 20000 | `filters/_residual_rescue_fe.py:150-151` | njit Gram vs BLAS |
| `_NJIT_MAX_COLUMNS` | 32 | `filters/_sliced_inverse_regression_fe.py:53` | njit moments vs BLAS |
| `_BLAS_MIN_WORK` | 1e8 (`n * p**2`) | `filters/_fe_accuracy_gate_newton.py:144` | scalar njit Hessian vs BLAS Hessian |

The device-vs-host KTC (`column_entry`, `host_device_sweep`) cannot see the njit-vs-BLAS choice: `column_entry` hardcodes `gpu_capable=True`, one `n_samples` axis, and `auto` accepts only the `"device"` answer. The njit-vs-BLAS branch is a plain `if` inside the host function, so the cache never measures it.

## Why it matters

The crossover depends on the hardware: core count (`prange` scales with numba threads, BLAS with its own pool), BLAS build (MKL, OpenBLAS, numpy wheel), cache size, and threading layer. A constant tuned on one machine can pick the slower path on another. The output is identical either way, so nothing signals the loss.

Measurement note: the development PC has 4 physical cores and 8 logical CPUs (`os.cpu_count() == 8`, hyper-threading). numba's default thread count is the logical count, so `prange` runs 8 threads on 4 cores, while BLAS libraries often start one thread per physical core. The crossover therefore depends on the SMT layout as well as the core count: the sweep must record the logical count, the physical count, the numba thread count and the BLAS thread count it ran with.

## Proposed solution

0. **Location: pyutilz, next to the KTC (agreed in review).** The mechanism is not mlframe-specific, and pyutilz's `kernel_tuner` already supports it: `TunerSpec.choose` returns any `backend_choice` string, `fallback` may be a callable of the dims, `gpu_capable=False` entries are swept once, and `pyutilz.dev.benchmarking.sweep_backend_grid(variants, axes, make_inputs, reference=..., residencies=("host",), equiv_rtol=...)` accepts any named host variants with an explicit reference (verified in `registry.py` and `benchmarking.py:766`). What is missing is a thin helper, `pyutilz.performance.kernel_tuning.host_route(name, variants, axes, make_inputs, fallback, reference, salt)`, that bundles these calls and adds what the critics found missing: the physical/logical/BLAS thread counts in the key or salt, a synchronous one-time sweep, a logged (not silent) failure, and a debug log of the route. mlframe keeps only per-site wrappers: the variant callables, `make_inputs`, the fallback that reads the module constant, and the salt. pyutilz is a separate repository, so the change needs a pyutilz release and a version pin in mlframe; until it lands, the mlframe wrappers call `kernel_tuner` and `sweep_backend_grid` directly.
1. **A host-only route helper.** In pyutilz (see 0); the mlframe wrapper shape is `filters/_host_route_ktc.py`:
   `host_route(name, *, njit_fn, blas_fn, axes, make_inputs, fallback, salt, equiv_rtol)` returns `choose(**size) -> "njit" | "blas"`.
   It calls `kernel_tuner(kernel_name=f"host_route_{name}", gpu_capable=False, tuner=<zero-arg sweep over the two host callables>, axes=..., fallback=..., salt=...)`. It does not use `column_entry` or `host_device_sweep`; the sweep is a small function that times both routes on `make_inputs(**axes)` and checks their agreement at `equiv_rtol` before recording a winner. Model it on `hermite_fe/_minmax_replay.py:117-152` and `shap_proxied_fs/_shap_proxy_score_margin_ktc.py`. `sweep_backend_grid` takes any named host variants and a `reference` name (verified).
2. **Fallback = today's constant.** `fallback` reads the module constant at call time, so an empty cache gives bit-for-bit current behaviour and tests can monkeypatch the constant.
3. **Per-site sweep sizes.** Each site gets `_<site>_route_ktc.py`:
   - credit parsimony: axis `k` (columns).
   - probe ridge: axis `p`.
   - SIR: axis `p`.
   - Newton: 1-D axis `work = n*p**2` (must be tested; not assumed).
   - residual rescue: needs `p` and `n`. Either two entries or a fixed `n` sweep over `p`; decide after the test.
4. **Keying.** The fingerprint already ends in `_t<threads>` (`cache_base.py:416-420`), so a change of numba thread count already invalidates the record. The BLAS thread count is NOT in the key; add `threadpoolctl` info to the salt or the fingerprint. Record `NUMBA_NUM_THREADS`, `OMP_NUM_THREADS` and the BLAS library name in the sweep log.
5. **Staleness.** The code version covers `variant_fns` plus `salt`. With `variant_fns=()` a body edit does not invalidate the choice, so pass the two route functions as `variant_fns` (or bump `salt` in each change). This is the reason for the salt in the design.
6. **Sweep mode.** Run the sweep synchronously in a dedicated one-time command (the KTC CLI), not `async_sweep=True` during a fit. Background sweeps under the fit's own thread load bias the crossover, which is the quantity being measured. Not in the pre-push hook, or only when the entry is stale.
7. **Once per fit where the shape is fixed.** Credit parsimony resolves the route once at the top of the fit (`_fe_credit_parsimony.py:71-74`). The leaf functions (probe ridge, SIR, rescue, Newton) memoise on a size bucket, cleared when the registry resets. The untuned path (empty cache, pending sweep) runs `load_or_create()` and `code_version()` on every call; measure this before deciding whether memoisation is needed.
8. **Log the route** at debug level, so a slow route on another machine is visible in profiles.
9. **Re-derive the five constants on this PC** with the sweep, and compare. A difference already shows the constants were machine-specific.

## Other sites with the same pattern (scope)

- `filters/_linear_probes.py:112,130` `_LBFGS_MIN_WORK = 1e8` (solver route; a `_linear_probes_ktc.py` already exists, check it first).
- `filters/_elastic_net_cd.py:120,135` `_GRAM_MAX_COLUMNS = 4000` (Gram vs no-Gram coordinate descent).
- `filters/_conditional_gate_fe.py:128,706` `_GATE_BUILD_NJIT_MIN_N = 20000`, duplicated at `_conditional_gate_fe_helpers.py:32` and `_conditional_gate_hybrid.py:41`. Merge into one constant first.
- `filters/hermite_fe/_hermite_robust.py:133,282` `_DETECT_HEAVY_TAIL_NJIT_MAX_N = 3000`.
- `filters/_orthogonal_univariate_fe/_fourier_block_host.py:92,97` `_SINCOS_MIN_ROWS = 20000` (njit vs numpy SIMD, dtype-dependent).
- Reference implementation: `shap_proxied_fs/_shap_proxy_objective.py:188` already uses a KTC.
- Out of scope: device-gate constants (`_DCOR_DEVICE_MIN_WORK`, `_HSIC_DEVICE_MIN_WORK`), which belong to the existing device KTC.

## Failure modes to handle

- Sweep fails or is pending: the fallback decides, and the failure must be logged, not swallowed. `choose` currently catches `OSError` silently (`registry.py:219`).
- Read-only cache directory: same as above.
- Fresh process or module reload: the sweep reads `_SWEEP_ROWS` and `_sweep_inputs` from `sys.modules[owner]`, which a reload loses.
- Throttling laptops and containers: the fingerprint uses rated attributes only (`cache_base.py:423`), so the choice can be tuned at one clock and run at another. Note as a known limit.
- Two sweeps at once contend for cores. Serialise the sweep command.
- Route equivalence near ties: rescue and SIR may select differently at round-off. Set `equiv_rtol` and check selection-level equality, not just values.

## Tests (no GPU needed)

- Empty cache: `choose` returns the fallback, equal to the old constant rule on a grid on both sides of each cutoff.
- Monkeypatched constant moves the fallback.
- Fake `choose` returning `"blas"` or `"njit"` forces each branch; the site's result matches across routes (`assert_allclose`), and a spy shows which function ran.
- Raising `choose` falls back and logs once (`caplog`).
- Sweep smoke test on a 2-point axis with tiny shapes: winner is one of the two names; equivalence check passes.
- Once-per-fit: count `choose` calls during a credit-parsimony fit; at most one per distinct `k`.
- Salt/thread-count change invalidates the stored choice.
- Seed any selection-level test explicitly (MRMR rule).

## Open questions

- Resolved: `sweep_backend_grid` accepts host-only variants with an explicit reference.
- Should the BLAS thread count go into pyutilz's fingerprint for every KTC entry, or only into host-route entries? (the first changes all caches)
- Is the memoisation of the untuned path worth it? (measure first)
- Should the route choice be in the pre-push sweep, or only in the one-time CLI?
