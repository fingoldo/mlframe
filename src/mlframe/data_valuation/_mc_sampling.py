"""Monte-Carlo row-valuation engines: TMC-Shapley and MSR-Banzhaf over a caller-supplied utility.

Both engines are model-agnostic (unlike :mod:`_knn_shapley`'s closed form) at the cost of one
``utility_fn`` evaluation (typically "fit a model on these rows, return a validation metric") per
sampled coalition/permutation prefix -- expensive for large ``n_rows``, since each evaluation is a
retrain. Intended for small/medium ``n_rows`` or a stratified subsample (propagate values to the rest
by nearest-neighbor imputation -- a caller-side concern, not implemented here). :func:`tmc_shapley`
follows Ghorbani & Zou (ICML 2019); :func:`data_banzhaf` follows Wang & Jia (AISTATS 2023, see also
``feature_selection/shap_proxied_fs/_shap_proxy_banzhaf.py`` for the same MSR estimator over a
different -- feature-column, not row -- game).
"""

from __future__ import annotations

import logging
from typing import Callable

import numpy as np

from mlframe.utils.log_throttle import log_throttle

logger = logging.getLogger(__name__)


def tmc_shapley(
    utility_fn: Callable[[np.ndarray], float],
    n_rows: int,
    *,
    n_permutations: int = 200,
    truncation_tol: float = 1e-3,
    rng: np.random.Generator,
    n_jobs: int = 1,
) -> tuple[np.ndarray, dict]:  # unused-ok: n_jobs: documented no-op, utility calls are serial; uniform estimator signature
    """Truncated Monte Carlo Shapley: average marginal contribution over ``n_permutations`` random orderings.

    For each permutation, walks prefixes and accumulates ``utility_fn(prefix + [next]) -
    utility_fn(prefix)`` as ``next``'s marginal contribution for that round; stops extending a
    permutation once ``|utility_fn(prefix) - v_full| < truncation_tol`` (the players not yet reached
    contribute an implicit 0 marginal for that round -- the standard TMC bias/cost tradeoff, not a bug).
    Cost: up to ``n_permutations * n_rows`` calls to ``utility_fn`` (fewer once truncation fires
    consistently) -- each one is normally a full retrain, so this is expensive; document honestly to
    callers rather than hide the cost. ``n_jobs`` is accepted for API symmetry with
    :func:`data_banzhaf` but permutations run serially in v1 (each permutation's truncation point is
    data-dependent, so batching would not bound peak retrain count predictably); kept as a documented
    no-op rather than a silently-ignored kwarg surprise.

    Returns ``(values, info)`` where ``info`` holds ``v_empty``, ``v_full``, ``n_permutations``,
    ``mean_truncation_position`` (diagnostic: how early truncation typically fires).
    """
    v_empty = float(utility_fn(np.array([], dtype=np.int64)))
    v_full = float(utility_fn(np.arange(n_rows, dtype=np.int64)))

    values_sum = np.zeros(n_rows, dtype=np.float64)
    truncation_positions = []

    for _ in range(n_permutations):
        order = rng.permutation(n_rows)
        prefix: list[int] = []
        u_prev = v_empty
        truncated_at = n_rows
        for pos, idx in enumerate(order):
            prefix.append(int(idx))
            u_curr = float(utility_fn(np.asarray(prefix, dtype=np.int64)))
            values_sum[idx] += u_curr - u_prev
            u_prev = u_curr
            if abs(u_curr - v_full) < truncation_tol:
                truncated_at = pos + 1
                break
        truncation_positions.append(truncated_at)

    values = values_sum / n_permutations
    info = dict(
        v_empty=v_empty,
        v_full=v_full,
        n_permutations=n_permutations,
        mean_truncation_position=float(np.mean(truncation_positions)),
    )
    return values, info


# Boolean coalition masks are held a block at a time; this many bytes per block (one byte per mask cell).
_MASK_BLOCK_BYTES = 256 * 1024 * 1024


def data_banzhaf(
    utility_fn: Callable[[np.ndarray], float],
    n_rows: int,
    *,
    n_coalitions: int = 2048,
    rng: np.random.Generator,
    n_jobs: int = 1,
) -> tuple[np.ndarray, dict]:  # unused-ok: n_jobs: documented no-op, utility calls are serial; uniform estimator signature
    """Maximum-Sample-Reuse Banzhaf estimate of every row's semivalue over a caller-supplied utility.

    Samples ``n_coalitions`` boolean masks over the ``n_rows`` players (each row included
    independently w.p. 0.5), evaluates ``utility_fn`` once per coalition, and estimates
    ``beta_j = mean(v | j in S) - mean(v | j not in S)`` -- every sampled coalition informs every
    row's estimate (Wang & Jia 2023's MSR trick), unlike a fresh-sample-per-row scheme. ``n_jobs`` is
    accepted for API symmetry but coalitions run serially in v1 (each is a full retrain; joblib
    parallelism across ``utility_fn`` calls is a caller-side concern since retrains may already use
    internal threading that would oversubscribe).

    Returns ``(beta, info)`` with ``info`` holding ``n_coalitions``, ``v_mean``, ``v_std``, and
    ``degenerate_rows`` (rows never/always sampled -- forced to ``beta=0``, guarded though unlikely at
    ``n_coalitions >= 64``).
    """
    v = np.empty(n_coalitions, dtype=np.float64)
    sum_in = np.zeros(n_rows, dtype=np.float64)
    n_in = np.zeros(n_rows, dtype=np.int64)
    # Masks are drawn in row blocks from the same generator stream, so they equal one (n_coalitions, n_rows) draw while only a block is alive.
    # A cell costs ~17 bytes at peak (float64 draw 8 + bool mask 1 + float64 cast in the matmul 8), not 1: size the block for that so the cap holds (audit 03-F12).
    block = max(1, min(n_coalitions, _MASK_BLOCK_BYTES // (17 * max(n_rows, 1))))
    for start in range(0, n_coalitions, block):
        stop = min(start + block, n_coalitions)
        masks = rng.random((stop - start, n_rows)) < 0.5
        for m in range(stop - start):
            idx = np.flatnonzero(masks[m])
            v[start + m] = float(utility_fn(idx.astype(np.int64)))
        sum_in += v[start:stop] @ masks
        n_in += masks.sum(axis=0)

    v_total = float(v.sum())
    n_out = n_coalitions - n_in
    degenerate_mask = (n_in == 0) | (n_out == 0)
    degenerate: list[int] = np.flatnonzero(degenerate_mask).tolist()
    beta = np.zeros(n_rows, dtype=np.float64)
    live = ~degenerate_mask
    beta[live] = sum_in[live] / n_in[live] - (v_total - sum_in[live]) / n_out[live]

    info = dict(
        n_coalitions=n_coalitions,
        v_mean=float(v.mean()),
        v_std=float(v.std(ddof=1)) if n_coalitions > 1 else 0.0,
        degenerate_rows=degenerate,
    )
    return beta, info


def propagate_subsample_values(X_full: np.ndarray, X_subsample: np.ndarray, subsample_values: np.ndarray, *, k: int = 1, batch_full: int = 20_000) -> np.ndarray:
    """Extend a valuation computed on a stratified subsample to the full row set by nearest-neighbor imputation.

    TMC/Banzhaf cost scales with ``n_rows`` (each coalition/permutation-step is a retrain), so applying
    them to the full dataset can be prohibitive; callers instead value a stratified subsample and use
    this helper to assign every OTHER row the mean value of its ``k`` nearest subsample neighbors
    (euclidean, unscaled -- callers should standardize ``X_full``/``X_subsample`` upstream if columns
    are on different scales, mirroring :func:`_knn_shapley.knn_shapley`'s own ``standardize`` contract).
    For ``k=1`` a row that IS in the subsample keeps its own value exactly (its 0-distance nearest neighbor). For ``k>1`` it is
    the mean over its ``k`` nearest subsample rows, itself included, so it is not returned unchanged (22-F35).

    ``X_full`` is processed in chunks of ``batch_full`` rows (mirrors :func:`_knn_shapley.knn_shapley`'s
    own ``batch_val`` chunking): a naive single ``cdist(X_full, X_subsample)`` materializes an
    ``(n_full, n_subsample)`` distance matrix, which is impossible at production scale (measured:
    500k full rows x 20k subsample rows needs 74.5 GiB, an outright crash) -- chunking bounds peak
    memory to ``(batch_full, n_subsample)`` regardless of ``n_full``. Top-``k`` selection uses
    ``np.argpartition`` (``O(n_subsample)``) instead of a full ``np.argsort`` (``O(n_subsample log
    n_subsample)``) since only the unordered k-nearest SET matters here (the return value is their mean,
    order-independent).
    """
    from scipy.spatial.distance import cdist

    X_full = np.ascontiguousarray(X_full, dtype=np.float64)
    X_subsample = np.ascontiguousarray(X_subsample, dtype=np.float64)
    subsample_values = np.asarray(subsample_values, dtype=np.float64)
    n_full = X_full.shape[0]
    n_sub = X_subsample.shape[0]
    k_eff = min(k, n_sub)

    if k_eff == 1 and 0 < k_eff < n_sub:
        try:
            from ._propagate_gpu_ktc import nearest_neighbor_value_resident, propagate_use_resident

            if propagate_use_resident(n_full, n_sub):
                return nearest_neighbor_value_resident(X_full, X_subsample, subsample_values)
        except Exception as e:  # GPU path is opportunistic; any failure falls through to the (much slower) host path below
            log_throttle(
                logger, "mc_sampling.nn_value_resident", logging.WARNING,
                "GPU-resident nearest-neighbor value propagation failed (%s: %s); falling back to the slow host path", type(e).__name__, e,
            )

    out = np.empty(n_full, dtype=np.float64)
    for start in range(0, n_full, batch_full):
        end = min(start + batch_full, n_full)
        D = cdist(X_full[start:end], X_subsample)  # (batch, n_subsample)
        if k_eff >= n_sub:
            nearest_k = np.arange(n_sub)[None, :].repeat(end - start, axis=0)
            out[start:end] = subsample_values[nearest_k].mean(axis=1)
        elif k_eff == 1:
            # ``np.argmin`` is a direct O(n_subsample) reduction; ``np.argpartition`` solves the more
            # general top-k selection problem and measured ~4x slower than cdist ITSELF at k=1 (the
            # dominant caller: :func:`training_sample_weight_from_valuation`'s default propagate_k=1)
            # -- profiled at n_full=2,000,000: 472s in argpartition vs 648s in cdist, roughly the same
            # order despite doing conceptually less work.
            out[start:end] = subsample_values[np.argmin(D, axis=1)]
        else:
            nearest_k = np.argpartition(D, k_eff - 1, axis=1)[:, :k_eff]
            out[start:end] = subsample_values[nearest_k].mean(axis=1)
    return out


__all__ = ["tmc_shapley", "data_banzhaf", "propagate_subsample_values"]
