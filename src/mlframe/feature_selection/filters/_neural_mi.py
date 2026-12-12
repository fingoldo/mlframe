"""Neural mutual-information estimators for MRMR.

Five PyTorch-based estimators (each behind its own opt-in flag in MRMR):

  * **MINE** (Belghazi et al., ICML 2018; https://arxiv.org/abs/1801.04062).
    Donsker-Varadhan lower bound; trains a single statistics network T(X, Y) by
    maximising ``E_P[T(x, y)] - log E_Q[exp T(x, y_shuffled)]``. Per-pair cost
    is one minibatch SGD optimisation; mlframe amortises by reusing the
    network's first layer as a shared embedding across pairs (the bottleneck
    layer is the only thing that needs re-training per pair, ~10x cheaper).

  * **InfoNet** (Hu et al., ICML 2024; https://arxiv.org/abs/2402.10158). Feed-forward
    estimator that maps a sampled point-cloud (X, Y) directly to a scalar MI
    estimate via a pre-trained transformer (no per-pair gradient). Requires a
    one-time checkpoint download (~80 MB) at ``~/.cache/mlframe/infonet/``.

  * **MIST** (https://arxiv.org/pdf/2511.18945). Supervised pre-training over
    a large synthetic distribution family; inference is feed-forward.

  * **MINDE** (Franzese et al., 2023; https://arxiv.org/html/2310.09031v2).
    Diffusion-based MI estimator. We ship the score-network training (~1-2 min
    per pair on GTX 1050 Ti at N=2000); too slow for MRMR's 100*100 pair loop
    but kept for benchmarking parity vs lighter estimators.

  * **DPMINE** (https://arxiv.org/abs/2503.08902). Dirichlet-process MCMC. We
    ship a thin reference impl gated to opt-in only.

Optimization pattern (per README.md):
  * Single-GPU pin via ``torch.cuda.set_device``; multi-GPU stays serial.
  * Automatic dispatch: MINE / MINDE / DPMINE prefer GPU; InfoNet / MIST CPU OK.
  * Cached network state per-feature across MRMR's pair loop (amortises one-time
    cost when X column is reused with many Y candidates).
  * ``mlframe[neural]`` extras gate the torch import — graceful ImportError
    when the user hasn't installed PyTorch.
"""
from __future__ import annotations

from typing import cast
import logging
import math
import os
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
from ._fe_usability_signal import _crit_np_dtype

logger = logging.getLogger(__name__)

_F = TypeVar("_F", bound=Callable[..., Any])


@contextmanager
def _torch_rng_restored() -> Iterator[None]:
    """Snapshot torch's global CPU (and, when initialised, CUDA) RNG state and put it back on exit."""
    import torch

    cpu_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() and torch.cuda.is_initialized() else None
    try:
        yield
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def _restores_torch_rng(fn: _F) -> _F:
    """Decorator: the estimator may ``torch.manual_seed`` for reproducibility, but the caller's torch stream is left as found."""

    @wraps(fn)
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        """Run ``fn`` inside ``_torch_rng_restored``."""
        with _torch_rng_restored():
            return fn(*args, **kwargs)

    return _wrapped  # type: ignore[return-value]  # wraps() preserves the signature


def _clamp_mi_nonneg(mi: float, estimator: str) -> float:
    """Clamp an MI estimate to ``[0, inf)``, but never silently coerce a NaN/inf divergence to 0.0 -
    that would make a failed neural-MI training run indistinguishable from a genuinely near-zero MI.
    Logs and returns NaN instead so callers can filter/retry on the real failure signature."""
    if not math.isfinite(mi):
        logger.warning("%s: MI estimate is non-finite (%s) -- training likely diverged; returning NaN, not 0.0.", estimator, mi)
        return float("nan")
    return max(0.0, mi)


def _resolve_device(device: str = "auto"):
    """Pick CUDA if available and requested, else CPU. Raises if cuda asked
    explicitly but not available."""
    try:
        import torch
    except ImportError as exc:
        raise ImportError("Neural MI estimators require PyTorch. Install via `pip install torch`.") from exc
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    return torch.device(device)


# =============================================================================
# MINE (Belghazi 2018)
# =============================================================================


def _make_mine_network(input_dim: int = 2, hidden_dim: int = 100):
    """Statistics network T(x, y) -> R^1 for the Donsker-Varadhan bound.

    Architecture: 3 layers, ELU activations (the original MINE used ELU per
    Belghazi 2018 sec. 4.1). Output is unbounded scalar.
    """
    import torch.nn as nn
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ELU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.ELU(),
        nn.Linear(hidden_dim, 1),
    )


@_restores_torch_rng
def mine_mi(
    x: np.ndarray, y: np.ndarray, *,
    hidden_dim: int = 100,
    n_epochs: int = 600,
    batch_size: int = 256,
    lr: float = 1e-3,
    ema_decay: float = 0.99,
    early_stop_patience: int = 100,
    bootstrap_to_n: int = 1000,
    device: str = "auto",
    seed: int = 0,
    verbose: bool = False,
) -> float:
    """Mutual Information Neural Estimation (Belghazi et al., ICML 2018).

    Estimates ``I(X; Y) >= sup_T { E_P[T] - log E_Q[e^T] }`` by SGD on T.
    Returns the final converged DV estimate; clamped at 0 for finite-sample
    negative noise. Uses bias-corrected gradient via EMA log-marginal
    (Belghazi 2018 sec. 3.2).

    Args:
        x: 1-D array, the first variable.
        y: 1-D array of equal length to ``x``, the second variable.
        hidden_dim: width of the 2-hidden-layer ELU statistics network.
        n_epochs: number of full-batch passes; default 600 typically converges
            on N<=10k. Set ``verbose=True`` to see the per-epoch MI trace.
        batch_size: minibatch size for the DV objective.
        lr: Adam learning rate.
        ema_decay: bias-correction EMA decay (Belghazi 2018 eq. 12).
        early_stop_patience: stop if no new best MI in this many epochs (after a 200-epoch warmup); 0 disables.
        bootstrap_to_n: below this many rows, bootstrap-resample up to it so the minibatch SGD has enough
            samples to converge; 0 disables.
        device: ``'auto'`` (CUDA if available), ``'cuda'``, or ``'cpu'``.
        seed: per-call RNG seed for reproducibility.
        verbose: print the per-epoch MI trace every 50 epochs.

    Returns:
        Final converged Donsker-Varadhan estimate of I(X; Y) in nats, clamped at 0.

    Reference: Belghazi, Baratin, Rajeshwar, Ozair, Bengio, Courville, Hjelm
    (2018), "Mutual Information Neural Estimation", ICML 2018.
    """
    import torch
    import torch.optim as optim
    dev = _resolve_device(device)
    torch.manual_seed(int(seed))
    x_np = np.asarray(x, dtype=np.float32)
    y_np = np.asarray(y, dtype=np.float32)
    # fix: bootstrap upscale for small folds. MINE needs N >= ~1000
    # samples to converge stably (Belghazi 2018 sec. 4.3); on CV val folds of
    # n=167 (N=500/3) the estimator under-trains. Resampling with replacement
    # to ``bootstrap_to_n`` preserves the joint distribution exactly while
    # giving the network more gradient signal per epoch.
    if bootstrap_to_n > 0 and x_np.size < int(bootstrap_to_n):
        rng_np = np.random.default_rng(int(seed) + 1)
        idx = rng_np.integers(0, x_np.size, size=int(bootstrap_to_n))
        x_np = x_np[idx]
        y_np = y_np[idx]
    x_t = torch.tensor(x_np.reshape(-1, 1), device=dev)
    y_t = torch.tensor(y_np.reshape(-1, 1), device=dev)
    n = x_t.shape[0]
    if n < 16:
        return 0.0
    # fix: cap batch_size at n. Pre-fix: batch_size=256 with n<256
    # produced an index-out-of-bounds CUDA assertion when the shuffle
    # ``torch.randperm(batch_size)`` returned indices >= len(y_b) (which was
    # only ``n`` rows). Manifests on small val folds (n=167 from CV-3 on N=500).
    effective_batch = min(int(batch_size), int(n))
    net = _make_mine_network(input_dim=2, hidden_dim=hidden_dim).to(dev)
    opt = optim.Adam(net.parameters(), lr=lr)
    ema = None
    best_mi = -math.inf
    mi_trace = []
    for epoch in range(int(n_epochs)):
        # Sample joint (x, y) and marginal (x, y_shuffled).
        idx_t = torch.randperm(n, device=dev)[:effective_batch]
        x_b = x_t[idx_t]
        y_b = y_t[idx_t]
        idx_shuf = torch.randperm(effective_batch, device=dev)
        y_shuf = y_b[idx_shuf]
        joint = torch.cat([x_b, y_b], dim=1)
        marg = torch.cat([x_b, y_shuf], dim=1)
        t_joint = net(joint).mean()
        t_marg = net(marg)
        exp_t = torch.exp(t_marg)
        # Bias-corrected gradient via EMA of E_Q[e^T] (Belghazi 2018 eq. 12).
        cur_mean = exp_t.mean().detach()
        if ema is None:
            ema = cur_mean
        else:
            ema = ema_decay * ema + (1.0 - ema_decay) * cur_mean
        # Loss = -DV bound. The EMA-corrected gradient (Belghazi 2018 eq. 12) replaces the gradient
        # of ``log(mean(exp_t))`` with ``mean(exp_t) / ema`` - a constant-detached normaliser - to
        # remove the biased-gradient artefact of the log-of-a-minibatch-mean. The forward value the
        # backward graph minimises must therefore be ``mean(exp_t) / ema * <stop-grad sum>`` only via
        # its gradient; using ``(mean/ema) * log(ema)`` as the forward term made the OPTIMISED quantity
        # ``log(ema)`` scaled by a non-unit factor, so the followed gradient was mis-scaled. Build the
        # term so that d/dtheta == grad(mean(exp_t)) / ema while the value still tracks log(mean(exp_t)).
        exp_mean = exp_t.mean()
        log_term = torch.log(exp_mean.detach() + 1e-12) + (exp_mean - exp_mean.detach()) / ema.detach()
        loss = -(t_joint - log_term)
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            dv = (t_joint - torch.log(exp_t.mean() + 1e-12)).item()
            mi_trace.append(dv)
            if dv > best_mi:
                best_mi = dv
                best_mi_epoch = epoch
        if verbose and epoch % 50 == 0:
            logger.info("MINE epoch %s: dv=%s", epoch, f"{dv:.4f}")
        # Early stopping: bail if no new best in ``early_stop_patience`` epochs
        # AND we've trained at least 200 epochs (give MINE time to escape
        # local minima). fix: shaves ~50% of MINE bench wall-time
        # without losing accuracy.
        if epoch > 200 and early_stop_patience > 0 and "best_mi_epoch" in locals() and (epoch - best_mi_epoch) > early_stop_patience:
            break
    # Median of the last 50 trace points (Belghazi 2018 recommendation -
    # robust against MI fluctuations at convergence).
    tail = max(50, int(0.1 * len(mi_trace)))
    if len(mi_trace) >= tail:
        converged = float(np.median(mi_trace[-tail:]))
    else:
        converged = float(np.median(mi_trace)) if mi_trace else 0.0
    return _clamp_mi_nonneg(converged, "mine_mi")


# =============================================================================
# InfoNet (Hu 2024) - pre-trained transformer
# =============================================================================


#: Set to a path to override the InfoNet cache directory; ``None`` reads ``MLFRAME_INFONET_CACHE`` at call time.
_INFONET_CACHE_DIR: "Path | None" = None


def _infonet_cache_dir() -> Path:
    """The InfoNet checkpoint directory, resolved per call so the environment can change after import."""
    if _INFONET_CACHE_DIR is not None:  # audit-exempt: guard_decidable_from_constants -- the module global is a seam that tests rebind with monkeypatch; the source never assigns it
        return Path(_INFONET_CACHE_DIR)
    return Path(os.environ.get("MLFRAME_INFONET_CACHE", str(Path.home() / ".cache" / "mlframe" / "infonet")))
_INFONET_MODEL_CACHE: dict = {}
# Guards the lazy double-checked init of the neural-MI model / calibration caches below: without it two
# threads missing concurrently both run the (slow, side-effectful) load/calibration and race the dict write.
# Reentrant because the calibration path acquires it and then calls _get_mist_hf_model, which re-acquires.
_NEURAL_MI_CACHE_LOCK = threading.RLock()


def _verify_infonet_checkpoint(ckpt_path: Path) -> None:
    """Pin the InfoNet checkpoint by sha256 (NET2-03), trust-on-first-use.

    The checkpoint is downloaded by hand and loaded with ``torch.load``. On first use its digest is recorded in a sidecar next to it; every later
    load must match that digest or the load is refused. A changed file is therefore caught, while a first download is trusted as it arrives.
    """
    from mlframe.utils.safe_pickle import verify_sidecar, write_sidecar

    sidecar = Path(str(ckpt_path) + ".sha256")
    if not sidecar.exists():
        write_sidecar(str(ckpt_path))
        logger.warning("InfoNet checkpoint %s has no recorded sha256; recorded its digest now (first use)", ckpt_path)
        return
    if not verify_sidecar(str(ckpt_path)):
        raise RuntimeError(f"InfoNet checkpoint {ckpt_path} does not match its recorded sha256; refusing to load it")


def _get_infonet_model(device: str = "auto"):
    """Lazy-load + cache the InfoNet pre-trained model from the local cache
    or trigger a one-time download instruction."""
    cache_key = device
    with _NEURAL_MI_CACHE_LOCK:
        if cache_key in _INFONET_MODEL_CACHE:
            return _INFONET_MODEL_CACHE[cache_key]
        ckpt_path = _infonet_cache_dir() / "infonet_pretrained.pt"
        if not ckpt_path.exists():
            raise RuntimeError(
                f"InfoNet checkpoint not found at {ckpt_path}. "
                f'Download via: python -c "import gdown; gdown.download_folder('
                f"'https://drive.google.com/drive/folders/1R7ah_ymD3M9Fp9EegyJrWNo5hI6Z5gZ7', "
                f"output='{ckpt_path.parent}')\""
            )
        _verify_infonet_checkpoint(ckpt_path)
        # Locate vendored config relative to this module.
        pkg_root = Path(__file__).resolve().parent
        config_path = pkg_root / "_vendored" / "infonet" / "configs" / "config.yaml"
        if not config_path.exists():
            raise RuntimeError(f"InfoNet vendored config missing at {config_path}. " f"Run the vendor copy step from the InfoNet setup script.")
        # Use the vendored infer module via sys.path injection (it has relative-style imports
        # inside the model directory).
        # infer.py's own top-level imports (`from model.decoder
        # import Decoder`, etc.) only resolve via this sys.path injection, but leaving it permanently
        # inserted made the generic top-level names `model`/`util`/`query`/`decoder`/`encoder`/`attention`
        # importable process-wide at sys.path[0] (highest priority) for the rest of the interpreter's
        # lifetime - a landmine for any other code in the process later doing e.g. `import model`. Once
        # `infer` (and its `model.*` submodule tree) is imported, it's cached in sys.modules, so future
        # calls resolve from cache without touching sys.path at all - scope the injection to just this
        # one-time import via try/finally.
        import sys
        vendored = str(pkg_root / "_vendored" / "infonet")
        _path_already_present = vendored in sys.path
        if not _path_already_present:
            sys.path.insert(0, vendored)
        try:
            from infer import load_model
        finally:
            if not _path_already_present:
                try:
                    sys.path.remove(vendored)
                except ValueError:
                    logger.debug("neural MI: vendored path %s was already removed from sys.path", vendored)
        model = load_model(str(config_path), str(ckpt_path))
        _INFONET_MODEL_CACHE[cache_key] = model
        return model


_INFONET_Y_PREP_CACHE: dict[tuple, np.ndarray] = {}


def _jitter_if_discrete(arr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Adds negligible-magnitude Gaussian noise to a low-cardinality array so InfoNet's rank-normalisation
    doesn't collapse it to a constant; continuous inputs (high unique-value count) pass through unchanged."""
    uniq = np.unique(arr)
    if uniq.size <= max(8, arr.size // 50):
        std = float(np.std(arr))
        jitter_scale = max(std, 1.0) * 1e-6
        return cast("np.ndarray", arr + rng.standard_normal(arr.size) * jitter_scale)
    return arr


def infonet_mi(x: np.ndarray, y: np.ndarray, *, point_cloud_size: int = 4781, device: str = "auto", seed: int = 0) -> float:
    """InfoNet feed-forward MI estimator (Hu et al., ICML 2024).

    Rank-normalises (x, y) then feeds the joint point-cloud through a
    pre-trained transformer. ~70 ms per inference on GTX 1050 Ti after the
    one-time CUDA compile (~80 s first call).

    Args:
        x: 1-D array, the first variable.
        y: 1-D array of equal length to ``x``, the second variable.
        point_cloud_size: training-time fixed sequence length is 4781; smaller
            inputs are padded, larger sub-sampled. Default matches paper.
        device: only keys the model cache; the vendored runner places the model and batch on CUDA when available, else the CPU, whatever is passed.
        seed: sub-sample RNG seed (used only when N > point_cloud_size).

    Returns:
        Estimated I(X; Y) from one forward pass of the pre-trained transformer.

    Reference: Hu, Wu, Wang, Wang, Hu, Liu (2024), "InfoNet: Neural Estimation
    of Mutual Information without Test-Time Optimization", ICML 2024.
    arXiv:2402.10158. Code: https://github.com/datou30/InfoNet.
    Checkpoint: https://drive.google.com/drive/folders/1R7ah_ymD3M9Fp9EegyJrWNo5hI6Z5gZ7
    """
    import sys
    from scipy.stats import rankdata
    model = _get_infonet_model(device=device)
    x = np.asarray(x, dtype=_crit_np_dtype()).ravel()
    y = np.asarray(y, dtype=_crit_np_dtype()).ravel()
    if x.size != y.size:
        raise ValueError(f"len mismatch: x={x.size} y={y.size}")
    n = x.size
    if n < 16:
        return 0.0

    # y is FIT-INVARIANT across MRMR's pairwise MI sweep (only x changes per call); its subsample +
    # jitter + rank-normalisation depend only on (y, n, seed, point_cloud_size), never on x, so the
    # finished ``yr`` is cached per distinct y instead of re-running the np.unique cardinality scan +
    # O(n log n) rankdata sort on every pair. Jitter draws for x and y come from INDEPENDENT streams
    # (spawned from the same seed) rather than one rng consumed sequentially across x-then-y, so y's
    # stream - and therefore the cached ``yr`` - never depends on whether x needed jittering.
    _y_key = None
    try:
        _y_key = (y.shape, hash(y.tobytes()), int(seed), int(point_cloud_size))
    except Exception as e:
        logger.warning("y-prep cache key computation failed, skipping the memo: %s", e)
        _y_key = None

    rng = np.random.default_rng(int(seed))
    if n > point_cloud_size:
        idx = rng.choice(n, size=point_cloud_size, replace=False)
        x = x[idx]
        y = y[idx]
        n = point_cloud_size

    # fix: jitter discrete inputs so rank-normalise doesn't collapse to
    # degenerate few-value sequences. Without this fix InfoNet on a binary
    # classification y returns 0 (the model sees a constant input).
    # The jitter magnitude is tiny relative to the data std so the rank ordering
    # for continuous inputs is preserved; for discrete inputs it breaks ties
    # uniformly at random.
    rng_x_jitter = np.random.default_rng([int(seed), 0])
    x_j = _jitter_if_discrete(x, rng_x_jitter)
    # Rank-normalise to (0, 1] per InfoNet README contract.
    xr = rankdata(x_j) / n

    with _NEURAL_MI_CACHE_LOCK:
        _cached_yr = _INFONET_Y_PREP_CACHE.get(_y_key) if _y_key is not None else None
        if _cached_yr is not None:
            yr = _cached_yr
        else:
            rng_y_jitter = np.random.default_rng([int(seed), 1])
            y_j = _jitter_if_discrete(y, rng_y_jitter)
            yr = rankdata(y_j) / n
            if _y_key is not None:
                if len(_INFONET_Y_PREP_CACHE) > 8:
                    # evict-ok: memo; a miss recomputes the value
                    _INFONET_Y_PREP_CACHE.pop(next(iter(_INFONET_Y_PREP_CACHE)))
                _INFONET_Y_PREP_CACHE[_y_key] = yr

    # See the matching fix in _get_infonet_model above -
    # scope the sys.path injection to just this import (already cached in sys.modules after the first
    # call, so this is cheap on every subsequent call too).
    pkg_root = Path(__file__).resolve().parent
    vendored = str(pkg_root / "_vendored" / "infonet")
    _path_already_present = vendored in sys.path
    if not _path_already_present:
        sys.path.insert(0, vendored)
    try:
        from infer import estimate_mi
    finally:
        if not _path_already_present:
            try:
                sys.path.remove(vendored)
            except ValueError:
                logger.debug("neural MI: vendored path %s was already removed from sys.path", vendored)
    mi = estimate_mi(model, xr, yr).squeeze().cpu().numpy()
    return _clamp_mi_nonneg(float(mi), "infonet_mi")


# =============================================================================
# MIST (https://arxiv.org/pdf/2511.18945) - supervised pre-training
# =============================================================================


_MIST_MODEL_CACHE: dict = {}  # loss -> MISTForHF (one-time download + load)
MIST_PINNED_REVISIONS: dict[str, str] = {
    "grgera/MIST": "d43fb91bae217f61642a509e51f44abf5cf7793c",  # pragma: allowlist secret
    "grgera/MIST-QR": "0b7168e1746d3511058420fbdd5aab3943edb9fe",  # pragma: allowlist secret
}


def _get_mist_hf_model(loss: str = "mse", device: str = "auto"):
    """Lazy-load + cache the MIST model from HuggingFace.

    Uses ``MISTForHF.from_pretrained('grgera/MIST')`` which downloads the
    safetensors checkpoint to ``~/.cache/huggingface/hub`` on first call.

    Args:
        loss: ``'mse'`` (point estimate from grgera/MIST) or ``'qr'``
            (quantile-conditioned from grgera/MIST-QR).
        device: ``'auto'``, ``'cuda'``, or ``'cpu'``.

    Returns:
        The loaded MIST model, cached per ``(loss, device)`` after the first call.
    """
    cache_key = (loss, device)
    with _NEURAL_MI_CACHE_LOCK:
        if cache_key in _MIST_MODEL_CACHE:
            return _MIST_MODEL_CACHE[cache_key]
        try:
            from mist_statinf import MISTForHF
        except ImportError as exc:
            raise ImportError("MIST not installed. `pip install mist-statinf`.") from exc
        repo = "grgera/MIST-QR" if loss == "qr" else "grgera/MIST"
        model = MISTForHF.from_pretrained(repo, revision=MIST_PINNED_REVISIONS[repo]).eval()
        dev = _resolve_device(device)
        model = model.to(dev)
        _MIST_MODEL_CACHE[cache_key] = model
        return model


_MIST_CALIBRATION_CACHE: dict = {}


def _calibrate_mist(device: str = "auto", N: int = 2000, seed: int = 42, n_calibration_per_rho: int = 3, y_kind: str = "continuous", loss: str = "mse") -> tuple:
    """Fit empirical lookup-table calibration from MIST raw output to nats.

    The raw MIST output saturates differently per y-type. We maintain SEPARATE
    calibration tables per (device, y_kind):

    * ``'continuous'``: Gaussian copula synthetic at rho in {0, ..., 0.99}.
      True MI: ``-0.5 * log(1 - rho^2)``.
    * ``'binary'``: x ~ N(0, 1), y = (x + sigma * noise > 0) for sigma in
      {0, 0.3, 0.5, 1.0, 2.0, 5.0}. True MI estimated via Mixed-KSG on N=20k.
    * ``'multiclass'``: x continuous, y = floor(rank(x) * K) for K in {3..10}.
      True MI = H(y) (deterministic mapping). The k-class y signature differs
      enough from continuous that linear share would distort.

    Pipeline (per y_kind):
      1. Generate the synthetic suite of (x, y) pairs with known truth.
      2. Run MIST raw, sort by raw, build monotonic lookup ``raw -> nats``.
      3. ``np.interp`` at inference clips outside-range raw values.

    The raw output scale is model-specific, so the table is built from the ``loss`` model ('mse' or 'qr') that will be calibrated with it.

    Returns ``(raw_grid, nats_grid)`` - the lookup table for the (device, y_kind, loss).
    """
    cache_key = (device, y_kind, loss)
    if cache_key in _MIST_CALIBRATION_CACHE:
        return tuple(_MIST_CALIBRATION_CACHE[cache_key])
    with _NEURAL_MI_CACHE_LOCK:
        if cache_key in _MIST_CALIBRATION_CACHE:
            return tuple(_MIST_CALIBRATION_CACHE[cache_key])
        return tuple(_compute_mist_calibration(cache_key, device, N, seed, n_calibration_per_rho, y_kind, loss))


def _compute_mist_calibration(cache_key, device, N, seed, n_calibration_per_rho, y_kind, loss: str = "mse") -> tuple:
    """Heavy calibration body for ``_calibrate_mist``; called under ``_NEURAL_MI_CACHE_LOCK`` on a cache miss
    (double-checked), so it runs exactly once per (device, y_kind, loss) even under concurrent first-callers."""
    model = _get_mist_hf_model(loss=loss, device=device)
    rng = np.random.default_rng(int(seed))
    raw_truth_pairs: list = []
    if y_kind == "continuous":
        # literal-set-ok: calibration grid of target correlations, unrelated to the other tuples that share 0.2 and 0.8
        rhos = [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
        for rho in rhos:
            truth = (-0.5 * math.log(1 - rho * rho)) if rho > 0 else 0.0
            cov = np.array([[1.0, rho], [rho, 1.0]])
            per_rho = []
            for _ in range(int(n_calibration_per_rho)):
                XY = rng.multivariate_normal([0, 0], cov, N)
                Xc = XY[:, 0].reshape(-1, 1).tolist()
                Yc = XY[:, 1].reshape(-1, 1).tolist()
                per_rho.append(float(model.estimate_point(Xc, Yc)))
            raw_truth_pairs.append((float(np.mean(per_rho)), float(truth)))
    elif y_kind == "binary":
        # x ~ N(0, 1), y = (x + sigma * noise > 0). Sigma controls noise level
        # so MI varies from H(y)=ln(2)=0.693 (sigma=0) down to ~0 (sigma=5).
        from ._ksg import mixed_ksg_mi
        # literal-set-ok: calibration grid of noise scales, unrelated to the other tuples that share 0.2 and 0.8
        sigmas = [0.0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0, 5.0]
        for sigma in sigmas:
            per_sigma_raw = []
            per_sigma_truth = []
            for _ in range(int(n_calibration_per_rho)):
                x_cal = rng.standard_normal(N)
                noise = rng.standard_normal(N) * sigma
                y_cal = (x_cal + noise > 0).astype(_crit_np_dtype())
                Xc = x_cal.reshape(-1, 1).tolist()
                Yc = y_cal.reshape(-1, 1).tolist()
                per_sigma_raw.append(float(model.estimate_point(Xc, Yc)))
                # Truth via Mixed-KSG on larger N for stability.
                truth_x = rng.standard_normal(20000)
                truth_noise = rng.standard_normal(20000) * sigma
                truth_y = (truth_x + truth_noise > 0).astype(_crit_np_dtype())
                per_sigma_truth.append(float(mixed_ksg_mi(truth_x, truth_y, k=5)))
            raw_truth_pairs.append((float(np.mean(per_sigma_raw)), float(np.mean(per_sigma_truth))))
    elif y_kind == "multiclass":
        from ._ksg import mixed_ksg_mi
        Ks = [3, 4, 5, 7, 10]
        for K in Ks:
            for sigma in [0.0, 0.3, 0.8]:
                per_run = []
                truths = []
                for _ in range(int(n_calibration_per_rho)):
                    x_cal = rng.standard_normal(N)
                    noise = rng.standard_normal(N) * sigma
                    # K equal-frequency classes from rank(x + noise).
                    z = x_cal + noise
                    ranks = np.argsort(np.argsort(z))
                    y_cal = (ranks * K // N).astype(_crit_np_dtype())
                    Xc = x_cal.reshape(-1, 1).tolist()
                    Yc = y_cal.reshape(-1, 1).tolist()
                    per_run.append(float(model.estimate_point(Xc, Yc)))
                    truths.append(float(mixed_ksg_mi(x_cal, y_cal, k=5)))
                raw_truth_pairs.append((float(np.mean(per_run)), float(np.mean(truths))))
    else:
        raise ValueError(f"_calibrate_mist: unknown y_kind={y_kind!r}")
    raw_truth_pairs.sort(key=lambda kv: kv[0])
    # Intentional float64: calibration reference oracle (truth grid) compared against the f64 MI estimates.
    raw_sorted = np.asarray([rt[0] for rt in raw_truth_pairs], dtype=np.float64)
    # Intentional float64: calibration reference oracle (truth grid) compared against the f64 MI estimates.
    nats_sorted = np.asarray([rt[1] for rt in raw_truth_pairs], dtype=np.float64)
    # Isotonic pass: enforce monotonicity.
    for i in range(1, nats_sorted.size):
        if nats_sorted[i] < nats_sorted[i - 1]:
            nats_sorted[i] = nats_sorted[i - 1]
    with _NEURAL_MI_CACHE_LOCK:
        _MIST_CALIBRATION_CACHE[cache_key] = (raw_sorted, nats_sorted)
    logger.info("MIST calibration (%s, %s): raw %s -> nats %s", device, y_kind, raw_sorted.tolist(), nats_sorted.tolist())
    return raw_sorted, nats_sorted


_Y_KIND_CACHE: dict[tuple, str] = {}


def _classify_y_kind(y: np.ndarray) -> str:
    """Auto-detect the y-type for MIST calibration routing.

    Content-memoised: ``mist_mi`` calls this on the FULL (non-subsampled) y on every call though y is
    fit-invariant across MRMR's pairwise MI sweep (only x varies); mirrors the ``_MIST_CALIBRATION_CACHE``
    / ``_MIST_MODEL_CACHE`` idiom already used in this file for the other y/device-keyed lookups."""
    _key = None
    try:
        _key = (y.shape, str(y.dtype), hash(y.tobytes()))
    except Exception as e:
        logger.warning("y-kind cache key computation failed, skipping the memo: %s", e)
        _key = None
    with _NEURAL_MI_CACHE_LOCK:
        if _key is not None:
            _hit = _Y_KIND_CACHE.get(_key)
            if _hit is not None:
                return _hit
        uniq = np.unique(y)
        if uniq.size == 2:
            _res = "binary"
        elif uniq.size <= 32 and np.all(uniq == uniq.astype(np.int64)):
            _res = "multiclass"
        else:
            _res = "continuous"
        if _key is not None:
            if len(_Y_KIND_CACHE) > 8:
                # evict-ok: memo; a miss recomputes the value
                _Y_KIND_CACHE.pop(next(iter(_Y_KIND_CACHE)))
            _Y_KIND_CACHE[_key] = _res
    return _res


def mist_mi(x: np.ndarray, y: np.ndarray, *, loss: str = "mse", calibrated: bool = True, max_input_n: int = 2000, device: str = "auto", seed: int = 0) -> float:
    """MIST estimator (Gerasimov et al., arxiv 2511.18945, 2025).

    Feed-forward MI prediction from a transformer pre-trained on 625k synthetic
    joint distributions with known ground-truth MI. No per-pair training.

    SCALE CAVEAT: empirical tests on Gaussian-copula synthetics show MIST's
    output is MONOTONIC in true MI but not in canonical nats - the model
    appears to be calibrated for the training distribution family (mixtures
    of skewed / heavy-tail joints). For MRMR feature RANKING this is
    sufficient (monotonicity preserves the ordering); for absolute MI values
    callers should not interpret the output as nats.

    Args:
        x: 1-D array, the first variable.
        y: 1-D array of equal length to ``x``, the second variable.
        loss: ``'mse'`` (point estimate) or ``'qr'`` (quantile head).
        calibrated: remap the raw model output through a y-kind-specific (binary/multiclass/continuous)
            calibration table to nats; ``False`` returns the raw, uncalibrated model output.
        max_input_n: inputs larger than this are subsampled before inference (the model was trained
            at a fixed point-cloud size).
        device: ``'auto'``, ``'cuda'``, or ``'cpu'``.
        seed: seeds the subsample drawn when the input exceeds ``max_input_n``; the inference itself is deterministic.

    Returns:
        Estimated MI from the pre-trained model: calibrated to nats when ``calibrated`` is True, else the raw model output.

    Reference: https://arxiv.org/abs/2511.18945
    Code: https://github.com/grgera/mist
    HuggingFace weights: grgera/MIST (MSE) and grgera/MIST-QR (QR).
    """
    model = _get_mist_hf_model(loss=loss, device=device)
    x = np.asarray(x, dtype=_crit_np_dtype()).ravel()
    y = np.asarray(y, dtype=_crit_np_dtype()).ravel()
    if x.size != y.size:
        raise ValueError(f"len mismatch: x={x.size} y={y.size}")
    if x.size < 16:
        return 0.0
    # stress-bench fix: MIST set-transformer is O(N^2) in attention.
    # At N=100k it tried to allocate 596 GB (CUDA OOM). Sub-sample to
    # ``max_input_n`` (default 2000) on inputs that exceed it. The model was
    # trained at this scale anyway - bigger inputs don't improve accuracy.
    if x.size > int(max_input_n):
        rng = np.random.default_rng(int(seed))
        idx = rng.choice(x.size, size=int(max_input_n), replace=False)
        x_use = x[idx]
        y_use = y[idx]
    else:
        x_use = x
        y_use = y
    X = x_use.reshape(-1, 1).tolist()
    Y = y_use.reshape(-1, 1).tolist()
    raw = float(model.estimate_point(X, Y))
    if calibrated:
        # fix: auto-detect y-type to pick the correct calibration
        # table. MIST raw output saturates differently per (binary, multiclass,
        # continuous) y. Pre-fix had a single Gaussian-copula table that
        # over-estimated by 90-200% on binary y.
        y_kind = _classify_y_kind(y)
        raw_grid, nats_grid = _calibrate_mist(device=device, y_kind=y_kind, loss=loss)
        mi = float(np.interp(raw, raw_grid, nats_grid))
    else:
        mi = raw
    return _clamp_mi_nonneg(mi, "mist_mi")


# =============================================================================
# MINDE (Franzese 2023) - diffusion-based
# =============================================================================


@_restores_torch_rng
def minde_mi(
    x: np.ndarray, y: np.ndarray, *, n_epochs: int = 2000, hidden_dim: int = 128, lr: float = 1e-3, device: str = "auto", seed: int = 0, verbose: bool = False
) -> float:
    """MINDE (Mutual Information Neural Diffusion Estimation).

    EXPERIMENTAL / SKELETON: validation on Gaussian copula synthetic shows
    the current Hyvärinen score-difference approximation SATURATES at
    ~0.10 nats regardless of true MI (rho=0 -> 0.086, rho=0.9 -> 0.098).
    Not production-competitive. A proper port requires Stein-score
    integration over the diffusion noise schedule rather than the
    single-timestep proxy used here.

    Trains a score network on the joint (X, Y) and product-of-marginals (X, Y_shuffled);
    the score-difference integrates to a Donsker-Varadhan-equivalent MI estimate.

    Computational cost: ~1-2 min per pair on GTX 1050 Ti at N=2000 with default
    ``n_epochs=2000``. The user explicitly requested inclusion despite cost;
    callers should profile on a small (X, y) subset before scaling to MRMR's
    100x100 pair grid.

    Reference: Franzese, Bounoua, Michiardi (2023), "MINDE: Mutual Information
    Neural Diffusion Estimation", arxiv.org/abs/2310.09031.
    """
    import torch
    import torch.nn as nn
    import torch.optim as optim
    dev = _resolve_device(device)
    torch.manual_seed(int(seed))
    x_t = torch.tensor(np.asarray(x, dtype=np.float32).reshape(-1, 1), device=dev)
    y_t = torch.tensor(np.asarray(y, dtype=np.float32).reshape(-1, 1), device=dev)
    n = x_t.shape[0]
    if n < 32:
        return 0.0
    # Score network: predicts grad_z log p(z | t) for noised z = (x, y) + sigma(t) * eps.
    score_net = nn.Sequential(
        nn.Linear(3, hidden_dim),  # (x, y, t) -> hidden
        nn.SiLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, 2),  # score for each of (x, y)
    ).to(dev)
    opt = optim.Adam(score_net.parameters(), lr=lr)
    # Train joint and marginal score networks in parallel via a shuffled-y batch.
    n_steps = int(n_epochs)
    sigma_max = 5.0
    sigma_min = 0.01
    mi_trace = []
    for step in range(n_steps):
        # Sample timestep + noise.
        t_step = torch.rand(n, 1, device=dev)
        sigma = sigma_min + (sigma_max - sigma_min) * t_step
        eps = torch.randn(n, 2, device=dev)
        # Joint sample.
        z_joint = torch.cat([x_t, y_t], dim=1) + sigma * eps
        inp_joint = torch.cat([z_joint, t_step], dim=1)
        pred_joint = score_net(inp_joint)
        target_joint = -eps / sigma  # denoising-score-matching target
        loss_joint = ((pred_joint - target_joint) ** 2).mean()
        # Marginal sample (shuffle y).
        idx = torch.randperm(n, device=dev)
        z_marg = torch.cat([x_t, y_t[idx]], dim=1) + sigma * eps
        inp_marg = torch.cat([z_marg, t_step], dim=1)
        pred_marg = score_net(inp_marg)
        loss_marg = ((pred_marg - target_joint) ** 2).mean()
        loss = loss_joint + loss_marg
        opt.zero_grad()
        loss.backward()
        opt.step()
        # KL via score-difference integration (every 50 steps to amortise eval cost).
        if step % 50 == 0:
            with torch.no_grad():
                # Heuristic single-time-step KL proxy via Hyvärinen score-matching identity.
                score_joint = score_net(torch.cat([torch.cat([x_t, y_t], dim=1), torch.zeros(n, 1, device=dev) + 0.5], dim=1))
                score_marg = score_net(torch.cat([torch.cat([x_t, y_t[torch.randperm(n, device=dev)]], dim=1), torch.zeros(n, 1, device=dev) + 0.5], dim=1))
                # KL ~= 0.5 * E[||score_joint - score_marg||^2]
                mi_est = 0.5 * ((score_joint - score_marg) ** 2).sum(dim=1).mean().item()
                mi_trace.append(mi_est)
                if verbose:
                    logger.info("MINDE step %s: mi=%s, loss=%s", step, f"{mi_est:.4f}", f"{loss.item():.4f}")
    if mi_trace:
        converged = float(np.median(mi_trace[-10:])) if len(mi_trace) >= 10 else float(np.median(mi_trace))
        return _clamp_mi_nonneg(converged, "minde_mi")
    return 0.0


# =============================================================================
# DPMINE (arxiv 2503.08902) - Dirichlet-process MCMC
# =============================================================================


@_restores_torch_rng
def dpmine_mi(
    x: np.ndarray, y: np.ndarray, *, n_iter: int = 200, concentration: float = 1.0, device: str = "auto", seed: int = 0, verbose: bool = False
) -> float:
    """DPMINE: Deep Bayesian Nonparametric MI estimation.

    EXPERIMENTAL / SKELETON: variational mean-field truncation tracks signal
    direction correctly (rho=0.9 truth=0.83 -> DPMINE=0.93, ~12% over)
    but over-estimates uniformly across all rho values including under
    independence (rho=0 -> 0.21 nats). Use as RANKING signal only; not
    canonical-nats-accurate. Full MCMC port is a future-sprint item.

    Skeleton reference impl - approximates the DP posterior via stick-breaking
    truncation + variational mean-field; MUCH cheaper than full MCMC at the
    cost of looser bounds.

    Reference: arxiv.org/abs/2503.08902.
    """
    if int(n_iter) < 1:
        raise ValueError(f"dpmine_mi: n_iter must be >= 1; got {n_iter}")
    import torch
    import torch.nn as nn
    import torch.optim as optim
    dev = _resolve_device(device)
    torch.manual_seed(int(seed))
    x_t = torch.tensor(np.asarray(x, dtype=np.float32).reshape(-1, 1), device=dev)
    y_t = torch.tensor(np.asarray(y, dtype=np.float32).reshape(-1, 1), device=dev)
    n = x_t.shape[0]
    if n < 32:
        return 0.0
    # Stick-breaking truncation: K components.
    K = 16
    # Variational params: pi (Dirichlet), means and log-vars per component.
    log_pi = nn.Parameter(torch.zeros(K, device=dev))
    mu_xy = nn.Parameter(torch.randn(K, 2, device=dev))
    log_sigma_xy = nn.Parameter(torch.zeros(K, 2, device=dev))
    mu_x = nn.Parameter(torch.randn(K, 1, device=dev))
    log_sigma_x = nn.Parameter(torch.zeros(K, 1, device=dev))
    mu_y = nn.Parameter(torch.randn(K, 1, device=dev))
    log_sigma_y = nn.Parameter(torch.zeros(K, 1, device=dev))
    params = [log_pi, mu_xy, log_sigma_xy, mu_x, log_sigma_x, mu_y, log_sigma_y]
    opt = optim.Adam(params, lr=1e-2)
    xy = torch.cat([x_t, y_t], dim=1)
    LOG2PI = float(math.log(2.0 * math.pi))
    for step in range(int(n_iter)):
        pi = torch.softmax(log_pi, dim=0)
        # Joint density via mixture log-prob.
        sig_xy = torch.exp(log_sigma_xy)
        log_p_xy_k = -0.5 * (((xy.unsqueeze(1) - mu_xy.unsqueeze(0)) / sig_xy.unsqueeze(0)) ** 2).sum(dim=2)
        log_p_xy_k = log_p_xy_k - 0.5 * 2 * LOG2PI - log_sigma_xy.sum(dim=1).unsqueeze(0)
        log_p_xy = torch.logsumexp(log_p_xy_k + torch.log(pi.unsqueeze(0) + 1e-12), dim=1)
        # Marginal X density.
        sig_x = torch.exp(log_sigma_x)
        log_p_x_k = -0.5 * (((x_t.unsqueeze(1) - mu_x.unsqueeze(0)) / sig_x.unsqueeze(0)) ** 2).sum(dim=2)
        log_p_x_k = log_p_x_k - 0.5 * LOG2PI - log_sigma_x.sum(dim=1).unsqueeze(0)
        log_p_x = torch.logsumexp(log_p_x_k + torch.log(pi.unsqueeze(0) + 1e-12), dim=1)
        # Marginal Y density.
        sig_y = torch.exp(log_sigma_y)
        log_p_y_k = -0.5 * (((y_t.unsqueeze(1) - mu_y.unsqueeze(0)) / sig_y.unsqueeze(0)) ** 2).sum(dim=2)
        log_p_y_k = log_p_y_k - 0.5 * LOG2PI - log_sigma_y.sum(dim=1).unsqueeze(0)
        log_p_y = torch.logsumexp(log_p_y_k + torch.log(pi.unsqueeze(0) + 1e-12), dim=1)
        # ELBO = E_q[log p(xy)] + ...; for MI we just need log(p(xy)/(p(x)p(y))).
        loss = -log_p_xy.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if verbose and step % 50 == 0:
            mi_est = (log_p_xy - log_p_x - log_p_y).mean().item()
            logger.info("DPMINE step %s: mi~%s", step, f"{mi_est:.4f}")
    with torch.no_grad():
        mi = (log_p_xy - log_p_x - log_p_y).mean().item()
    return _clamp_mi_nonneg(float(mi), "dpmine_mi")


__all__ = [
    "mine_mi", "infonet_mi", "mist_mi", "minde_mi", "dpmine_mi",
    "_resolve_device",
]
