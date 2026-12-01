"""Save-side orchestration for mlframe model bundles.

Carved verbatim from ``training/io.py`` (2026-06-22) to bring the parent under
the 1000-LOC ceiling. Holds only :func:`save_mlframe_model` (atomic-write +
sidecar + version-stamp orchestration); ``load_mlframe_model`` + the
``_SafeUnpickler`` trust boundary stay in the parent ``io.py``.

``logger`` is created module-locally; the remaining parent-defined helpers
(``_LEAN_STRIP_FIELDS``, ``atomic_write_bytes``, ``_write_save_meta_sidecar``)
are imported LAZILY inside ``save_mlframe_model`` rather than at module top, so
the static import graph has no ``_io_save -> io -> _io_save`` cycle. The parent
imports ``save_mlframe_model`` from here at the BOTTOM of ``io.py``.
"""

from __future__ import annotations

import os
import logging
import threading
from types import SimpleNamespace
from typing import Optional, Dict, Any

import dill  # nosec B403 - pickle used only for trusted same-process/dev-local round-trips, see call sites in this file

from mlframe._optional_imports import import_optional
from mlframe.utils.log_throttle import log_throttle

logger = logging.getLogger("mlframe.training.io")

# _collect_pre_dump_swaps mutates the SHARED nested object graph IN PLACE (torch.compile swap,
# Lightning-bloat nulling) and restores only in a `finally` block; `lean=True` only shallow-copies the
# TOP-LEVEL SimpleNamespace, so nested sub-objects are the same live references the caller's model still
# holds. Two concurrent save_mlframe_model calls on bundles sharing a nested sub-object (e.g. parallel
# per-model saves referencing a shared preprocessing pipeline) could otherwise interleave their
# strip/restore windows -- one call's dump could see the other's stripped/nulled state, or a restore
# could race a strip. Serializing the strip-dump-restore critical section process-wide is the safe fix;
# saves are I/O-bound and infrequent, so losing save/save parallelism is a non-issue. RLock (not Lock):
# the auto_lean_retry path recurses into save_mlframe_model from the SAME thread while still inside this
# lock's critical section.
_SAVE_MUTATION_LOCK = threading.RLock()


def _describe_unpicklable(payload, error) -> str:
    """Best-effort description of WHAT in ``payload`` pickle rejected.

    The fallback used to log only ``type(err).__name__`` -- "AttributeError" and nothing else -- which names
    neither the attribute nor the object holding it, so the dill fallback stayed a permanent mystery rather
    than a lead. pickle's own message usually carries the qualified name of the offending local/lambda, and
    for an object graph the offending ATTRIBUTE can be found by pickling each one on its own.

    Never raises: this runs on an error path whose job is to fall back, not to diagnose perfectly.
    """
    import pickle as _pk  # nosec B403 - probing only, nothing is loaded

    detail = str(error).strip().splitlines()[0] if str(error).strip() else ""
    culprits = []
    try:
        state = getattr(payload, "__dict__", None)
        if isinstance(state, dict):
            for name, value in state.items():
                try:
                    _pk.dumps(value, protocol=_pk.HIGHEST_PROTOCOL)
                except Exception as exc:  # noqa: PERF203 -- per-iteration fault isolation is intentional, not a hoisting candidate
                    logger.debug("attribute %r is unpicklable (%s: %s)", name, type(exc).__name__, exc)
                    culprits.append(name)
        elif isinstance(payload, dict):
            for name, value in payload.items():
                try:
                    _pk.dumps(value, protocol=_pk.HIGHEST_PROTOCOL)
                except Exception as exc:  # noqa: PERF203 -- per-iteration fault isolation is intentional, not a hoisting candidate
                    logger.debug("key %r is unpicklable (%s: %s)", name, type(exc).__name__, exc)
                    culprits.append(str(name))
    except Exception as exc:
        logger.debug("pickle-culprit walk failed (%s: %s); the report keeps whatever it found", type(exc).__name__, exc)
    parts = []
    if detail:
        parts.append(detail[:200])
    if culprits:
        parts.append("offending attribute(s): " + ", ".join(sorted(culprits)[:8]))
    # Explicit: an empty ``parts`` is the "we learned nothing" case, not a falsy value to be defaulted away.
    return "; ".join(parts) if parts else "no further detail available"


def _warn_if_model_tripped_sensors(model: object, file: str) -> None:
    """Say at SAVE time that this model tripped a regression sensor, naming each trip.

    The collapse sensor and the envelope clip each warn where they fire, hundreds of log lines before the artefact
    is written, so a reader arriving at "Model saved successfully" has no indication that the thing just persisted
    was flagged four times. Repeating the verdict at the point of persistence puts it where the decision is made.
    """
    try:
        from mlframe.training.reporting.shared import sensor_trips_for

        name = getattr(model, "model_name", None) or type(model).__name__
        trips = sensor_trips_for(name)
        if not trips:
            return
        summary = ", ".join(f"{t.get('sensor')}:{t.get('branch')}" for t in trips)
        logger.warning(
            "[sensor-trips] the model just saved to %s tripped %d regression sensor(s) during evaluation: %s. "
            "Its predictions were flagged as pathological and/or clipped back into the training envelope, so "
            "treat the persisted artefact as suspect until those are explained.",
            file, len(trips), summary,
        )
    except Exception as exc:  # a save must never fail because a diagnostic could not be read
        logger.debug("sensor-trip lookup at save time failed (%s); artefact is unaffected", exc)


# Name-based strip for the canonical attrs. Broadened beyond the original
# ("_trainer", "prediction_datamodule") because a 2.4 GB MLP dump survived
# the name-only strip: a Lightning Trainer / DataModule / DataLoader that
# carries the whole 4M-row training dataset was held under a DIFFERENT
# attr name (e.g. the Lightning ``.trainer`` backref, a retained
# ``datamodule`` / ``*_dataloader``). The TYPE-based check below is the
# robust catch-all; these names are the cheap fast path.
_BLOAT_ATTR_NAMES = (
    "_trainer", "trainer", "prediction_datamodule", "datamodule",
    "_datamodule", "train_dataloader", "val_dataloader",
    "test_dataloader", "predict_dataloader",
)


def _looks_like_training_bloat(v: object) -> bool:
    """True for objects that carry the training dataset but are never
    needed for INFERENCE: a Lightning Trainer / *DataModule, or a torch
    DataLoader / Dataset. Duck-typed by module + class name so io.py does
    not hard-import torch / lightning. The fitted network weights live on
    the LightningModule (NOT matched here), so nulling these is safe."""
    try:
        cls = type(v)
        mod = getattr(cls, "__module__", "") or ""
        name = cls.__name__
    except Exception as exc:
        log_throttle(logger, "_io_save._looks_like_training_bloat", logging.WARNING, "_looks_like_training_bloat: type introspection failed: %s", exc)
        return False
    if mod.startswith(("lightning", "pytorch_lightning")):
        # endswith (not ==) so Trainer subclasses / custom DataModules match.
        if name.endswith("Trainer") or name.endswith("DataModule"):
            return True
    if mod.startswith("torch.utils.data"):
        if name.endswith("DataLoader") or name.endswith("Dataset"):
            return True
    return False


def _collect_pre_dump_swaps(obj: object, walk_seen: set, compile_swaps: list, bloat_strips: list) -> None:
    """Recursively walk ``obj.__dict__`` (cycle-guarded via ``walk_seen``), temporarily stripping FS-internal suite markers, swapping ``torch.compile``-wrapped modules for their original, and nulling heavy Lightning training-only attributes so none of them reach the pickle; each mutation is recorded for restoration in the caller's ``finally`` block."""
    if id(obj) in walk_seen:
        return
    walk_seen.add(id(obj))
    _d = getattr(obj, "__dict__", None)
    if not isinstance(_d, dict):
        return
    for _k, _v in list(_d.items()):
        # FS suite-runtime markers: ``_build_pre_pipelines`` stamps selectors with private ``_mlframe_*`` attributes (selector-kind dispatch tag, weight-aware fit flag, the cross-target identity-cache override) purely so the in-process training loop can route report-build / weight-forwarding / cache reuse. None is needed for INFERENCE, so strip them from the pickle (temp-remove + restore-after-dump, same mechanism as the Lightning bloat strip) so the saved model carries no FS-internal suite state; restored on the caller's in-memory object in the finally block.
        if _k.startswith("_mlframe_") and (
            _k.endswith("_selector_kind_") or _k.endswith("_use_sample_weights_in_fs_") or _k.endswith("_identity_cache_override_") or _k.endswith("_cv_policy_")
        ):
            bloat_strips.append((obj, _k, _v))
            del _d[_k]
            continue
        # torch.compile: swap to the un-compiled underlying nn.Module.
        _orig = getattr(_v, "_orig_mod", None)
        if _orig is not None and _orig is not _v:
            compile_swaps.append((obj, _k, _v))
            _d[_k] = _orig
            # Recurse INTO the swapped-in original; the wrapper itself isn't
            # part of the dumped graph any more.
            _collect_pre_dump_swaps(_orig, walk_seen, compile_swaps, bloat_strips)
            continue
        # Lightning bloat strip: temp-null the heavy training-only objects
        # (by canonical name OR by type) so the 4M-row dataset they hold
        # never reaches the pickle. Don't recurse INTO them -- the whole
        # subtree is about to be discarded for the pickle pass.
        if _v is not None and (_k in _BLOAT_ATTR_NAMES or _looks_like_training_bloat(_v)):
            bloat_strips.append((obj, _k, _v))
            _d[_k] = None
            continue
        _collect_pre_dump_swaps(_v, walk_seen, compile_swaps, bloat_strips)


def _collect_swaps_guarded(payload: object) -> tuple[list, list]:
    """Run the pre-dump strip/swap walk over ``payload``; returns ``(compile_swaps, bloat_strips)``, both empty if the walk itself fails."""
    # torch.compile produces an OptimizedModule wrapper that carries a non-picklable
    # ConfigModuleInstance closure (torch._dynamo). dill.dump raises TypeError
    # "cannot pickle 'ConfigModuleInstance' object". Walk the payload, locate any
    # attribute whose value carries ``_orig_mod`` (the un-compiled underlying
    # nn.Module that torch.compile preserves), temp-swap to the original for the
    # duration of dump, then restore. This keeps the caller's compile state intact
    # after save returns and avoids invasive changes to the model class hierarchy.
    #
    # also strips the Lightning bloat attrs. LightningModule._trainer
    # and PytorchLightningEstimator.prediction_datamodule both hold DataLoader
    # references that carry the whole training dataset. On 4M-row regression
    # this inflated MLP dumps to 311 MB for a network with 14k parameters.
    # Neither is needed for inference. Previously each walk ran independently
    # (2x recursion / seen-set churn for ~2400 mixed entries on c0024 / 1k LTR);
    # merged into one pass below.
    compile_swaps: list = []
    bloat_strips: list = []
    walk_seen: set = set()
    try:
        _collect_pre_dump_swaps(payload, walk_seen, compile_swaps, bloat_strips)
    except Exception as e:
        logger.warning("pre-dump swap collection failed, proceeding with an unswapped dump attempt: %s", e)
        # Defensive: a malformed payload should still attempt the dump; the
        # wrapping try/except below catches dump-time errors. Reset the swap
        # lists so the restore loop at the bottom is a no-op -- but ONLY after undoing whatever the walk already applied to the caller's
        # live object graph (audit 40-F3); dropping the partial lists would leave _trainer / selector markers / compiled modules lost.
        _save_mlframe_model_eager_fallback(compile_swaps)
        _save_mlframe_model_re_fitting(bloat_strips)
        compile_swaps = []
        bloat_strips = []
    return compile_swaps, bloat_strips


def _serialize_payload(payload: object, file: str) -> bytes:
    """Serialize ``payload`` with pickle, falling back to dill (with a WARNING naming the culprit) when pickle rejects it."""
    # Atomic write prevents corruption when two train runs save to
    # the same file concurrently (probe finding).
    #
    # Serialize to bytes BEFORE writing to disk so a pickle-vs-dill
    # fallback decision is made cleanly: dumping straight to the
    # zstd stream would leave the stream half-written if pickle.dump
    # raises mid-graph on an unpicklable closure/lambda, and the
    # subsequent dill.dump would corrupt the output. Worst case the
    # whole bundle lives briefly in RAM at ~payload-size; the dill
    # path is rare so this is a small extra alloc for the typical
    # pickle-fast path.
    import pickle as _pickle  # nosec B403 - pickle used only for trusted same-process/dev-local round-trips, see call sites in this file
    try:
        payload_bytes = _pickle.dumps(payload, protocol=_pickle.HIGHEST_PROTOCOL)
    except (TypeError, AttributeError, _pickle.PicklingError) as _pickle_err:
        # Non-picklable object in the graph -- dill handles closures /
        # lambdas / generators that vanilla pickle rejects.
        # WARNING, not INFO: dill is slower, produces a larger artefact and is far more fragile to load in
        # another environment, so a silent downgrade is a liability the operator should get to act on. The
        # message names the offending attribute, because "AttributeError" alone gave nothing to fix -- and
        # an unpicklable attribute is usually a runtime cache that belongs in ``__getstate__``'s exclusions.
        logger.warning(
            "save_mlframe_model: pickle rejected the payload (%s: %s); falling back to dill for %s. dill is "
            "slower and less portable across environments -- exclude the offending attribute in the object's "
            "__getstate__ (a warmed kernel, memo dict, device buffer or open handle) to stay on pickle.",
            type(_pickle_err).__name__,
            _describe_unpicklable(payload, _pickle_err),
            file,
        )
        payload_bytes = dill.dumps(payload)
    return payload_bytes


def _write_bundle(file: str, payload_bytes: bytes, zstd_kwargs: Dict[str, Any], durable: bool, verbose: int, model: object) -> float:
    """Atomically write the zstd-compressed bytes plus the version sidecar, log the result and return the file size in MB."""
    from mlframe.training.io import atomic_write_bytes, _write_save_meta_sidecar

    def _writer(f):
        """Write the pre-serialized payload bytes through a zstd stream compressor into the atomic-write temp file handle."""
        compressor = import_optional("zstandard", "db", "writing compressed model bundles").ZstdCompressor(**zstd_kwargs)
        # closefd=False: stream_writer.__exit__ would otherwise close the wrapped
        # file (deterministic on Windows when threads=-1 hands the descriptor to
        # a background flush thread). atomic_write_bytes still needs the fd open
        # for its post-write f.flush() / os.fsync(fileno()) -- the durability
        # invariant established for the same-FS atomic rename.
        #
        # BufferedWriter wrapping (64KB/256KB/1MB/4MB) was benchmarked
        # on a fitted RandomForest + 1M-element ndarray payload --
        # all sizes landed within +/-5% of the direct write (high variance).
        # Direct write retained.
        with compressor.stream_writer(f, closefd=False) as zf:
            zf.write(payload_bytes)

    atomic_write_bytes(file, _writer, fsync=durable)
    # write a sidecar .meta.json next to the .dump bundle
    # so the load side can refuse / WARN on version skew. Sidecar approach
    # (vs payload-wrapping) is non-invasive: old loaders simply ignore the
    # extra file; new loaders read it before unpickling.
    try:
        _write_save_meta_sidecar(file, durable=durable)
    except Exception as _meta_err:
        # Sidecar is best-effort: a failure here MUST NOT block the save
        # (the .dump is already on disk). Log at WARN so the operator
        # sees the version-stamp gap.
        logger.warning(
            "save_mlframe_model: failed to write .meta.json sidecar for "
            "%s: %s. Bundle saved; load-time version validation will "
            "fall through to back-compat path.",
            file, _meta_err,
        )
    size_mb = os.path.getsize(file) / (1024 * 1024)
    if verbose > 0:
        logger.info("Model saved successfully to %s. Size: %.2f Mb", file, size_mb)
    _warn_if_model_tripped_sensors(model, file)
    return size_mb


def _lean_retry_if_oversized(
    model: object, file: str, size_mb: float, lean: bool, auto_lean_retry: bool, zstd_kwargs: Dict[str, Any], verbose: int, durable: bool
) -> Optional[bool]:
    """Warn when the saved dump is suspiciously large and, for a non-lean SimpleNamespace, redo the save lean; None when no retry ran."""
    # Suspicious-size sensor. Tabular ML model bundles (CB / XGB / LGB / MLP / Linear) post-zstd should typically
    # land at <50 MB even on million-row training. Anything above the threshold below is almost always an unstripped DataLoader /
    # trainer / optimizer state OR a forgotten OOF blob -- one observed prod MLP dump was 311 MB because
    # ``LightningModule._trainer`` + ``prediction_datamodule`` held refs to the 4M-row training frame (the strip step now nullifies
    # them during pickle). Emit a HARD WARNING so operators see oversized dumps in their run log instead of having to ``ls -lh``
    # the artefact dir.
    _SIZE_SUSPICIOUS_MB = 50.0
    if size_mb > _SIZE_SUSPICIOUS_MB:
        logger.warning(
            "[save-size-sensor] %s: dump is %.1f MB (> %.0f MB suspicious "
            "threshold). Tabular ML bundles should be <50 MB even on million-"
            "row training. Likely cause: a heavy attribute slipped past the "
            "strip layer (e.g. LightningModule.trainer / "
            "prediction_datamodule / fitted OOF preds / trainset_features_stats). "
            "If MLP: confirm save_mlframe_model nullified ``_trainer`` and "
            "``prediction_datamodule`` (added 2026-05-21). If tree booster: "
            "check that ``compute_trainset_metrics`` isn't holding the train "
            "frame on the fitted estimator. If you're saving forensics on "
            "purpose pass ``lean=False`` and ignore this warning.",
            file, size_mb, _SIZE_SUSPICIOUS_MB,
        )
        # Auto-retry with lean=True when the sensor fires on a
        # non-lean save. The default lean=False preserves forensic round-trip
        # parity but lets large per-split arrays leak (~16-32 MB each on 4M
        # rows). When auto_lean_retry=True (default) AND the payload is a
        # SimpleNamespace (lean is a no-op otherwise) AND lean wasn't already on,
        # rewrite the dump in lean form. Caller can disable per-call to keep the
        # original behaviour (e.g. forensic snapshot intentionally kept fat).
        if auto_lean_retry and not lean and isinstance(model, SimpleNamespace):
            if verbose > 0:
                logger.warning(
                    "[save-size-sensor] %s: auto-retrying with lean=True to "
                    "strip per-split + OOF + trainset_features_stats fields. "
                    "Pass ``auto_lean_retry=False`` if you need the full bundle.",
                    file,
                )
            # Note: we call ourselves recursively; auto_lean_retry=False guards
            # against an infinite loop (the lean save can't trip the sensor again
            # under a strip set that's correctly maintained).
            return save_mlframe_model(
                model, file,
                zstd_kwargs=zstd_kwargs, verbose=verbose,
                lean=True, durable=durable,
                auto_lean_retry=False,
            )
    return None


def save_mlframe_model(
    model: object,
    file: str,
    zstd_kwargs: Optional[Dict[str, Any]] = None,
    verbose: int = 1,
    lean: bool = False,
    durable: bool = False,
    auto_lean_retry: bool = True,
    auto_lean_pre_check_mb: float = 50.0,
) -> bool:
    """
    Save an mlframe model to a compressed file.

    Uses zstandard compression and dill serialization to handle complex
    Python objects including lambdas and closures.

    Args:
        model: The model object to save (typically a SimpleNamespace).
        file: Path to the output file.
        zstd_kwargs: Optional compression parameters for zstandard.
            Defaults to level=4, with checksum and content size.
        verbose: Verbosity level. If > 0, logs the file size.
        lean: When True, strip inference-irrelevant heavy fields
            (train_preds/val_preds/test_preds/probs/target, train_od_idx,
            val_od_idx, trainset_features_stats) from a SHALLOW COPY of the
            namespace before serialization. This is the same field set
            handled by :func:`clean_mlframe_model`. The caller's object is
            not mutated. Default False preserves the historical
            "save-everything" behaviour for forensics/round-trip parity;
            callers that only need inference-ready bundles (the harness, prod
            serving) can flip it to skip the dill descent through the
            heaviest numpy attrs (observed 30x save speedup on cb+xgb
            multi-model bundles).
        durable: Default ``False`` (flipped 2026-05-20 per accuracy/perf-
            over-legacy policy). When True, the underlying
            ``atomic_write_bytes`` issues a per-file ``os.fsync`` so the
            saved bundle survives a power loss BEFORE the OS page-cache
            commits. On Windows this costs ~400ms per file
            (FlushFileBuffers waits for the disk WRITE CACHE to commit);
            on the 2026-05-19 multi-model fuzz profile this was 86% of
            save wall (6.09s of 7.11s = 5x speedup by skipping). Atomic
            ``write-tmp-then-rename`` semantics hold either way --
            concurrent readers never see a partial file -- only the
            post-rename DURABILITY window is shortened.
            For ML model bundles the worst case on power loss is
            "re-train" (recoverable), so the default favours speed.
            Pass ``durable=True`` explicitly when writing irreplaceable
            state.
        auto_lean_retry: When True (default) and ``lean=False``, a first save that SUCCEEDS but
            whose dump exceeds the 50 MB size sensor, with a SimpleNamespace payload, is rewritten once with
            ``lean=True`` (prediction fields dropped; the retry call passes ``auto_lean_retry=False`` to avoid
            recursing). A save that raises is NOT retried: it logs and returns ``False``. Pass ``False`` to
            keep the fat dump.
        auto_lean_pre_check_mb: When ``lean=False`` and ``auto_lean_retry=True``, a SimpleNamespace
            payload whose estimated size exceeds this threshold (MB) is proactively flipped to
            ``lean=True`` before the first save attempt, rather than waiting for a failure to
            trigger the retry above. ``0`` disables this pre-flip.
    Snapshot semantics:
        ``pickle.dumps(model)`` deep-walks the model graph and writes a
        FROZEN snapshot to disk. Subsequent in-memory mutation of the
        caller's ``model`` (or of any mutable bundle slot like
        ``composite_target_specs`` / ``dummy_baselines`` / fitted
        estimators) does NOT affect the saved file.

        Wave-19 P2 audit (2026-05-20) raised a concern that "callers
        commonly mutate model.composite_target_specs ... between two
        suite calls; the on-disk dump diverges silently". Re-verified
        2026-05-20: the audit framing was off. Pickle's snapshot
        guarantee is enough -- two distinct saves at different points
        in the caller's mutation timeline correctly produce two
        distinct snapshots (which is exactly what the operator wants).

        The genuine cross-suite-call mutation hazard (one suite mutating
        a shared mutable dict that the next suite reads) is a SEPARATE
        problem already handled by ``main.py``'s ``_copy.deepcopy``
        assignment site at the precomputed-bundle boundary (wave 11
        cluster, commit ``1959016``). No additional copy-on-save logic
        needed here.

    Returns:
        True if save was successful, False otherwise.
    """
    # lazy: parent-defined helpers, imported here to avoid the
    # _io_save <-> io module-level import cycle.
    from mlframe.training.io import _LEAN_STRIP_FIELDS

    if zstd_kwargs is None:
        zstd_kwargs = dict(
            level=4,
            write_checksum=True,
            write_content_size=True,
            threads=-1,
        )
    # Pre-pickle size pre-check via ``pympler.asizeof``.
    # Walking the in-memory object graph is ~300x faster than the fat save
    # itself (bench: asizeof=0.5ms vs save=160ms at N=5M). When the estimate
    # exceeds ``auto_lean_pre_check_mb`` AND the payload is a SimpleNamespace
    # (lean is a no-op otherwise) AND the caller didn't already pin lean,
    # flip lean=True upfront -- saves the fat-then-lean retry double-dump.
    # Threshold defaults to 100 MB in-memory (zstd-level-4 lean dumps land
    # ~50 MB on disk for similar shapes; the 2x margin avoids tripping on
    # borderline payloads that would still fit comfortably).
    #
    # bench-attempt-rejected (_benchmarks/bench_save_asizeof_precheck.py + bench_save_load_profile.py): the asizeof
    # graph walk is already cheap relative to the save -- ~0.02 ms on a shallow ndarray bundle and ~5 ms on a deep
    # fitted-RandomForest graph (300 trees), vs ~250 ms full save; ~3% of save wall, the rest is irreducible
    # pickle.dumps + zstd. No optimization warranted. NOTE asizeof grossly under-estimates Cython/numpy-buffer-backed
    # models (RF: est 0.4 MB vs 155 MB serialized), so it is correctly used ONLY for the SimpleNamespace eager/lean
    # flip and must NOT be swapped for a "cheaper" estimate that would change the gate decision.
    lean = _save_mlframe_model_flip_must_swapped_cheaper(lean, auto_lean_retry, auto_lean_pre_check_mb, model, file)
    if lean and isinstance(model, SimpleNamespace):
        _lean = SimpleNamespace(**{k: v for k, v in vars(model).items() if k not in _LEAN_STRIP_FIELDS})
        _payload: object = _lean
    else:
        _payload = model

    # Acquired here (not via `with`, to avoid re-indenting the whole strip/dump/restore body below) and
    # released at the very end of the `finally:` block further down -- see _SAVE_MUTATION_LOCK's docstring.
    _SAVE_MUTATION_LOCK.acquire()
    _compile_swaps, _bloat_strips = _collect_swaps_guarded(_payload)

    try:
        _payload_bytes = _serialize_payload(_payload, file)
        size_mb = _write_bundle(file, _payload_bytes, zstd_kwargs, durable, verbose, model)
        _retried = _lean_retry_if_oversized(model, file, size_mb, lean, auto_lean_retry, zstd_kwargs, verbose, durable)
        if _retried is not None:
            return _retried
        return True
    except Exception:
        # The caller sees only a False return; without the traceback,
        # production triage of "save returned False" is impossible (pickle / disk-full /
        # torch-compile errors all look identical).
        logger.exception("Could not save model to file %s", file)
        return False
    finally:
        # Restore torch.compile wrappers on the caller's payload so subsequent
        # predict / fit reuses keep the optimized graph rather than the unwrapped
        # eager fallback.
        _save_mlframe_model_eager_fallback(_compile_swaps)
        # Restore Lightning bloat-strip attrs (``_trainer`` /
        # ``prediction_datamodule``) on the caller's payload. The save
        # path nulled them on the IN-MEMORY object during pickle to
        # produce a slim dump (cuts MLP file size 30-60x by dropping
        # DataLoader refs to the training dataset); restore so the
        # caller can still e.g. predict / continue training without
        # re-fitting.
        _save_mlframe_model_re_fitting(_bloat_strips)
        # Release LAST, after every restore above has run -- see _SAVE_MUTATION_LOCK's docstring.
        # The recursive auto_lean_retry call (if any) already ran and returned by this point (its own
        # RLock acquire/release happened entirely within this call's held lock), so releasing here is safe.
        _SAVE_MUTATION_LOCK.release()


def _save_mlframe_model_eager_fallback(_compile_swaps):
    """Block of save_mlframe_model starting at ``for _parent, _k, _orig_v in _compile_swaps:``."""
    for _parent, _k, _orig_v in _compile_swaps:
        try:
            _parent.__dict__[_k] = _orig_v
        except Exception:  # noqa: PERF203 - per-iteration fault isolation is intentional, not a hoisting candidate
            # If something mutated the parent during dump (rare), there's
            # nothing useful to restore - log at debug only.
            logger.debug("save_mlframe_model: could not restore compile-wrapped attr %r", _k)


def _save_mlframe_model_flip_must_swapped_cheaper(lean, auto_lean_retry, auto_lean_pre_check_mb, model, file):
    """Block of save_mlframe_model starting at ``if not lean and auto_lean_retry and auto_lean_pre_check_mb > 0.0 and i``."""
    if not lean and auto_lean_retry and auto_lean_pre_check_mb > 0.0 and isinstance(model, SimpleNamespace):
        try:
            from pympler import asizeof as _pa
            _est_bytes = _pa.asizeof(model)
            _est_mb = _est_bytes / (1024 * 1024)
            if _est_mb > auto_lean_pre_check_mb:
                # Always announced: lean drops prediction fields from the saved file, a data-affecting decision that must not depend on verbosity.
                logger.warning(
                    "[save-size-precheck] %s: in-memory payload ~%.1f MB "
                    "(> %.0f MB threshold) -- flipping lean=True BEFORE the "
                    "fat pickle to skip the auto-retry double-dump. Pass "
                    "``auto_lean_pre_check_mb=0`` to disable this pre-flip.",
                    file, _est_mb, auto_lean_pre_check_mb,
                )
                lean = True
        except ImportError:
            # pympler is a hard dep per pyproject.toml; if it's somehow not
            # importable here we fall through to the post-save sensor retry.
            pass
        except Exception as _pa_err:
            # ``asizeof`` can stack-overflow on deeply-recursive objects with
            # ill-defined __dict__ traversal; never let it block a save.
            logger.debug(
                "[save-size-precheck] pympler.asizeof raised %s; falling through " "to post-save sensor retry.",
                _pa_err,
            )
    return lean


def _save_mlframe_model_re_fitting(_bloat_strips):
    """Block of save_mlframe_model starting at ``for _parent, _k, _orig_v in _bloat_strips:``."""
    for _parent, _k, _orig_v in _bloat_strips:
        try:
            _parent.__dict__[_k] = _orig_v
        except Exception:  # noqa: PERF203 - per-iteration fault isolation is intentional, not a hoisting candidate
            logger.debug(
                "save_mlframe_model: could not restore Lightning bloat attr %r", _k,
            )
