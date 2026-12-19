"""The conditional-MI pre-fill of one screen, with a record of the order-1 pairs the cache holds kept across its rounds.

``_prefill_cond_MIs_gpu`` found the pairs a round misses by copying every key of ``cached_cond_MIs`` out of the typed dict and building a key string per candidate,
each round: 204 rounds, 3.6 s of copies and 2.2 s of key strings at 100000 x 10000. The record holds, per conditioning column, a mask of the candidate columns
whose ``"c|z"`` key is in the cache, and the key count it expects. A round reads its missing pairs off the masks; the keys are listed again only when the
cache holds a different number of keys than the record expects (another writer, a seeded cache), so the missing set is always the snapshot's.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ._numba_utils import arr2str
from ._numba_utils_typed_containers import typed_keys, typed_len, typed_set_many


def rebuild_record(record: dict, cached_cond_MIs: Any, n_cols: int) -> None:
    """Fill ``record`` from the keys of ``cached_cond_MIs``: a mask per conditioning column of the candidate columns with an order-1 ``"c|z"`` key, and the key count."""
    keys = typed_keys(cached_cond_MIs)
    cs: "list[int]" = []
    zs: "list[int]" = []
    for key in keys:
        cand, sep, z = key.partition("|")
        if sep and cand.isdigit() and z.isdigit():
            cs.append(int(cand))
            zs.append(int(z))
    c_arr = np.asarray(cs, dtype=np.int64)
    z_arr = np.asarray(zs, dtype=np.int64)
    inside = c_arr < n_cols
    c_arr, z_arr = c_arr[inside], z_arr[inside]
    masks: "dict[int, np.ndarray]" = {}
    for z_val in np.unique(z_arr).tolist():
        mask = np.zeros(n_cols, dtype=np.bool_)
        mask[c_arr[z_arr == z_val]] = True
        masks[int(z_val)] = mask
    record.clear()
    record.update({"z": masks, "n": len(keys), "n_cols": int(n_cols), "keys": {}})


def prefill_with_record(
    cand_indices: "list[int]", y: Any, factors_data: Any, factors_nbins: Any, selected_vars: Any, cached_cond_MIs: Any, dtype: Any, force: Any, record: dict
) -> "int | None":
    """Write the device ``I(X; Y | Z)`` of every candidate in ``cand_indices`` and every ``z`` of ``selected_vars`` the cache lacks; the number written, or ``None`` when a
    batch came back short (the scalar path fills the rest, so the record no longer holds)."""
    from mlframe.feature_selection.filters.info_theory.shared import conditional_mi_batched_dispatch

    n_cols = int(factors_data.shape[1])
    if record.get("n") != typed_len(cached_cond_MIs) or record.get("n_cols") != n_cols:
        rebuild_record(record, cached_cond_MIs, n_cols)
    masks: "dict[int, np.ndarray]" = record["z"]
    key_of: "dict[int, str]" = record["keys"]
    cand_arr = np.asarray(cand_indices, dtype=np.int64)
    y_index = int(np.asarray(y).ravel()[0])
    nbins = np.asarray(factors_nbins)
    n_written = 0
    for z in selected_vars:
        z_idx = int(z)
        mask = masks.get(z_idx)
        if mask is None:
            mask = masks[z_idx] = np.zeros(n_cols, dtype=np.bool_)
        missing = cand_arr[~mask[cand_arr]]  # candidate order, as the snapshot scan listed them
        if not missing.size:
            continue
        cmi_vec = conditional_mi_batched_dispatch(
            factors_data=factors_data, cand_indices=missing, y_index=y_index, z_index=z_idx, factors_nbins=nbins, dtype=dtype, force=force
        )
        if len(cmi_vec) < missing.size:
            return None
        z_str = arr2str(np.asarray([z_idx], dtype=np.int32))
        names = []
        for c in missing.tolist():
            name = key_of.get(c)
            if name is None:
                name = key_of[c] = arr2str(np.asarray([c], dtype=np.int64))
            names.append(name + "|" + z_str)
        typed_set_many(cached_cond_MIs, names, np.asarray(cmi_vec)[: missing.size])
        mask[missing] = True
        record["n"] += int(missing.size)
        n_written += int(missing.size)
    return n_written
