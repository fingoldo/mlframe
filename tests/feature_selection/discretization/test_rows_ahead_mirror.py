"""The categorisation's column blocks are sent to the device on the stacking worker: the device edge search reads the registered copy instead of uploading, the codes are unchanged, a NaN block
drops its copy, and every copy is gone once the categorisation returns."""

import numpy as np
import pandas as pd
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _fe_frame_device_store as store


def _frame(n: int, k: int, seed: int = 0, nan_col: "int | None" = None) -> pd.DataFrame:
    """A float32 frame of ``k`` separate columns (each a pandas block of its own, so the categorisation stacks them)."""
    rng = np.random.default_rng(seed)
    cols = {f"c{j}": rng.standard_normal(n).astype(np.float32) for j in range(k)}
    if nan_col is not None:
        cols[f"c{nan_col}"][::17] = np.nan
    return pd.DataFrame(cols)


def test_a_mirrored_block_serves_its_column_slices():
    """``device_block_rows`` of a column slice of the transpose of a registered rows block returns the matching device rows, and nothing once the mirror is forgotten."""
    from mlframe.utils.cupy_pinned import empty_pinned

    host = empty_pinned((12, 500), np.float32)
    host[:] = np.random.default_rng(1).standard_normal((12, 500)).astype(np.float32)
    dev = cp.asarray(host)
    store.register_rows_mirror(host, dev)
    try:
        got = store.device_block_rows(host.T[:, 3:9])
        assert got is not None and bool(cp.array_equal(got, dev[3:9]))
        whole = store.device_block(host.T)
        assert whole is not None and bool(cp.array_equal(whole, dev.T))
        assert store.device_block_rows(host.T[::2, 3:9]) is None  # a row-strided slice is not a run of device rows
    finally:
        store.forget_rows_mirror(host.T)
    assert store.device_block_rows(host.T[:, 3:9]) is None or not store._MIRRORS


def test_a_dead_block_drops_its_mirror():
    """The mirror goes with its host block."""
    import gc

    host = np.ascontiguousarray(np.random.default_rng(2).standard_normal((4, 64)).astype(np.float32))
    store.register_rows_mirror(host, cp.asarray(host))
    assert store._MIRRORS
    del host
    gc.collect()
    assert not store._MIRRORS


@pytest.mark.parametrize("nan_col", [None, 3])
def test_categorisation_reads_the_mirrors_and_gives_the_same_codes(monkeypatch, nan_col):
    """The quantile categorisation of a wide frame in column blocks: with the rows sent ahead every device edge search reads a mirror (no upload of its own) and the codes equal those of the
    run without; a block with a NaN drops its mirror; no mirror is left afterwards."""
    from mlframe.feature_selection.filters.discretization import _discretization_dataset as dd
    from mlframe.feature_selection.filters.discretization import _partition_edges_gpu as pe
    from mlframe.feature_selection.filters.discretization import _rows_ahead as ra

    df = _frame(20000, 60, nan_col=nan_col)
    monkeypatch.setattr(dd, "_NUMERIC_BLOCK_BYTES", 20000 * 4 * 16)  # 16-column blocks
    monkeypatch.setattr(pe, "partition_edges_device_chosen", lambda size: True)
    uploads: list = []
    real_rows = pe._block_rows

    def spy(cp_, arr, rows_in, j0, j1):
        """Record whether the block came from a mirror."""
        uploads.append(store._mirror_rows(arr[:, j0:j1]) is not None)
        return real_rows(cp_, arr, rows_in, j0, j1)

    monkeypatch.setattr(pe, "_block_rows", spy)
    spec = _quantile_spec()
    with_ahead = dd.categorize_dataset(df, binning=spec)
    monkeypatch.setattr(ra, "rows_ahead_wanted", lambda *a, **kw: False)
    seen_with = list(uploads)
    uploads.clear()
    without = dd.categorize_dataset(df, binning=spec)
    np.testing.assert_array_equal(with_ahead[0], without[0])
    assert not store._MIRRORS
    clean_blocks = [True] * len(seen_with) if nan_col is None else None
    if nan_col is None:
        assert seen_with == clean_blocks and seen_with
    else:
        assert not all(seen_with)  # the NaN block's mirror was dropped before its edges ran
    assert not any(uploads)


def _quantile_spec():
    """MRMR's default binning spec (the quantile partition with a row-count rule)."""
    from mlframe.feature_selection.filters._binning_spec import make_binning_spec

    return make_binning_spec("quantile", warn=False)


class _Ready:
    """A stand-in copy-done event that records the host waits on it."""

    def __init__(self):
        self.waits = 0

    def synchronize(self):
        """Count a host wait."""
        self.waits += 1


@pytest.mark.parametrize("drop", ["forget", "dead", "clear", "replace"])
def test_dropping_a_mirror_waits_for_its_copy(drop):
    """Every way a mirror goes (forgotten, its block dead, the store cleared, a new copy of the same block registered) waits for the copy into it first: the buffer goes back to the pool."""
    import gc

    host = np.ascontiguousarray(np.random.default_rng(3).standard_normal((4, 64)).astype(np.float32))
    ready = _Ready()
    store.register_rows_mirror(host, cp.asarray(host), ready)
    assert ready.waits == 0
    if drop == "forget":
        store.forget_rows_mirror(host)
    elif drop == "dead":
        del host
        gc.collect()
    elif drop == "clear":
        store.clear_frame_store()
    else:
        store.register_rows_mirror(host, cp.asarray(host))
        store.forget_rows_mirror(host)
    assert ready.waits == 1
    assert not store._MIRRORS


def test_a_reader_of_a_copy_in_flight_gets_the_block():
    """The stacking worker no longer waits for its copy: a reader's stream waits for the copy's event, so the rows it reads are the block's."""
    from mlframe.feature_selection.filters.discretization._rows_ahead import stacked_rows_on_device

    rng = np.random.default_rng(4)
    columns = [rng.standard_normal(200_000).astype(np.float32) for _ in range(24)]
    rows = stacked_rows_on_device(columns, None)
    try:
        entry = store._MIRRORS[id(store._root(rows))]
        assert entry[5] is not None  # registered with the copy's event
        got = store.device_block_rows(rows.T[:, 5:17])
        np.testing.assert_array_equal(cp.asnumpy(got), np.stack(columns[5:17]))
    finally:
        store.forget_rows_mirror(rows)
    assert not store._MIRRORS
