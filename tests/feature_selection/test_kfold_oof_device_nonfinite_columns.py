"""A NaN / inf column no longer sends the whole k-fold OOF block to the host: finite columns run on the device, the odd ones on the host binner; values match the all-host fold."""
import numpy as np
import pytest


def _cuda_device_count() -> int:
    """Number of CUDA devices visible to cupy, 0 when the runtime cannot be queried."""
    import cupy as cp

    try:
        return int(cp.cuda.runtime.getDeviceCount())
    except Exception:
        return 0


def test_split_columns_match_host_fold(monkeypatch):
    """_folds_on_device with NaN and inf columns equals _kfold_one_fold column by column (device round-off only)."""
    pytest.importorskip("cupy")
    if _cuda_device_count() == 0:
        pytest.skip("no CUDA device")
    from mlframe.feature_selection.filters import _kfold_oof_mi_gpu as K
    from mlframe.feature_selection.filters import _orthogonal_three_gate_mi_fe as M

    monkeypatch.setattr(K, "kfold_oof_mi_device_enabled", lambda n, c: True)
    rng = np.random.default_rng(5)
    n = 6000
    raw = rng.standard_normal((n, 6)).astype(np.float32)
    eng = rng.standard_normal((n, 5)).astype(np.float32)
    y = (raw[:, 0] + 0.5 * rng.standard_normal(n) > 0).astype(np.int64)
    raw[rng.choice(n, 40, replace=False), 2] = np.nan
    eng[rng.choice(n, 25, replace=False), 3] = np.inf
    folds = M._stratified_fold_indices(y, 3, 0)
    dev = M._folds_on_device(raw, eng, y, folds, n, 10)
    assert dev is not None
    assert len(dev) == len(folds)
    for test_idx, got in zip(folds, dev):
        want = M._kfold_one_fold(test_idx, n, y, raw, eng, raw.shape[1], eng.shape[1], 10)
        np.testing.assert_allclose(got[0], want[0], atol=1e-6)
        np.testing.assert_allclose(got[1], want[1], atol=1e-6)


def test_folds_of_one_matrix_upload_it_once(monkeypatch):
    """Every fold of a matrix scores from one resident copy: the host matrix crosses H2D once, not once per fold."""
    pytest.importorskip("cupy")
    if _cuda_device_count() == 0:
        pytest.skip("no CUDA device")
    import cupy as cp

    from mlframe.feature_selection.filters import _kfold_oof_mi_gpu as K

    rng = np.random.default_rng(11)
    n = 6000
    arr = rng.standard_normal((n, 7)).astype(np.float32)
    y = (arr[:, 0] + 0.5 * rng.standard_normal(n) > 0).astype(np.int64)
    idx = rng.permutation(n)
    uploaded: list = []
    real_asarray = cp.asarray

    def counting(obj, *a, **k):
        """Record the byte size of every host array handed to ``cp.asarray``."""
        if isinstance(obj, np.ndarray):
            uploaded.append(int(obj.nbytes))
        return real_asarray(obj, *a, **k)

    monkeypatch.setattr(cp, "asarray", counting)
    with K.held_on_device(arr):
        for f in range(3):
            test_idx = np.sort(idx[f::3])
            train_idx = np.setdiff1d(np.arange(n), test_idx)
            got = K.fold_mi_device(arr, train_idx, test_idx, (y[test_idx] > 0).astype(np.int64), 10)
            assert got is not None and got.shape == (7,)
    assert sum(1 for b in uploaded if b >= arr.nbytes) == 1
    assert not K._held_matrices()  # released on exit


def test_matrix_too_big_for_the_pool_goes_up_once_in_column_blocks(monkeypatch):
    """With a pool room that holds only a few columns, the folds run block by block: every column crosses H2D once for all the folds, and the values equal the whole-matrix run's."""
    pytest.importorskip("cupy")
    if _cuda_device_count() == 0:
        pytest.skip("no CUDA device")
    import cupy as cp

    from mlframe.feature_selection.filters import _fe_gpu_vram as V
    from mlframe.feature_selection.filters import _kfold_oof_mi_gpu as K
    from mlframe.feature_selection.filters import _orthogonal_three_gate_mi_fe as M

    monkeypatch.setattr(K, "kfold_oof_mi_device_enabled", lambda n, c: True)
    rng = np.random.default_rng(3)
    n = 6000
    raw = rng.standard_normal((n, 12)).astype(np.float32)
    eng = rng.standard_normal((n, 9)).astype(np.float32)
    y = (raw[:, 0] + 0.5 * rng.standard_normal(n) > 0).astype(np.int64)
    folds = M._stratified_fold_indices(y, 3, 0)
    whole = M._folds_on_device(raw, eng, y, folds, n, 10)
    assert whole is not None
    column = n * 4
    monkeypatch.setattr(V, "pool_room_bytes", lambda _cp: 5 * 4 * column)  # five columns per block
    uploaded: list = []
    real_asarray = cp.asarray

    def counting(obj, *a, **k):
        """Record the byte size of every host matrix handed to ``cp.asarray``."""
        if isinstance(obj, np.ndarray) and obj.ndim == 2:
            uploaded.append(int(obj.nbytes))
        return real_asarray(obj, *a, **k)

    monkeypatch.setattr(cp, "asarray", counting)
    blocked = M._folds_on_device(raw, eng, y, folds, n, 10)
    assert blocked is not None
    for a, b in zip(whole, blocked):
        np.testing.assert_allclose(a[0], b[0], atol=1e-9)
        np.testing.assert_allclose(a[1], b[1], atol=1e-9)
    assert sum(uploaded) == (raw.shape[1] + eng.shape[1]) * column, (sum(uploaded), uploaded)


def test_a_block_without_room_is_cut_in_halves_on_the_device(monkeypatch):
    """A card without room for the whole block (the sizing probe refuses past a byte figure) scores halves of it on the device, never the host, and the values equal the whole-block run's."""
    pytest.importorskip("cupy")
    if _cuda_device_count() == 0:
        pytest.skip("no CUDA device")
    from mlframe.feature_selection.filters import _fe_gpu_vram as V
    from mlframe.feature_selection.filters import _kfold_oof_mi_gpu as K
    from mlframe.feature_selection.filters import _orthogonal_three_gate_mi_fe as M

    monkeypatch.setattr(K, "kfold_oof_mi_device_enabled", lambda n, c: True)
    rng = np.random.default_rng(8)
    n = 6000
    raw = rng.standard_normal((n, 40)).astype(np.float32)
    eng = rng.standard_normal((n, 24)).astype(np.float32)
    y = (raw[:, 0] + 0.5 * rng.standard_normal(n) > 0).astype(np.int64)
    folds = M._stratified_fold_indices(y, 3, 0)
    whole = M._folds_on_device(raw, eng, y, folds, n, 10)
    real = V.fe_gpu_has_vram_cushion
    limit = 2 * 4 * 12 * n  # room for the two row slices of 12 columns
    monkeypatch.setattr(V, "fe_gpu_has_vram_cushion", lambda b=0, **k: b <= limit if k.get("sizing") else real(b, **k))
    widths: list = []
    real_fold = K.fold_mi_device
    monkeypatch.setattr(K, "fold_mi_device", lambda arr, *a: (widths.append(int(arr.shape[1])), real_fold(arr, *a))[1])
    monkeypatch.setattr(M, "_fold_test_bins", lambda *a, **k: pytest.fail("a block the device can score went to the host"))
    cut = M._folds_on_device(raw, eng, y, folds, n, 10)
    assert widths and max(widths) <= 12, widths
    for a, b in zip(whole, cut):
        np.testing.assert_allclose(a[0], b[0], atol=1e-9)
        np.testing.assert_allclose(a[1], b[1], atol=1e-9)


def test_a_fold_the_device_fails_is_scored_on_the_host_alone(monkeypatch):
    """One device fold that fails goes to the host binner for that block and fold only; the other folds stay on the device and every value equals the host fold's."""
    pytest.importorskip("cupy")
    if _cuda_device_count() == 0:
        pytest.skip("no CUDA device")
    from mlframe.feature_selection.filters import _kfold_oof_mi_gpu as K
    from mlframe.feature_selection.filters import _orthogonal_three_gate_mi_fe as M

    monkeypatch.setattr(K, "kfold_oof_mi_device_enabled", lambda n, c: True)
    rng = np.random.default_rng(9)
    n = 6000
    raw = rng.standard_normal((n, 6)).astype(np.float32)
    eng = rng.standard_normal((n, 5)).astype(np.float32)
    y = (raw[:, 0] + 0.5 * rng.standard_normal(n) > 0).astype(np.int64)
    folds = M._stratified_fold_indices(y, 3, 0)
    calls: list = []
    real_fold = K.fold_mi_device

    def flaky(arr, train_idx, *a):
        """The second device call fails, the rest run."""
        calls.append(1)
        return None if len(calls) == 2 else real_fold(arr, train_idx, *a)

    monkeypatch.setattr(K, "fold_mi_device", flaky)
    dev = M._folds_on_device(raw, eng, y, folds, n, 10)
    assert dev is not None and len(calls) == 2 * len(folds)
    for test_idx, got in zip(folds, dev):
        want = M._kfold_one_fold(test_idx, n, y, raw, eng, raw.shape[1], eng.shape[1], 10)
        np.testing.assert_allclose(got[0], want[0], atol=1e-6)
        np.testing.assert_allclose(got[1], want[1], atol=1e-6)
