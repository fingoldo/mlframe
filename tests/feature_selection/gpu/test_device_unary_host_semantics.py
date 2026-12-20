"""The device forms of the plain unaries give the host registry's values, zeros and NaN included, and the operand table is the same whether its plain columns are computed
on the host first or left pending on the host and built on the device.

The negative-power unaries (``reciproc``, ``invsquared``, ``invqubed``, ``invcbrt``, ``invsqrt``) give a fixed 1e9 at an exact zero on the host (``_safe_pow``); the device batch
kernel and ``_unary_apply`` gave an infinity there. ``cupy.sign`` gives 0 for NaN where ``numpy.sign`` keeps NaN, which also made the device ``signed`` binary finite on a NaN
operand. The device table keeps the device values of the plain columns while the host table computes them with the host unary when a host reader asks, so the two must agree.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

cp = pytest.importorskip("cupy")
pytestmark = pytest.mark.skipif(not has_device(cp), reason="no usable CUDA device")

from mlframe.feature_selection.filters import _gpu_resident_operand_build as ob
from mlframe.feature_selection.filters._gpu_resident_shared import _unary_apply
from mlframe.feature_selection.filters.feature_engineering import _GPU_UNARY_OPS, create_unary_transformations

_HOST = create_unary_transformations("maximal")
_NAMES = sorted(ob.BATCH_UNARY_NAMES & set(_HOST))
_EDGES = [0.0, -0.0, 1e-30, -1e-30, 1e-200, -1e-200, np.nan, np.inf, -np.inf, 1e30, -2.0, 2.0, 0.5, -0.5]


def _raw(dtype):
    """A standard-normal sample with the edge values appended, in ``dtype``."""
    rng = np.random.default_rng(3)
    return np.concatenate([rng.standard_normal(2000) * 3, _EDGES]).astype(dtype)


def _host(name, raw):
    """The host registry column, stored as float32 like the operand table."""
    with np.errstate(all="ignore"):
        return np.asarray(_HOST[name](raw)).astype(np.float32)


def _assert_same(got, want, label):
    """Same NaN cells, same infinities, finite values equal to 1e-6 relative."""
    assert got.shape == want.shape, label
    assert np.array_equal(np.isnan(got), np.isnan(want)), label
    assert np.array_equal(np.where(np.isinf(got), got, 0), np.where(np.isinf(want), want, 0)), label
    fin = np.isfinite(want)
    assert fin.any(), label
    np.testing.assert_allclose(got[fin], want[fin], rtol=1e-6, atol=0, err_msg=label)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_batch_kernel_gives_the_host_values(dtype, monkeypatch):
    """Every column the batch kernel builds equals the host registry's column, at the zeros and NaN too."""
    raw = _raw(dtype)
    assert len(_NAMES) >= 20
    monkeypatch.setattr(ob, "operand_table_device_chosen", lambda n, p=0, **_k: True)
    specs = [(j, raw, nm) for j, nm in enumerate(_NAMES)]
    dev, n_gpu, n_cpu = ob.build_resident_operand_table(np.zeros((raw.size, len(_NAMES)), np.float32), specs)
    assert (n_gpu, n_cpu) == (len(_NAMES), 0)
    got = cp.asnumpy(dev)
    for j, nm in enumerate(_NAMES):
        _assert_same(got[:, j], _host(nm, raw), f"batch {nm} {dtype.__name__}")


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("name", _NAMES)
def test_elementwise_device_forms_give_the_host_values(name, dtype):
    """``_unary_apply`` and the ``_GPU_UNARY_OPS`` entry of a name give the host registry's column."""
    raw = _raw(dtype)
    want = _host(name, raw)
    with np.errstate(all="ignore"):
        _assert_same(cp.asnumpy(_unary_apply(cp, name, cp.asarray(raw)).astype(cp.float32)), want, f"_unary_apply {name}")
        if name in _GPU_UNARY_OPS and name != "log":  # the dict's log shifts per column of a matrix, the registry per vector: same values, other call shape
            _assert_same(cp.asnumpy(_GPU_UNARY_OPS[name](cp, cp.asarray(raw)).astype(cp.float32)), want, f"_GPU_UNARY_OPS {name}")


def test_signed_binary_keeps_a_nan_operand_nan():
    """``signed`` = sign(a) * |b| is NaN where ``a`` is NaN on the device, as on the host."""
    from mlframe.feature_selection.filters._gpu_resident_extval import _extval_op_gpu
    from mlframe.feature_selection.filters._gpu_resident_shared import _BINARY_APPLY_OPS

    a = np.array([np.nan, -1.5, 0.0, 2.0])
    b = np.array([3.0, 2.0, 4.0, -1.0])
    want = np.sign(a) * np.abs(b)
    _assert_same(cp.asnumpy(_extval_op_gpu(cp, 7, cp.asarray(a), cp.asarray(b))), want, "extval signed")
    _assert_same(cp.asnumpy(_BINARY_APPLY_OPS["signed"](cp, cp.asarray(a), cp.asarray(b))), want, "shared signed")


def _table_inputs(n=4000):
    """Three raw operands (one with zeros and NaN), every plain unary of the batch kernel, and the pair pool over them."""
    rng = np.random.default_rng(5)
    raws = [rng.standard_normal(n), rng.uniform(-2, 2, n), rng.standard_normal(n)]
    raws[2][:20] = 0.0
    raws[2][20:30] = np.nan
    pairs = {((0, 1), 0.1): None, ((1, 2), 0.2): None}
    names = ["identity", "reciproc", "invsqrt", "sign", "sqr", "sin", "log", "exp"]
    return raws, pairs, names


def _build(raws, pairs, names, monkeypatch, *, defer: bool, calls: "dict | None" = None):
    """``_build_operand_table`` over the inputs with the deferral on or off; returns ``(host table, vars_transformations)``. ``calls`` counts the host calls of each unary."""
    from mlframe.feature_selection.filters._feature_engineering_pairs import _pairs_setup as ps

    monkeypatch.setattr(ob, "operand_table_device_chosen", lambda n, p=0, **_k: True)  # the device rebuild route, whatever the cache says for this size
    monkeypatch.setattr(ps, "_device_rebuilds_plain_columns", lambda tv: defer)
    tv = np.full((raws[0].size, 3 * len(names)), -7.0, dtype=np.float32)
    counts = {} if calls is None else calls

    def counted(nm):
        """The host unary ``nm``, counting its calls."""

        def f(x):
            """``_HOST[nm](x)``, one call counted."""
            counts[nm] = counts.get(nm, 0) + 1
            return _HOST[nm](x)

        return f

    vt = ps._build_operand_table(
        prospective_pairs=pairs,
        transformed_vars=tv,
        _unary_names_eff=names,
        unary_transformations={nm: counted(nm) for nm in names},
        _extval_raw_col=lambda v: raws[v],
        _prewarp_active=False,
        _prewarp_spec_by_var={},
        _gate_med_median_by_var={},
        cols=["a", "b", "c"],
        verbose=0,
        logger=ps._module_logger,
        gpu_compatible_unary_names=lambda: set(),
    )
    return tv, vt


def test_deferred_table_equals_the_host_computed_table(monkeypatch):
    """The deferred build's device table equals the eager host table column for column; its host table holds the plain columns pending until read, then equals it too."""
    from mlframe.feature_selection.filters import _gpu_resident_materialise as rm

    raws, pairs, names = _table_inputs()
    eager_calls: dict = {}
    lazy_calls: dict = {}
    eager, vt_e = _build(raws, pairs, names, monkeypatch, defer=False, calls=eager_calls)
    lazy, vt_l = _build(raws, pairs, names, monkeypatch, defer=True, calls=lazy_calls)
    assert vt_e == vt_l and len(vt_e) == 3 * len(names)
    assert all(eager_calls.get(nm) == 3 for nm in names)  # the eager path computes every column on the host
    # the deferred path computes on the host only the unaries the batch kernel does not build (log, whose shift depends on the column): the rest stay pending
    assert set(lazy_calls) == {nm for nm in names if nm not in ob.BATCH_UNARY_NAMES} == {"log"}
    pending = ob._pending_of(lazy)
    assert pending and all(np.isnan(lazy[:, c]).all() for c in pending)  # nothing copied back
    entry = rm._PREBUILT_OPERAND_TABLE.get(id(lazy))
    assert entry is not None and entry[0]() is lazy
    device = cp.asnumpy(entry[1])
    for key, col in vt_e.items():
        _assert_same(device[:, col], eager[:, col], str(key))  # the device unaries give the host registry's values
    ob.fill_operand_table(lazy)
    assert not ob._pending_of(lazy)
    for key, col in vt_e.items():
        _assert_same(lazy[:, col], eager[:, col], str(key))


def test_a_failed_device_build_leaves_the_host_table_complete(monkeypatch):
    """When the device build raises, the deferred columns are computed on the host: the table equals the eager one."""
    from mlframe.feature_selection.filters import _gpu_resident_fe as rf

    raws, pairs, names = _table_inputs()
    eager, vt = _build(raws, pairs, names, monkeypatch, defer=False)

    def boom(*_a, **_k):
        """A device build that fails."""
        raise RuntimeError("device build failed")

    monkeypatch.setattr(rf, "build_resident_operand_table", boom)
    lazy_calls: dict = {}
    lazy, _ = _build(raws, pairs, names, monkeypatch, defer=True, calls=lazy_calls)
    assert len(vt) == 3 * len(names) and all(lazy_calls.get(nm) == 3 for nm in names)  # every column computed on the host after the failure
    for key, col in vt.items():
        _assert_same(lazy[:, col], eager[:, col], str(key))


def test_builder_fills_a_deferred_column_it_copies_from_the_host(monkeypatch):
    """A deferred column the build copies from the host (here a fallback unary) is computed on the host first, and leaves ``deferred``; a device-built one stays."""
    raw = _raw(np.float64)
    monkeypatch.setattr(ob, "operand_table_device_chosen", lambda n, p=0, **_k: True)
    table = np.full((raw.size, 2), -7.0, dtype=np.float32)
    deferred = {0: (raw, _HOST["sin"]), 1: (raw, _HOST["reciproc"])}
    dev, n_gpu, n_cpu = ob.build_resident_operand_table(table, [(0, raw, "sin"), (1, raw, "reciproc")], fallback_unaries=("sin",), deferred=deferred)
    assert (n_gpu, n_cpu) == (1, 1) and list(deferred) == [1]
    _assert_same(table[:, 0], _host("sin", raw), "host-filled sin")
    _assert_same(cp.asnumpy(dev)[:, 0], _host("sin", raw), "uploaded sin")
    _assert_same(cp.asnumpy(dev)[:, 1], _host("reciproc", raw), "device reciproc")


def test_upload_route_fills_every_deferred_column(monkeypatch):
    """With the host table chosen for upload, every deferred column is computed before the upload."""
    raw = _raw(np.float64)
    monkeypatch.setattr(ob, "operand_table_device_chosen", lambda n, p=0, **_k: False)
    table = np.full((raw.size, 2), -7.0, dtype=np.float32)
    deferred = {0: (raw, _HOST["invsqrt"]), 1: (raw, _HOST["sign"])}
    dev, n_gpu, n_cpu = ob.build_resident_operand_table(table, [(0, raw, "invsqrt"), (1, raw, "sign")], deferred=deferred)
    assert (n_gpu, n_cpu) == (0, 2) and deferred == {}
    for j, nm in enumerate(("invsqrt", "sign")):
        _assert_same(table[:, j], _host(nm, raw), nm)
        _assert_same(cp.asnumpy(dev)[:, j], _host(nm, raw), nm)
