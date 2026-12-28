"""Regression: the fit-constant FE operand resident-device cache (``_fe_resident_operands``).

Under ``MLFRAME_FE_GPU_STRICT`` the GPU twins re-uploaded the SAME host fit-constant operands (the label ``y``, the conditioning support ``z``, the base feature
columns) on every call. ``resident_operand`` uploads each ONCE per fit and returns the cached device array on subsequent calls (selection-equivalent: same data,
just not re-uploaded), cleared at FE-step teardown alongside the mempool free + the cmi resident cache.

The load-bearing correctness invariant is the CONTENT FINGERPRINT recycled-id guard: ``id()`` is reused by the allocator after the parent is GC'd, so a stale
buffer must never alias a same-role, same-shape operand that holds DIFFERENT values. These tests pin: (1) same content -> ONE upload (cache hit); (2) different
content under the SAME role + shape -> NO alias (the second call returns the second array's values, not the first's);
(3) clearing empties the table.
"""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")


def _gpu_available() -> bool:
    """Gpu available."""
    try:
        return cp.cuda.runtime.getDeviceCount() >= 1
    except Exception:  # pragma: no cover - no driver / no GPU
        return False


if not _gpu_available():  # pragma: no cover - guarded at collection time
    pytest.skip("No CUDA device available", allow_module_level=True)

from mlframe.feature_selection.filters import _fe_resident_operands as R


@pytest.fixture(autouse=True)
def _clear():
    """Helper that clear."""
    R.clear_fe_resident_operands()
    yield
    R.clear_fe_resident_operands()


def test_same_content_hits_uploaded_once(monkeypatch):
    """Two calls with the SAME role + identical (freshly re-allocated) content upload exactly ONCE."""
    n_uploads = {"n": 0}
    orig = cp.asarray

    def spy(a, *args, **kw):
        """Helper that spy."""
        if not isinstance(a, cp.ndarray):
            n_uploads["n"] += 1
        return orig(a, *args, **kw)

    monkeypatch.setattr(cp, "asarray", spy)

    y = np.arange(1000, dtype=np.int64)
    g1 = R.resident_operand(y, "y_test", dtype=np.int64)
    # fresh host object (different id), identical values -> must still hit the cache (keyed on role+content)
    g2 = R.resident_operand(np.arange(1000, dtype=np.int64), "y_test", dtype=np.int64)
    assert g1 is g2, "identical content + role must return the SAME cached device array (one upload)"
    assert n_uploads["n"] == 1, f"fit-constant uploaded {n_uploads['n']}x; expected 1 (resident)"


def test_recycled_id_different_content_does_not_alias():
    """A same-role, same-shape operand with DIFFERENT values must NOT return the stale device buffer.

    This is the recycled-id silent-correctness guard: without the content fingerprint, a second array that happened to reuse the first's identity/role/shape would
    alias the first's stale device copy. With the fingerprint it misses and re-uploads, so the returned values match the SECOND array.
    """
    a = np.zeros(512, dtype=np.int64)
    b = np.arange(512, dtype=np.int64)  # same role + shape + dtype, DIFFERENT values
    ga = R.resident_operand(a, "y_test", dtype=np.int64)
    gb = R.resident_operand(b, "y_test", dtype=np.int64)
    assert ga is not gb, "different content must NOT alias the cached buffer"
    np.testing.assert_array_equal(cp.asnumpy(ga), a)
    np.testing.assert_array_equal(cp.asnumpy(gb), b), "must return the SECOND array's values, never the stale first"


def test_dtype_folded_into_key():
    """The operand is cached in the requested final dtype, and shape/dtype separate entries within a role."""
    y = np.arange(64, dtype=np.int32)
    g = R.resident_operand(y, "y_test", dtype=np.int64)
    assert g.dtype == cp.int64, "operand must be cached in the requested final dtype (collapses repeated astype)"


def test_clear_empties_table():
    """Clear empties table."""
    R.resident_operand(np.arange(8, dtype=np.int64), "y_test", dtype=np.int64)
    assert len(R._FE_RESIDENT_OPERANDS) >= 1
    R.clear_fe_resident_operands()
    assert len(R._FE_RESIDENT_OPERANDS) == 0


def test_teardown_clears_resident_operands(monkeypatch):
    """The FE-step mempool teardown must drop the resident operand cache (so blocks can be reclaimed)."""
    from mlframe.feature_selection.filters._mrmr_fe_step._step_core import _free_gpu_fe_mempool

    monkeypatch.setenv("MLFRAME_FE_GPU_STRICT", "1")
    R.resident_operand(np.arange(8, dtype=np.int64), "y_test", dtype=np.int64)
    assert len(R._FE_RESIDENT_OPERANDS) >= 1
    _free_gpu_fe_mempool()
    assert len(R._FE_RESIDENT_OPERANDS) == 0, "FE-step teardown must clear the resident operand cache"


def test_disable_switch_forces_fresh_upload(monkeypatch):
    """MLFRAME_FE_RESIDENT_OPERANDS=0 (diagnostic A/B) bypasses the cache -> a fresh device array each call."""
    monkeypatch.setenv("MLFRAME_FE_RESIDENT_OPERANDS", "0")
    y = np.arange(32, dtype=np.int64)
    g1 = R.resident_operand(y, "y_test", dtype=np.int64)
    g2 = R.resident_operand(y, "y_test", dtype=np.int64)
    assert g1 is not g2, "disable switch must force a fresh upload (no caching)"


def test_content_hash_njit_fallback_deterministic_and_sensitive():
    # When xxhash is absent, _content_hash uses the copy-free njit word hash. It must be deterministic,
    # sensitive to any 1-element change (the stale-alias guard), and collision-free in practice across dtypes.
    """Content hash njit fallback deterministic and sensitive."""
    import numpy as np
    import mlframe.feature_selection.filters._fe_resident_operands as R

    if R._njit_content_hash is None:
        import pytest

        pytest.skip("numba unavailable")
    orig = R._xxh3_64
    R._xxh3_64 = None  # force the njit fallback path
    try:
        for dt in (np.float64, np.float32, np.int64, np.int8, np.int16):
            x = np.ascontiguousarray(np.arange(1237).astype(dt))
            assert R._content_hash(x) == R._content_hash(x.copy())
            y = x.copy()
            y[7] += 1
            assert R._content_hash(x) != R._content_hash(y)
        # non-8-aligned tail
        t = np.ascontiguousarray(np.random.default_rng(2).integers(0, 9, 1003).astype(np.int8))
        t2 = t.copy()
        t2[-1] += 1
        assert R._content_hash(t) != R._content_hash(t2)
        # 2D operand
        m = np.ascontiguousarray(np.random.default_rng(1).standard_normal((500, 7)))
        assert R._content_hash(m) == R._content_hash(m.copy())
        # no collisions across 5000 distinct small arrays
        rng = np.random.default_rng(9)
        hs = {R._content_hash(np.ascontiguousarray(rng.standard_normal(64))) for _ in range(5000)}
        assert len(hs) == 5000
    finally:
        R._xxh3_64 = orig


def test_resident_code_operand_remembers_the_same_array_and_sees_a_changed_one(monkeypatch):
    """The same codes array is uploaded and range-scanned once; the same array changed in place is uploaded again."""
    cp = pytest.importorskip("cupy")
    from mlframe.feature_selection.filters import _fe_resident_operands as mod

    mod.clear_fe_resident_operands()
    calls = []
    real = mod.resident_operand

    def counting(host, role, dtype=None, **_kwargs):
        """Count the uploads."""
        calls.append(role)
        return real(host, role, dtype=dtype, **_kwargs)

    monkeypatch.setattr(mod, "resident_operand", counting)
    codes = np.arange(4000, dtype=np.int64) % 7
    a = mod.resident_code_operand(codes, "memo_test")
    b = mod.resident_code_operand(codes, "memo_test")
    assert len(calls) == 1 and bool(cp.array_equal(a, b)) and a.dtype == cp.int64
    codes[:] = (codes + 1) % 7
    c = mod.resident_code_operand(codes, "memo_test")
    assert len(calls) == 2 and bool(cp.array_equal(c, cp.asarray(codes)))
    mod.clear_fe_resident_operands()


def test_resident_code_operand_uploads_of_two_threads_overlap(monkeypatch):
    """Two threads uploading different codes are inside the upload at the same time: the memo lock is not held across the probe, the scan and the upload.

    Holding it there made every concurrent FE stage queue behind one upload (the 100000 x 500 fit went from 90 s to 194 s)."""
    import threading

    from mlframe.feature_selection.filters import _fe_resident_operands as mod

    mod.clear_fe_resident_operands()
    inside = threading.Barrier(2, timeout=10.0)
    real = mod.resident_operand

    def meeting(host, role, dtype=None, **_kwargs):
        """Wait for the other thread to be inside its upload too; a serialized upload breaks the barrier."""
        inside.wait()
        return real(host, role, dtype=dtype, **_kwargs)

    monkeypatch.setattr(mod, "resident_operand", meeting)
    arrays = [np.arange(3000, dtype=np.int64) % 5, np.arange(3000, dtype=np.int64) % 9]
    got: list = [None, None]
    errors: list = []

    def run(i):
        """Upload one array."""
        try:
            got[i] = mod.resident_code_operand(arrays[i], f"overlap_{i}")
        except Exception as e:  # swallow-ok: recorded and asserted on below
            errors.append(e)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30.0)
    assert errors == []
    assert len(got) == 2 and all(g is not None and bool(cp.array_equal(g, cp.asarray(a))) for g, a in zip(got, arrays))
    mod.clear_fe_resident_operands()
