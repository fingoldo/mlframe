"""The sorted-space bitset acceptance of the honest null accepts exactly the pairs the exact full scan accepts."""

import numpy as np
import pytest


def _setup(n, kc, n_perm, p1, ties, planted, seed):
    """Sorted orders, tie flags, permuted targets (a subset planted to depend on a column, same number of ones) and the exact k4 reference output."""
    cp = pytest.importorskip("cupy")
    try:  # audit-exempt: except_skip_masks_call_under_test -- the guarded call only asks the runtime for a CUDA device; nothing under test runs in the try
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no CUDA device")
    from mlframe.feature_selection.filters._family_maxt_null_v2_njit import xlogx_table
    from mlframe.feature_selection.filters._honest_null_device import _entropy, _pack_bits, _tie_flags
    from mlframe.feature_selection.filters._honest_null_k4 import get_kernel_k4
    from mlframe.feature_selection.filters._mdlp_honest_njit import _presort_columns

    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(n, kc))
    if ties:
        raw[:, ::3] = np.round(raw[:, ::3] * 15)
        raw[:, 1] = 2.0  # a constant column: every cut is a tie
    order = _presort_columns(raw)
    tie = _tie_flags(raw, order)
    y = (rng.random(n) < p1).astype(np.int8)
    yperm = np.stack([rng.permutation(y) for _ in range(n_perm)])
    m = int(y.sum())
    for b in range(0, n_perm, planted):
        score = raw[:, b % kc] * (0.15 + 0.05 * (b % 5)) + rng.normal(size=n)
        lab = np.zeros(n, dtype=np.int8)
        lab[np.argsort(-score)[:m]] = 1
        yperm[b] = lab
    counts = np.bincount(yperm[0].astype(np.int64), minlength=2)
    h_full = _entropy(counts, n)
    tab = cp.asarray(xlogx_table(n))
    yb = _pack_bits(yperm)
    g, c, i = cp.empty(n_perm * kc), cp.empty(n_perm * kc, dtype=cp.int32), cp.empty(n_perm * kc, dtype=cp.int32)
    get_kernel_k4(cp)(((n_perm * kc + 127) // 128,), (128,), (cp.asarray(order), cp.asarray(tie), cp.asarray(np.ascontiguousarray(yb.T).view(np.uint8)), tab, cp.asarray(counts.astype(np.int64)), np.int32(n), np.int32(n_perm), np.int32(kc), np.int32(60), np.float64(h_full), np.int32(yb.shape[1]), g, c, i))
    return cp, order, tie, yperm, h_full, tab, (cp.asnumpy(g), cp.asnumpy(c), cp.asnumpy(i))


@pytest.mark.parametrize(
    "n,kc,n_perm,p1,ties,planted",
    [(20000, 24, 120, 0.4, False, 7), (20011, 24, 120, 0.4, True, 7), (30011, 16, 90, 0.07, True, 5), (5003, 13, 70, 0.5, False, 6), (9999, 10, 60, 0.95, False, 4), (64000, 8, 50, 0.3, True, 3)],
)
def test_acceptance_equals_the_full_scan(n, kc, n_perm, p1, ties, planted):
    """The accept booleans are identical to the exact scan's, and the (gain, count, index) of every accepted pair, and the candidate counts of all pairs, are equal."""
    from mlframe.feature_selection.filters._honest_null_accept_bits import root_split_accept_gpu
    from mlframe.feature_selection.filters._honest_null_device import _accepted

    alpha = 0.05
    cp, order, tie, yperm, h_full, tab, (g_ref, c_ref, i_ref) = _setup(n, kc, n_perm, p1, ties, planted, seed=n + kc)
    g, c, i = cp.empty(n_perm * kc), cp.empty(n_perm * kc, dtype=cp.int32), cp.empty(n_perm * kc, dtype=cp.int32)
    assert root_split_accept_gpu(cp, order, tie, yperm, n, n_perm, kc, 60, alpha, h_full, tab, g, c, i)
    g, c, i = cp.asnumpy(g), cp.asnumpy(c), cp.asnumpy(i)

    def accepted(gain, ncand, idx):
        """The host acceptance rule on (permutations, columns) arrays."""
        return _accepted(gain.reshape(kc, n_perm).T.copy(), ncand.reshape(kc, n_perm).T.copy(), idx.reshape(kc, n_perm).T.copy(), n, 2, alpha)

    ref_ok, got_ok = accepted(g_ref, c_ref, i_ref), accepted(g, c, i)
    assert ref_ok.sum() > 0, "the planted signal must make some pairs accepted, else the comparison is empty"
    np.testing.assert_array_equal(ref_ok, got_ok)
    sel = np.flatnonzero(ref_ok.T.reshape(-1))
    np.testing.assert_array_equal(g[sel], g_ref[sel])
    np.testing.assert_array_equal(i[sel], i_ref[sel])
    np.testing.assert_array_equal(c, c_ref)


def test_declines_when_the_counts_differ_or_the_bitset_is_too_large():
    """Permutations with different numbers of ones, and a column too long for the shared bitset, are left to the per-step kernel."""
    from mlframe.feature_selection.filters._honest_null_accept_bits import accept_fits

    y = np.zeros((3, 1000), dtype=np.int8)
    y[:, :300] = 1
    assert accept_fits(1000, y)
    y[1, 5] = 0
    assert not accept_fits(1000, y)
    big = np.zeros((2, 10), dtype=np.int8)
    assert not accept_fits(10_000_000, big)


def test_precomputed_sequences_serve_rows_beyond_the_shared_budget():
    """At 250011 rows the shared bitset does not fit: the precomputed-sequence variant takes over and still accepts exactly what the full scan accepts."""
    from mlframe.feature_selection.filters._honest_null_accept_bits import accept_fits, root_split_accept_gpu
    from mlframe.feature_selection.filters._honest_null_device import _accepted

    n, kc, n_perm, alpha = 250011, 3, 24, 0.05
    cp, order, tie, yperm, h_full, tab, (g_ref, c_ref, i_ref) = _setup(n, kc, n_perm, 0.4, True, 5, seed=11)
    assert not accept_fits(n, yperm)
    g, c, i = cp.empty(n_perm * kc), cp.empty(n_perm * kc, dtype=cp.int32), cp.empty(n_perm * kc, dtype=cp.int32)
    assert root_split_accept_gpu(cp, order, tie, yperm, n, n_perm, kc, 60, alpha, h_full, tab, g, c, i)
    g, c, i = cp.asnumpy(g), cp.asnumpy(c), cp.asnumpy(i)

    def accepted(gain, ncand, idx):
        """The host acceptance rule on (permutations, columns) arrays."""
        return _accepted(gain.reshape(kc, n_perm).T.copy(), ncand.reshape(kc, n_perm).T.copy(), idx.reshape(kc, n_perm).T.copy(), n, 2, alpha)

    ref_ok, got_ok = accepted(g_ref, c_ref, i_ref), accepted(g, c, i)
    assert ref_ok.sum() > 0
    np.testing.assert_array_equal(ref_ok, got_ok)
    np.testing.assert_array_equal(c, c_ref)


@pytest.mark.parametrize("mode", ["global", "pre"])
def test_every_variant_equals_the_full_scan_at_a_shared_size(monkeypatch, mode):
    """The global-table and precomputed-sequence variants, forced at a size the shared one handles, accept what the full scan accepts (permutation chunking included: 140 permutations)."""
    from mlframe.feature_selection.filters._honest_null_accept_bits import root_split_accept_gpu
    from mlframe.feature_selection.filters._honest_null_device import _accepted

    monkeypatch.setenv("MLFRAME_HONEST_ACCEPT_MODE", mode)
    n, kc, n_perm, alpha = 20011, 5, 140, 0.05
    cp, order, tie, yperm, h_full, tab, (g_ref, c_ref, i_ref) = _setup(n, kc, n_perm, 0.4, True, 7, seed=3)
    g, c, i = cp.empty(n_perm * kc), cp.empty(n_perm * kc, dtype=cp.int32), cp.empty(n_perm * kc, dtype=cp.int32)
    assert root_split_accept_gpu(cp, order, tie, yperm, n, n_perm, kc, 60, alpha, h_full, tab, g, c, i)
    g, c, i = cp.asnumpy(g), cp.asnumpy(c), cp.asnumpy(i)

    def accepted(gain, ncand, idx):
        """The host acceptance rule on (permutations, columns) arrays."""
        return _accepted(gain.reshape(kc, n_perm).T.copy(), ncand.reshape(kc, n_perm).T.copy(), idx.reshape(kc, n_perm).T.copy(), n, 2, alpha)

    ref_ok, got_ok = accepted(g_ref, c_ref, i_ref), accepted(g, c, i)
    assert ref_ok.sum() > 0
    np.testing.assert_array_equal(ref_ok, got_ok)
    np.testing.assert_array_equal(c, c_ref)


@pytest.mark.parametrize("variant", ["noqueue", "tiny_queue"])
def test_queue_variant_equals_the_thread_serial_and_overflow_paths(variant, monkeypatch):
    """The default kernel (surviving words shared out over the warps of a block) gives the same (gain, count, index) as the thread-serial version and as a build whose queue holds two words (every pair overflows into the thread-serial path)."""
    import mlframe.feature_selection.filters._honest_null_accept_bits as A
    from mlframe.feature_selection.filters._raw_module_cache import RawModuleCache

    n, kc, n_perm = 30011, 12, 80
    cp, order, tie, yperm, h_full, tab, _ref = _setup(n, kc, n_perm, 0.4, True, 5, seed=3)

    def run():
        """One launch of whichever module is installed."""
        g, c, i = cp.empty(n_perm * kc), cp.empty(n_perm * kc, dtype=cp.int32), cp.empty(n_perm * kc, dtype=cp.int32)
        assert A.root_split_accept_gpu(cp, order, tie, yperm, n, n_perm, kc, 60, 0.05, h_full, tab, g, c, i)
        return cp.asnumpy(g), cp.asnumpy(c), cp.asnumpy(i)

    want = run()
    if variant == "noqueue":
        monkeypatch.setattr(A, "_MODULE", A._MODULE_NOQUEUE)
    else:
        monkeypatch.setattr(A, "_MODULE", RawModuleCache(A._SRC.replace("#define QCAP 512", "#define QCAP 2")))
    got = run()
    for w, g in zip(want, got):
        np.testing.assert_array_equal(g, w)


def _scan(cp, A, order, tie, yperm, n, kc, n_perm, h_full, tab):
    """``(gain, ncand, idx)`` of every (column, permutation) pair from whichever scan kernel the module is set to use."""
    g, c, i = cp.empty(n_perm * kc), cp.empty(n_perm * kc, dtype=cp.int32), cp.empty(n_perm * kc, dtype=cp.int32)
    assert A.root_split_accept_gpu(cp, order, tie, yperm, n, n_perm, kc, 60, 0.05, h_full, tab, g, c, i)
    return cp.asnumpy(g), cp.asnumpy(c), cp.asnumpy(i)


@pytest.mark.parametrize(
    "n,kc,n_perm,ties",
    [(20011, 9, 130, True), (5003, 6, 40, False), (97, 4, 8, False), (64001, 5, 70, True), (200003, 3, 36, False)],
)
def test_the_coalesced_scan_equals_the_reference_scan_on_every_pair(monkeypatch, n, kc, n_perm, ties):
    """The coalesced kernel and the reference thread-per-run kernel give the same gain, candidate count and index for EVERY pair (not only the accepted ones), for row counts that are and are not multiples of 32 and of a warp's segment."""
    import mlframe.feature_selection.filters._honest_null_accept_bits as A

    cp, order, tie, yperm, h_full, tab, _ref = _setup(n, kc, n_perm, 0.4, ties, 5, seed=n)
    monkeypatch.setenv("MLFRAME_HONEST_ACCEPT_PRE_SCAN", "block")
    want = _scan(cp, A, order, tie, yperm, n, kc, n_perm, h_full, tab)
    monkeypatch.setenv("MLFRAME_HONEST_ACCEPT_PRE_SCAN", "coalesced")
    got = _scan(cp, A, order, tie, yperm, n, kc, n_perm, h_full, tab)
    for w, g in zip(want, got):
        np.testing.assert_array_equal(w, g)


def test_the_coalesced_scan_with_a_queue_that_overflows_equals_the_reference(monkeypatch):
    """A build whose queue holds two words sends every surviving word through the in-thread fallback: the same outputs."""
    import mlframe.feature_selection.filters._honest_null_accept_bits as A
    from mlframe.feature_selection.filters._raw_module_cache import RawModuleCache

    n, kc, n_perm = 30011, 8, 60
    cp, order, tie, yperm, h_full, tab, _ref = _setup(n, kc, n_perm, 0.4, True, 5, seed=11)
    monkeypatch.setenv("MLFRAME_HONEST_ACCEPT_PRE_SCAN", "block")
    want = _scan(cp, A, order, tie, yperm, n, kc, n_perm, h_full, tab)
    monkeypatch.setenv("MLFRAME_HONEST_ACCEPT_PRE_SCAN", "coalesced")
    monkeypatch.setattr(A, "_MODULE_PRE_CO", RawModuleCache(A._SRC_PRE_CO.replace("#define QCAP 512", "#define QCAP 2")))
    got = _scan(cp, A, order, tie, yperm, n, kc, n_perm, h_full, tab)
    for w, g in zip(want, got):
        np.testing.assert_array_equal(w, g)


@pytest.mark.parametrize("n,nb", [(5003, 70), (32, 128), (33, 1), (64000, 128), (97, 32)])
def test_the_label_word_transpose_kernel_equals_the_cupy_chain(n, nb):
    """The bit-transpose kernel and the unpack / transposed copy / pack chain give the same ``(n, 4)`` words for row counts that are and are not multiples of 32 and for fewer than 128 permutations."""
    cp = pytest.importorskip("cupy")
    import mlframe.feature_selection.filters._honest_null_accept_bits as A

    rng = np.random.default_rng(n + nb)
    labels = (rng.random((nb, n)) < 0.37).astype(np.uint8)
    words = (n + 31) // 32
    padded = np.zeros((nb, words * 32), dtype=np.uint8)
    padded[:, :n] = labels
    yb = cp.asarray(np.ascontiguousarray(np.packbits(padded, axis=1, bitorder="little").view(np.uint32)))
    want = cp.asnumpy(A._transposed_label_bits(cp, yb, n, 4))
    got = cp.asnumpy(A._transposed_label_bits_kernel(cp, yb, n, 4))
    np.testing.assert_array_equal(got, want)


def test_tied_runs_lists_every_run_of_equal_sorted_rows():
    """``tied_runs`` gives each column's maximal runs of two or more equal sorted rows, as a direct walk of the tie flags does."""
    from mlframe.feature_selection.filters._honest_null_accept_bits import tied_runs

    rng = np.random.default_rng(2)
    tie = (rng.random((5, 300)) < 0.4).astype(np.uint8)
    tie[:, -1] = 0
    tie[3] = 0  # a column without ties
    tie[4, :] = 1
    tie[4, -1] = 0  # one run over the whole column
    ptr, start, length = tied_runs(tie)
    for j in range(tie.shape[0]):
        want, i = [], 0
        while i < tie.shape[1]:
            if tie[j, i]:
                s = i
                while tie[j, i]:
                    i += 1
                want.append((s, i - s + 1))
            i += 1
        got = list(zip(start[ptr[j] : ptr[j + 1]].tolist(), length[ptr[j] : ptr[j + 1]].tolist()))
        assert got == want


@pytest.mark.parametrize("n,kc,n_perm,p1,planted", [(20011, 24, 120, 0.4, 7), (30011, 16, 90, 0.07, 5), (64000, 8, 50, 0.3, 3)])
def test_weighted_ties_give_the_host_weighted_cell_verdicts(n, kc, n_perm, p1, planted):
    """``weighted_ties``: on columns with tied values the accept booleans are the host weighted-cell search's (``weighted_root_accepts``), which is what the honest null used to recompute for those
    columns in a second pass; the candidate counts are the weighted search's too."""
    from mlframe.feature_selection.filters._honest_null_accept_bits import root_split_accept_gpu
    from mlframe.feature_selection.filters._honest_null_device import _accepted
    from mlframe.feature_selection.filters._numba_utils_mdlp_weighted import weighted_root_accepts

    alpha = 0.05
    cp, order, tie, yperm, h_full, tab, _ = _setup(n, kc, n_perm, p1, True, planted, seed=n + kc)
    g, c, i = cp.empty(n_perm * kc), cp.empty(n_perm * kc, dtype=cp.int32), cp.empty(n_perm * kc, dtype=cp.int32)
    assert root_split_accept_gpu(cp, order, tie, yperm, n, n_perm, kc, 60, alpha, h_full, tab, g, c, i, weighted_ties=True)
    g, c, i = (cp.asnumpy(a).reshape(kc, n_perm).T.copy() for a in (g, c, i))
    got = _accepted(g, c, i, n, 2, alpha)
    tied = np.flatnonzero(np.asarray(tie).any(axis=1)).astype(np.int64)
    assert tied.size >= 3
    want = weighted_root_accepts(np.ascontiguousarray(order), np.ascontiguousarray(tie), np.ascontiguousarray(yperm), tied, 2, 60, alpha, 0, 0.0)
    np.testing.assert_array_equal(got[:, tied], want)
    assert want.any(), "no tied pair is accepted; the comparison lost its subject"
    g, c, i = cp.empty(n_perm * kc), cp.empty(n_perm * kc, dtype=cp.int32), cp.empty(n_perm * kc, dtype=cp.int32)
    assert root_split_accept_gpu(cp, order, tie, yperm, n, n_perm, kc, 60, alpha, h_full, tab, g, c, i)
    plain = _accepted(*(cp.asnumpy(a).reshape(kc, n_perm).T.copy() for a in (g, c, i)), n, 2, alpha)
    assert (plain[:, tied] != want).any(), "the plain scan already gives the weighted verdicts here; the run sort is not exercised"


def test_weighted_ties_change_nothing_on_columns_without_ties():
    """Without a tied value the run sort has nothing to do: the outputs equal the plain scan's."""
    from mlframe.feature_selection.filters._honest_null_accept_bits import root_split_accept_gpu

    n, kc, n_perm = 20000, 12, 80
    cp, order, tie, yperm, h_full, tab, _ = _setup(n, kc, n_perm, 0.4, False, 5, seed=4)
    assert not np.asarray(tie).any()
    outs = []
    for weighted in (False, True):
        g, c, i = cp.empty(n_perm * kc), cp.empty(n_perm * kc, dtype=cp.int32), cp.empty(n_perm * kc, dtype=cp.int32)
        assert root_split_accept_gpu(cp, order, tie, yperm, n, n_perm, kc, 60, 0.05, h_full, tab, g, c, i, weighted_ties=weighted)
        outs.append([cp.asnumpy(a) for a in (g, c, i)])
    for a, b in zip(*outs):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(
    "n,kc,n_perm,p1,ties,qcap",
    [(20011, 12, 130, 0.4, True, 512), (64001, 6, 70, 0.3, True, 512), (5003, 8, 40, 0.07, False, 512), (200003, 3, 36, 0.5, False, 512), (30011, 8, 60, 0.4, True, 2)],
)
def test_the_cut_bar_scan_keeps_every_verdict_of_the_exact_coalesced_scan(monkeypatch, n, kc, n_perm, p1, ties, qcap):
    """The default scan (the word bound against a single-precision bar, a per-cut bar before the double gain) gives the coalesced kernel's verdicts, the candidate count of every pair, and
    the gain and index of every accepted pair, while it drops cuts the coalesced kernel scans (a rejected pair loses its below-bar winner): the bars ran. A queue of two words sends the
    surviving words through the in-thread overflow path, which has its own per-cut bar."""
    import mlframe.feature_selection.filters._honest_null_accept_bits as A
    from mlframe.feature_selection.filters._honest_null_device import _accepted
    from mlframe.feature_selection.filters._raw_module_cache import RawModuleCache

    cp, order, tie, yperm, h_full, tab, _ref = _setup(n, kc, n_perm, p1, ties, 5, seed=n + 1)
    if qcap != 512:
        src = A._SRC_PRE_CO.replace("#define QCAP 512", f"#define QCAP {qcap}")
        monkeypatch.setattr(A, "_MODULE_PRE_CO", RawModuleCache(src))
        monkeypatch.setattr(A, "_MODULE_PRE_CF", RawModuleCache("#define ACCEPT_CUT_BAR 1\n" + src))
    monkeypatch.setenv("MLFRAME_HONEST_ACCEPT_PRE_SCAN", "coalesced")
    want = _scan(cp, A, order, tie, yperm, n, kc, n_perm, h_full, tab)
    monkeypatch.delenv("MLFRAME_HONEST_ACCEPT_PRE_SCAN")
    assert A.pre_scan_mode() == "cutbar"
    got = _scan(cp, A, order, tie, yperm, n, kc, n_perm, h_full, tab)

    def accepted(gain, ncand, idx):
        """The host acceptance rule on (permutations, columns) arrays."""
        return _accepted(gain.reshape(kc, n_perm).T.copy(), ncand.reshape(kc, n_perm).T.copy(), idx.reshape(kc, n_perm).T.copy(), n, 2, 0.05)

    want_ok, got_ok = accepted(*want), accepted(*got)
    assert want_ok.any(), "the planted signal must make some pairs accepted, else the comparison is empty"
    np.testing.assert_array_equal(got_ok, want_ok)
    np.testing.assert_array_equal(got[1], want[1])
    sel = np.flatnonzero(want_ok.T.reshape(-1))
    np.testing.assert_array_equal(got[0][sel], want[0][sel])
    np.testing.assert_array_equal(got[2][sel], want[2][sel])
    assert ((got[2] < 0) & (want[2] >= 0)).any(), "no rejected pair lost a scanned cut: the cut bar did not run"


def test_the_scan_mode_defaults_to_the_cut_bar_kernel(monkeypatch):
    """``MLFRAME_HONEST_ACCEPT_PRE_SCAN`` unset or unknown selects the cut-bar build; ``coalesced`` and ``block`` keep the exact kernels."""
    import mlframe.feature_selection.filters._honest_null_accept_bits as A

    for value, want in (("", "cutbar"), ("bogus", "cutbar"), ("coalesced", "coalesced"), ("BLOCK", "block")):
        monkeypatch.setenv("MLFRAME_HONEST_ACCEPT_PRE_SCAN", value)
        assert A.pre_scan_mode() == want
