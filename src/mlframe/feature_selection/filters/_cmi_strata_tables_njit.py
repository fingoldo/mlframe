"""Within-stratum permutation null of the stratified CMI drawn as contingency tables, without touching the rows.

``_cmi_strata_njit`` draws a null value by shuffling x inside every stratum of ``s`` (``(n_perm, n)`` source positions) and counting an ``(strata, x levels, y levels)`` table from the
shuffled rows: two passes over the n rows with random gathers per permutation. But the statistic reads only the table, and the table of ``x`` permuted uniformly inside a stratum, with ``y`` fixed,
is a random contingency table with the stratum's own margins (the x level counts and the y level counts of that stratum) drawn from the multivariate hypergeometric distribution: the same
distribution the shuffles sample. Here each stratum's table is drawn directly, row of the table by row, with one hypergeometric draw per cell (an inversion started from the mode, so a few
dozen steps), then the same ``_cmi_from_counts`` reads the CMI. A permutation costs O(strata x x-levels x y-levels) instead of O(n), and the margins are counted once for all permutations.

The draw of permutation ``p`` is a function of ``seed + p`` alone (its own xorshift stream), so any chunking of the null is the same data and the result does not depend on the thread schedule. The
values are NOT the numbers the shuffle path draws (another random stream) but the same null distribution; ``MLFRAME_TRIPLET_NULL_SHUFFLE=1`` keeps the shuffle path.
"""

from __future__ import annotations

import math

import numpy as np
from numba import config as _nb_config
from numba import njit, prange

from ._numba_utils_shuffle import next_state, seed_state


@njit(cache=True, nogil=True)
def _uniform(x):
    """``(u, next_state)``: a uniform in [0, 1) from the 64-bit xorshift state (the multiply-shift output of ``bounded``, 53 bits)."""
    x = next_state(x)
    r = (x * np.uint64(2685821657736338717)) >> np.uint64(11)
    return float(r) * (1.0 / 9007199254740992.0), x


@njit(cache=True, nogil=True)
def _hypergeom(x, good, bad, draws, lf):
    """``(k, next_state)``: one draw of the number of ``good`` items among ``draws`` drawn without replacement from ``good + bad``, by inversion from the mode.

    ``lf`` is the table of log factorials. The probability mass is enumerated mode first, then alternately one step up and one step down; the draw is the first value at which the running mass
    passes the uniform, which samples the exact distribution for any fixed enumeration order."""
    total = good + bad
    lo = max(0, draws - bad)
    hi = min(draws, good)
    if lo >= hi:
        return lo, x
    u, x = _uniform(x)
    mode = ((draws + 1) * (good + 1)) // (total + 2)
    mode = min(max(mode, lo), hi)
    logp = lf[good] - lf[mode] - lf[good - mode] + lf[bad] - lf[draws - mode] - lf[bad - draws + mode] - (lf[total] - lf[draws] - lf[total - draws])
    pm = math.exp(logp)
    cum = pm
    if u < cum:
        return mode, x
    up = mode
    down = mode
    pu = pm
    pd = pm
    while up < hi or down > lo:
        if up < hi:
            pu = pu * (good - up) * (draws - up) / ((up + 1) * (bad - draws + up + 1))
            up += 1
            cum += pu
            if u < cum:
                return up, x
        if down > lo:
            pd = pd * down * (bad - draws + down) / ((good - down + 1) * (draws - down + 1))
            down -= 1
            cum += pd
            if u < cum:
                return down, x
    return up, x


@njit(cache=True, nogil=True)
def _draw_table(x, row_m, col_m, lf, out, rem):
    """Fill ``out`` (x levels, y levels) with a random contingency table of margins ``row_m`` (x level counts) and ``col_m`` (y level counts) of one stratum; returns the next state."""
    n_x = row_m.shape[0]
    n_y = col_m.shape[0]
    for j in range(n_y):
        rem[j] = col_m[j]  # the scratch ``rem`` holds the y margins still to place (an allocation per stratum and permutation otherwise)
    for i in range(n_x - 1):
        draws = row_m[i]
        pop = 0
        for j in range(n_y):
            pop += rem[j]
        for j in range(n_y - 1):
            good = rem[j]
            k, x = _hypergeom(x, good, pop - good, draws, lf)
            out[i, j] = k
            draws -= k
            rem[j] -= k
            pop -= good
        out[i, n_y - 1] = draws
        rem[n_y - 1] -= draws
    for j in range(n_y):
        out[n_x - 1, j] = rem[j]
    return x


@njit(cache=True, nogil=True)
def _stratum_margins(x_codes, y_codes, s_codes, n_s, n_x, n_y):
    """``(row_m, col_m)``: per stratum the x level counts ``(n_s, n_x)`` and the y level counts ``(n_s, n_y)``."""
    row_m = np.zeros((n_s, n_x), dtype=np.int64)
    col_m = np.zeros((n_s, n_y), dtype=np.int64)
    for i in range(x_codes.shape[0]):
        row_m[s_codes[i], x_codes[i]] += 1
        col_m[s_codes[i], y_codes[i]] += 1
    return row_m, col_m


@njit(cache=True, nogil=True)
def _table_terms(tab: np.ndarray, m: int, px: np.ndarray, py: np.ndarray) -> tuple:
    """``(mi, bias)`` of one stratum's ``(x levels, y levels)`` table of ``m`` rows: the plug-in MI in nats (the arithmetic of ``_cmi_from_counts`` for one stratum, same loop order) and the occupied-cell
    count ``k_xyz - k_xz - k_yz + k_z`` of the Miller-Madow bias (the plug-in is high by this over ``2 n``)."""
    n_x, n_y = tab.shape
    for a in range(n_x):
        px[a] = 0
    for b in range(n_y):
        py[b] = 0
    k_xyz = 0
    for a in range(n_x):
        for b in range(n_y):
            c = tab[a, b]
            px[a] += c
            py[b] += c
            if c > 0:
                k_xyz += 1
    mi = 0.0
    k_xz = 0
    for a in range(n_x):
        if px[a] == 0:
            continue
        k_xz += 1
        for b in range(n_y):
            c = tab[a, b]
            if c == 0:
                continue
            mi += (c / m) * math.log((c * m) / (px[a] * py[b]))
    k_yz = 0
    for b in range(n_y):
        if py[b] > 0:
            k_yz += 1
    return mi, k_xyz - k_xz - k_yz + 1


@njit(cache=True, parallel=True, nogil=True)
def _null_njit(row_m, col_m, n, n_perm, seed, min_rows, lf, debias):
    """The stratified CMI of ``n_perm`` random within-stratum permutation tables (permutation ``p`` seeded ``seed + p``); with ``debias`` the Miller-Madow corrected CMI clamped at zero.

    A stratum's contribution is added right after its table is drawn (the plug-in sum in stratum order, as ``_cmi_from_counts`` adds them), so no ``(strata, x, y)`` array exists.
    """
    n_s, n_x = row_m.shape
    n_y = col_m.shape[1]
    out = np.zeros(n_perm, dtype=np.float64)  # Intentional float64: statistic vector (null values), exact permutation ties
    for p in prange(n_perm):
        x = seed_state(seed + p)
        tab = np.zeros((n_x, n_y), dtype=np.int64)
        px = np.zeros(n_x, dtype=np.int64)
        py = np.zeros(n_y, dtype=np.int64)
        rem = np.zeros(n_y, dtype=np.int64)
        total = 0.0
        bias = 0
        for sv in range(n_s):
            tab[:, :] = 0
            m = 0
            for a in range(n_x):
                m += row_m[sv, a]
            if m == 0:
                continue
            x = _draw_table(x, row_m[sv], col_m[sv], lf, tab, rem)
            mi, k_terms = _table_terms(tab, m, px, py)
            bias += k_terms
            if m >= min_rows and mi > 0.0:
                total += (m / n) * mi
        if debias:
            total = max(total - bias / (2.0 * n), 0.0)
        out[p] = total
    return out


_U64_C1 = np.uint64(0x9E3779B97F4A7C15)
_U64_C2 = np.uint64(0xBF58476D1CE4E5B9)
_U64_C3 = np.uint64(0x94D049BB133111EB)
_U64_MUL = np.uint64(2685821657736338717)
_U64_INV = 1.0 / 9007199254740992.0


def _seed_states_numpy(seeds: np.ndarray) -> np.ndarray:
    """``seed_state`` for every entry of ``seeds`` (uint64): the splitmix64 finaliser, zero mapped to one, lane by lane."""
    with np.errstate(over="ignore"):
        z = seeds + _U64_C1
        z = (z ^ (z >> np.uint64(30))) * _U64_C2
        z = (z ^ (z >> np.uint64(27))) * _U64_C3
        x = z ^ (z >> np.uint64(31))
    x[x == np.uint64(0)] = np.uint64(1)
    return x


def _xorshift_numpy(x: np.ndarray) -> np.ndarray:
    """``next_state`` (one xorshift64 step) for every lane."""
    x = x ^ (x >> np.uint64(12))
    x = x ^ (x << np.uint64(25))
    x = x ^ (x >> np.uint64(27))
    return x


def _uniform_numpy(x: np.ndarray) -> tuple:
    """``_uniform`` for every lane: ``(u, next_state)``."""
    with np.errstate(over="ignore"):
        x = _xorshift_numpy(x)
        r = (x * _U64_MUL) >> np.uint64(11)
    # Intentional float64: MI and null accumulators in double, as the kernels this twin mirrors
    return r.astype(np.float64) * _U64_INV, x


def _hypergeom_numpy(x: np.ndarray, good: np.ndarray, bad: np.ndarray, draws: np.ndarray, lf: np.ndarray) -> tuple:
    """``_hypergeom`` for every lane (``good``, ``bad``, ``draws`` int64 arrays): ``(k, next_state)``.

    Lanes with ``lo >= hi`` return ``lo`` without consuming a uniform, as the scalar kernel does; the mode-first enumeration
    runs per lane with masks, each lane performing exactly the scalar sequence of updates."""
    total = good + bad
    lo = np.maximum(0, draws - bad)
    hi = np.minimum(draws, good)
    res = lo.copy()
    x = x.copy()
    need = np.nonzero(lo < hi)[0]
    if need.size == 0:
        return res, x
    g, b, d, lo_s, hi_s, tot = good[need], bad[need], draws[need], lo[need], hi[need], total[need]
    u, xs = _uniform_numpy(x[need])
    x[need] = xs
    mode = ((d + 1) * (g + 1)) // (tot + 2)
    mode = np.minimum(np.maximum(mode, lo_s), hi_s)
    logp = lf[g] - lf[mode] - lf[g - mode] + lf[b] - lf[d - mode] - lf[b - d + mode] - (lf[tot] - lf[d] - lf[tot - d])
    pm = np.exp(logp)
    cum = pm.copy()
    done = u < cum
    out = mode.copy()
    up = mode.copy()
    down = mode.copy()
    pu = pm.copy()
    pd = pm.copy()
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        while True:
            live = ~done
            if not np.any(live & ((up < hi_s) | (down > lo_s))):
                break
            m_up = live & (up < hi_s)
            pu_new = pu * (g - up) * (d - up) / ((up + 1) * (b - d + up + 1))
            pu = np.where(m_up, pu_new, pu)
            up = up + m_up
            cum = cum + np.where(m_up, pu, 0.0)
            hit = m_up & (u < cum)
            out[hit] = up[hit]
            done = done | hit
            m_dn = (~done) & (down > lo_s)
            pd_new = pd * down * (b - d + down) / ((g - down + 1) * (d - down + 1))
            pd = np.where(m_dn, pd_new, pd)
            down = down - m_dn
            cum = cum + np.where(m_dn, pd, 0.0)
            hit = m_dn & (u < cum)
            out[hit] = down[hit]
            done = done | hit
    out[~done] = up[~done]
    res[need] = out
    return res, x


def _draw_table_numpy(x: np.ndarray, row_m: np.ndarray, col_m: np.ndarray, lf: np.ndarray) -> tuple:
    """``_draw_table`` for every lane: ``(next_state, tables)`` with ``tables`` of shape ``(lanes, x levels, y levels)``."""
    n_lanes = x.shape[0]
    n_x = row_m.shape[0]
    n_y = col_m.shape[0]
    rem = np.broadcast_to(col_m.astype(np.int64), (n_lanes, n_y)).copy()
    out = np.zeros((n_lanes, n_x, n_y), dtype=np.int64)
    for i in range(n_x - 1):
        draws = np.full(n_lanes, int(row_m[i]), dtype=np.int64)
        pop = rem.sum(axis=1)
        for j in range(n_y - 1):
            good = rem[:, j].copy()
            k, x = _hypergeom_numpy(x, good, pop - good, draws, lf)
            out[:, i, j] = k
            draws = draws - k
            rem[:, j] -= k
            pop = pop - good
        out[:, i, n_y - 1] = draws
        rem[:, n_y - 1] -= draws
    out[:, n_x - 1, :] = rem
    return x, out


def _table_terms_numpy(tab: np.ndarray, m: int) -> tuple:
    """``_table_terms`` for every lane: ``(mi, bias)`` arrays, the MI summed over x levels then y levels as the scalar loop does."""
    px = tab.sum(axis=2)
    py = tab.sum(axis=1)
    k_xyz = (tab > 0).sum(axis=(1, 2))
    # Intentional float64: MI and null accumulators in double, as the kernels this twin mirrors
    mi = np.zeros(tab.shape[0], dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        for a in range(tab.shape[1]):
            for b in range(tab.shape[2]):
                c = tab[:, a, b]
                pos = c > 0
                denom = px[:, a] * py[:, b]
                ratio = np.where(pos, (c * m) / np.where(pos, denom, 1), 1.0)
                term = (c / m) * np.log(ratio)
                mi = mi + np.where(pos, term, 0.0)
    k_xz = (px > 0).sum(axis=1)
    k_yz = (py > 0).sum(axis=1)
    return mi, k_xyz - k_xz - k_yz + 1


def _null_numpy(row_m: np.ndarray, col_m: np.ndarray, n: int, n_perm: int, seed: int, min_rows: int, lf: np.ndarray, debias: bool) -> np.ndarray:
    """Numpy twin of ``_null_njit``: the same null values, all permutations advanced together as lanes (one xorshift state each)."""
    n_s = row_m.shape[0]
    x = _seed_states_numpy(np.arange(n_perm, dtype=np.uint64) + np.uint64(seed))
    # Intentional float64: MI and null accumulators in double, as the kernels this twin mirrors
    total = np.zeros(n_perm, dtype=np.float64)
    bias = np.zeros(n_perm, dtype=np.int64)
    for sv in range(n_s):
        m = int(row_m[sv].sum())
        if m == 0:
            continue
        x, tab = _draw_table_numpy(x, row_m[sv], col_m[sv], lf)
        mi, k_terms = _table_terms_numpy(tab, m)
        bias = bias + k_terms
        if m >= min_rows:
            total = total + np.where(mi > 0.0, (m / n) * mi, 0.0)
    if debias:
        total = np.maximum(total - bias / (2.0 * n), 0.0)
    return total


def _log_factorials(n: int) -> np.ndarray:
    """``log(k!)`` for ``k = 0 .. n``."""
    lf = np.zeros(n + 1, dtype=np.float64)  # Intentional float64: log-factorial table, exact to the last bits
    np.cumsum(np.log(np.arange(1, n + 1, dtype=np.float64)), out=lf[1:])  # Intentional float64: log-factorial table
    return lf


def _left_compact(margins: np.ndarray) -> np.ndarray:
    """The occupied levels of each row of ``margins`` moved to the front in their own order, the zeros after them, the columns cut to the largest occupied count.

    A level with a zero margin draws no random number and adds nothing to a table, a MI or a bias term, and the arithmetic over the levels runs in level order, which this keeps: the null values
    are bit for bit those of the full-width margins, at the cost of the occupied levels only (a stratum of a few rows has two or three)."""
    if margins.shape[0] == 0:
        return np.ascontiguousarray(margins[:, :1])
    order = np.argsort(margins == 0, axis=1, kind="stable")
    packed = np.take_along_axis(margins, order, axis=1)
    width = max(1, int((margins > 0).sum(axis=1).max()))
    return np.ascontiguousarray(packed[:, :width])


class StratifiedNull:
    """The margins of ``(x, y, s)`` (dense non-negative codes) and the log-factorial table, built once (``debias``: the Miller-Madow corrected CMI of the device scorers instead of the plug-in); :meth:`chunk` draws permutations ``first .. first + count - 1`` of the null seeded by ``seed``."""

    def __init__(self, x_codes: np.ndarray, y_codes: np.ndarray, s_codes: np.ndarray, min_rows: int, debias: bool = False) -> None:
        self.n = int(x_codes.shape[0])
        self.min_rows = int(min_rows)
        self.debias = bool(debias)
        from ._cmi_strata_tables_njit_ktc import stratum_margins_auto

        row_m, col_m = stratum_margins_auto(x_codes, y_codes, s_codes, int(s_codes.max()) + 1, int(x_codes.max()) + 1, int(y_codes.max()) + 1)
        # A stratum with at most one occupied x level or at most one occupied y level has the same table in every permutation, and a table with one occupied margin level has zero MI and
        # zero Miller-Madow term, so it adds nothing to any null value and draws no random number: only the strata with two or more occupied levels on both axes are kept (near-continuous
        # supports are mostly singletons). The null values are bit for bit those of the full table.
        active = ((row_m > 0).sum(axis=1) >= 2) & ((col_m > 0).sum(axis=1) >= 2)
        self.row_m, self.col_m = _left_compact(row_m[active]), _left_compact(col_m[active])
        self.n_active = int(active.sum())
        self.lf = _log_factorials(self.n)

    def chunk(self, first: int, count: int, seed: int) -> np.ndarray:
        """The stratified CMI of permutations ``first .. first + count - 1`` (seeded ``seed + p``)."""
        if _nb_config.DISABLE_JIT:
            # Without JIT the njit kernel runs as plain Python (minutes per call); the numpy twin draws the same values, bit for bit.
            return _null_numpy(self.row_m, self.col_m, self.n, int(count), int(seed) + int(first), self.min_rows, self.lf, self.debias)
        from mlframe._numba_parallel_guard import parallel_kernel_entry

        with parallel_kernel_entry():
            out: np.ndarray = _null_njit(self.row_m, self.col_m, self.n, int(count), int(seed) + int(first), self.min_rows, self.lf, self.debias)
        return out


__all__ = ["StratifiedNull"]
