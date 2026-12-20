"""Host<->device transfers of one MRMR fit, counted by direction and by the calling site.

Usage: ``fit_transfers.py ROWS COLS [all|default]`` (the fit is ``rss_scale_fit.py``'s, so the frame, target and flags are the same). The transfer entry points of cupy (``asarray``, ``array``,
``asnumpy``, ``ndarray.get`` / ``set``, the scalar reads ``item`` / ``float`` / ``int`` / ``bool``) and of numba.cuda (``to_device``, ``copy_to_host``) are wrapped, and each call is filed under the
first frame outside cupy / numpy / numba, as ``module:function:line``. At the end it prints ``TRANSFER_TOTAL`` per direction and the 60 sites that moved the most bytes, and prints ``GPU_UTIL`` (the mean utilisation of the card over the fit, sampled by NVML every 0.2 s) and writes
``<prefix>.transfers.json`` (``direction|site -> [calls, bytes, seconds in the call]``). ``MLFRAME_PROFILE_DIR`` (see ``_paths``) says where the prefix lives; ``BENCH_LEDGER`` set by the caller wins.

The counts are of the Python-level calls: a copy made inside a compiled library (cuBLAS, a thrust call) does not appear, and ``nvprof --print-gpu-trace`` is the check for those.
"""

from __future__ import annotations

import collections
import json
import os
import runpy
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cupy as cp
import numpy as np

from mlframe.feature_selection._benchmarks.profiling._paths import OUT_DIR

rows, cols, mode = sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "all"
lock = threading.Lock()
acc: "dict[tuple, list]" = collections.defaultdict(lambda: [0, 0, 0.0])  # (dir, site) -> [calls, bytes, seconds the calling threads spent inside the transfer call]
SKIP = ("cupy", "numpy", "numba", "threading", "concurrent", "contextlib", "_fe_gpu_vram")
# modules that only forward a transfer for their caller: the site is the first frame beyond them (``FIT_TRANSFERS_FORWARD=mod1,mod2`` adds more, to see who calls a shared uploader)
FORWARDERS = ("_lazy_host_codes", "_fe_resident_operands", "_ktc_entry", *[m for m in os.environ.get("FIT_TRANSFERS_FORWARD", "").split(",") if m])
_SELF = os.path.abspath(__file__)

def site() -> str:
    """``module:function:line`` of the first caller outside cupy / numpy / numba (two frames up is the wrapper's caller)."""
    f: Any = sys._getframe(2)
    while f is not None:
        fn = f.f_globals.get("__name__", "")
        if not fn.startswith(SKIP) and fn.rsplit(".", 1)[-1] not in FORWARDERS and "site-packages" not in f.f_code.co_filename and os.path.abspath(f.f_code.co_filename) != _SELF:
            return "%s:%s:%d" % (fn.replace("mlframe.feature_selection.", ""), f.f_code.co_name, f.f_lineno)
        f = f.f_back
    return "?"

def rec(d: str, nb: int) -> list:
    """Add one transfer of ``nb`` bytes in direction ``d`` to its calling site's tally; returns the tally so the caller can add the seconds the call took."""
    s = site()
    with lock:
        a = acc[(d, s)]; a[0] += 1; a[1] += int(nb)
    return a


def add_seconds(a: list, t_start: float) -> None:
    """Add the time since ``t_start`` to tally ``a`` (a device-to-host call also waits for the kernels queued before it, so its seconds include compute)."""
    with lock:
        a[2] += time.perf_counter() - t_start

BIG_H2D_BYTES = 8 << 20
big_uploads: "dict[int, list]" = collections.defaultdict(list)  # content hash of a host array of at least BIG_H2D_BYTES -> [(site, bytes), ...] of every upload of it
_xxhash: Any
try:
    import xxhash as _xxhash_module

    _xxhash = _xxhash_module
except ImportError:  # the repeat report is optional
    _xxhash = None


def note_big(obj: Any) -> None:
    """Remember which site uploaded the host array ``obj`` when it is large, keyed by its content, so the report can show what crossed the bus more than once."""
    if _xxhash is None or obj.nbytes < BIG_H2D_BYTES or not obj.flags["C_CONTIGUOUS"]:
        return
    digest = _xxhash.xxh3_64_intdigest(obj)
    with lock:
        big_uploads[digest].append((site(), int(obj.nbytes)))


nest = threading.local()
def wrap_h2d(orig, name):
    """Wrap a host-to-device constructor (``name`` is the cupy function) so a numpy argument is counted, once per nested call."""

    def w(obj, *a, **k):
        """Count a numpy ``obj`` as H2D, then delegate."""
        tally = rec("H2D", obj.nbytes) if isinstance(obj, np.ndarray) and not getattr(nest, "x", False) else None
        if tally is not None:
            note_big(obj)
        nest.x = True
        t_start = time.perf_counter()
        try: return orig(obj, *a, **k)
        finally:
            nest.x = False
            if tally is not None:
                cp.cuda.runtime.deviceSynchronize()  # the copy may be queued behind earlier device work; stop the timer when it is done
                add_seconds(tally, t_start)
    return w
cp.asarray = wrap_h2d(cp.asarray, "asarray")
cp.array = wrap_h2d(cp.array, "array")
_oa = cp.asnumpy
def asnumpy(obj, *a, **k):
    """Count ``obj`` as D2H unless a wrapped call already did, then delegate."""
    tally = rec("D2H", getattr(obj, "nbytes", 0)) if not getattr(nest, "x", False) else None
    nest.x = True
    t_start = time.perf_counter()
    try: return _oa(obj, *a, **k)
    finally:
        nest.x = False
        if tally is not None: add_seconds(tally, t_start)
cp.asnumpy = asnumpy
_og = cp.ndarray.get
def get(self, *a, **k):
    """Count ``self`` as D2H unless a wrapped call already did, then delegate."""
    tally = rec("D2H", self.nbytes) if not getattr(nest, "x", False) else None
    nest.x = True
    t_start = time.perf_counter()
    try: return _og(self, *a, **k)
    finally:
        nest.x = False
        if tally is not None: add_seconds(tally, t_start)
cp.ndarray.get = get
_os = cp.ndarray.set
def sset(self, arr, *a, **k):
    """Count ``arr`` as H2D, then delegate to ``ndarray.set``."""
    tally = rec("H2D", getattr(arr, "nbytes", 0))
    t_start = time.perf_counter()
    try: return _os(self, arr, *a, **k)
    finally: add_seconds(tally, t_start)
cp.ndarray.set = sset
for nm in ("item", "__float__", "__int__", "__bool__"):
    o = getattr(cp.ndarray, nm)
    def mk(o):
        """Wrapper of one scalar-read method."""

        def w(self, *a, **k):
            """Count one scalar read, then delegate."""
            if not getattr(nest, "x", False): rec("D2H_scalar", self.dtype.itemsize)
            return o(self, *a, **k)
        return w
    setattr(cp.ndarray, nm, mk(o))
try:
    from numba import cuda as nc
    _td = nc.to_device
    def to_device(obj, *a, **k):
        """Count a numpy ``obj`` as H2D, then delegate."""
        if isinstance(obj, np.ndarray): rec("H2D", obj.nbytes)
        return _td(obj, *a, **k)
    nc.to_device = to_device
    from numba.cuda.cudadrv import devicearray as da
    _cth = da.DeviceNDArray.copy_to_host
    def cth(self, *a, **k):
        """Count ``self`` as D2H, then delegate."""
        rec("D2H", self.nbytes); return _cth(self, *a, **k)
    da.DeviceNDArray.copy_to_host = cth
except Exception as e:
    print("numba patch failed", e)

# Device launches by calling site: the cupy functions that fill a new array (a memset) and the ndarray methods that run a kernel, counted per ``module:function:line``. Not every launch of cupy goes
# through these (indexing, operators and the numba kernels are not counted), so the table ranks the known loops; ``nvprof --print-gpu-summary`` has the exact totals.
launches: "dict[str, int]" = collections.defaultdict(int)
# Depth of wrapped calls on this thread: cupy's own implementations call other wrapped entry points (``copy`` calls ``astype``, ``stack`` calls ``concatenate``), and the site of the inner
# call is the same caller line, so only the outermost call of a nest is counted.
_nest = threading.local()


def _count_launch(kind: str) -> None:
    """Add one launch of ``kind`` to the calling site's tally."""
    s = site()
    with lock:
        launches["%s|%s" % (kind, s)] += 1


def _outermost(count: bool, kind: str, call: Any) -> Any:
    """Run ``call()``, counting it as one launch of ``kind`` when ``count`` and no wrapped call encloses it on this thread."""
    depth = getattr(_nest, "depth", 0)
    if count and depth == 0:
        _count_launch(kind)
    _nest.depth = depth + 1
    try:
        return call()
    finally:
        _nest.depth = depth


def _wrap_launch_fn(mod: Any, name: str) -> None:
    """Wrap the function ``name`` of ``mod`` so each call is counted as one launch."""
    orig = getattr(mod, name)

    def w(*a, **k):
        """Count one launch, then delegate."""
        return _outermost(True, name, lambda: orig(*a, **k))

    setattr(mod, name, w)


def _wrap_launch_method(name: str) -> None:
    """Wrap the ndarray method ``name`` so each call is counted as one launch."""
    orig = getattr(cp.ndarray, name)

    def w(self, *a, **k):
        """Count one launch (an ``astype`` that returns its input, ``copy=False`` with the same dtype, launches nothing and is not counted), then delegate."""
        noop = name == "astype" and (k.get("copy") is False or (len(a) > 1 and a[1] is False)) and np.dtype(a[0] if a else k.get("dtype")) == self.dtype
        return _outermost(not noop, "ndarray." + name, lambda: orig(self, *a, **k))

    try:
        setattr(cp.ndarray, name, w)
    except (TypeError, AttributeError):
        pass


for _fn in ("zeros", "ones", "full", "zeros_like", "ones_like", "full_like", "take", "cumsum", "argsort", "sort", "where", "concatenate", "stack", "bincount"):
    if hasattr(cp, _fn):
        _wrap_launch_fn(cp, _fn)
for _m in ("sum", "max", "min", "any", "all", "argmax", "argmin", "astype", "copy", "fill", "cumsum", "take", "mean", "nonzero"):
    if hasattr(cp.ndarray, _m):
        _wrap_launch_method(_m)

prefix = os.environ.get("BENCH_LEDGER") or str(OUT_DIR / f"transfers_{rows}x{cols}_{mode}")
os.environ["BENCH_LEDGER"] = prefix
os.environ.setdefault("RSS_MIN_AVAILABLE_GB", "0.6")
sys.argv = ["rss_scale_fit.py", rows, cols, mode]


#: NVML reads that failed and were skipped by the utilisation sampler (reported with GPU_UTIL)
failed_reads = [0]


def sample_gpu_utilization(stop: threading.Event, out: list, interval: float = 0.2) -> None:
    """Append ``(seconds since start, GPU utilisation %)`` of device 0 to ``out`` every ``interval`` seconds until ``stop`` is set (NVML; the sampler reads a counter, it launches nothing on the card)."""
    import pynvml

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    t_start = time.perf_counter()
    while not stop.wait(interval):
        try:
            out.append((time.perf_counter() - t_start, int(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)))
        except pynvml.NVMLError:  # an occasional failed read (NVML_ERROR_UNKNOWN after a driver restart) skips that sample instead of ending the sampling
            failed_reads[0] += 1


def report_gpu_utilization(samples: list, wall: float) -> None:
    """Print ``GPU_UTIL``: the mean share of time a kernel was running (NVML's own window), the quartiles, the share of samples under 10 % and the longest idle run, over the whole fit including its data build."""
    if not samples:
        print("GPU_UTIL no samples")
        return
    u = np.array([v for _, v in samples], dtype=np.float32)
    idle = u < 10.0
    longest = run = 0
    for flag in idle:
        run = run + 1 if flag else 0
        longest = max(longest, run)
    step = wall / max(1, len(u))
    print(
        "GPU_UTIL mean=%.1f%% p25=%.0f p50=%.0f p75=%.0f idle_share(<10%%)=%.1f%% longest_idle=%.1fs samples=%d failed_reads=%d"
        % (float(u.mean()), *np.percentile(u, [25, 50, 75]), 100.0 * float(idle.mean()), longest * step, len(u), failed_reads[0])
    )


util_samples: list = []
util_stop = threading.Event()
try:
    threading.Thread(target=sample_gpu_utilization, args=(util_stop, util_samples), daemon=True).start()
except Exception as exc:  # no NVML: the transfer counts still print
    print("GPU utilisation sampler not started:", exc)
t0 = time.time()
runpy.run_path(str(Path(__file__).with_name("rss_scale_fit.py")), run_name="__main__")
util_stop.set()
print("TOTAL_WALL %.1f" % (time.time() - t0))
report_gpu_utilization(list(util_samples), time.time() - t0)
try:
    from mlframe.feature_selection.filters import _fe_placement_ledger as _placement

    for _line in _placement.lines():
        print(_line)
except Exception as exc:  # the ledger is optional: the transfer counts still print
    print("placement ledger unavailable:", exc)
tot: "dict[str, list]" = collections.defaultdict(lambda: [0, 0, 0.0])
for (d, _s), (c, b, sec) in acc.items():
    tot[d][0] += c
    tot[d][1] += b
    tot[d][2] += sec
for d, (c, b, sec) in tot.items():
    print("TRANSFER_TOTAL %s calls=%d MB=%.1f seconds_in_call=%.1f" % (d, c, b / 1e6, sec))
for (d, s), (c, b, sec) in sorted(acc.items(), key=lambda x: -x[1][1])[:60]:
    print("TRANSFER %-9s %9.1f MB %7d calls %7.2f s  %s" % (d, b / 1e6, c, sec, s))
for (_d, s), (c, _b, sec) in sorted(((k, v) for k, v in acc.items() if k[0] == "D2H_scalar"), key=lambda x: -x[1][0])[:25]:  # zero bytes each: ranked by calls, each one a host sync
    print("SCALAR %7d calls %7.2f s  %s" % (c, sec, s))
repeated = sorted(((len(v) - 1) * v[0][1], v) for v in big_uploads.values() if len(v) > 1)[::-1]
print("REPEATED_H2D arrays of >= %d MB uploaded more than once: %d, wasted %.1f MB" % (BIG_H2D_BYTES >> 20, len(repeated), sum(w for w, _ in repeated) / 1e6))
for waste, ups in repeated[:15]:
    print("REPEATED_H2D %8.1f MB wasted, %d uploads of %.1f MB: %s" % (waste / 1e6, len(ups), ups[0][1] / 1e6, " | ".join(x[0] for x in ups)))
print("LAUNCH_TOTAL counted=%d (zeros / full / take / sort / reductions / astype / copy of cupy, not every launch)" % sum(launches.values()))
for _key, _cnt in sorted(launches.items(), key=lambda x: -x[1])[:40]:
    print("LAUNCH %7d  %s" % (_cnt, _key))
json.dump({"%s|%s" % k: v for k, v in acc.items()}, open(prefix + ".transfers.json", "w", encoding="utf-8"))
