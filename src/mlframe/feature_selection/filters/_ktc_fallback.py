"""The pre-sweep fallback shared by the row-count-gated device kernels: take the device from a measured row count, else stay on the host."""

from __future__ import annotations

import logging
import sys
from typing import Any, Callable

import numpy as np

from mlframe.utils.log_throttle import log_throttle

from ._fe_execution_log import note_ktc as _note_ktc

def scaled_rows(n: int, k: int, *, width: int) -> int:
    """The row count of a ``width``-column sweep block that holds as many cells as ``n x k`` (a sweep over rows stands for any shape of the same work)."""
    return max(1, (int(n) * int(k)) // int(width))


def device_from_rows(n_samples: int, min_rows: int) -> str:
    """``"device"`` when ``n_samples`` reaches ``min_rows`` (the measured crossover of the kernel), else ``"host"``."""
    return "device" if int(n_samples) >= int(min_rows) else "host"


def rows_fallback(owner: str, name: str = "DEVICE_FALLBACK_ROWS") -> "Callable[[int], str]":
    """The pre-sweep fallback of a row-count-gated kernel: ``device_from_rows`` with the threshold read from the module named ``owner`` (pass ``__name__``) at call
    time, so a test or an operator lowering the module constant takes effect."""

    def _fallback_choice(n_samples: int) -> str:
        """Pre-sweep fallback: the device from the owner module's row threshold."""
        return device_from_rows(n_samples, getattr(sys.modules[owner], name))

    return _fallback_choice


def _placement(operands: Any, data_in_residency: "str | None", data_out_residency: "str | None") -> dict:
    """The placement keys of ``TunerSpec.choose`` that the caller gave (none: the entry for host-in / host-out answers)."""
    out: dict = {}
    if operands is not None:
        out["operands"] = operands
    if data_in_residency is not None:
        out["data_in_residency"] = data_in_residency
    if data_out_residency is not None:
        out["data_out_residency"] = data_out_residency
    return out


def _operands_residency(operands: Any) -> str:
    """``"device"`` when the first array of ``operands`` is a device array, else ``"host"``."""
    first = operands[0] if isinstance(operands, (tuple, list)) and operands else operands
    return "device" if hasattr(first, "__cuda_array_interface__") else "host"


def _residencies(placement: "dict | None", answer: bool) -> "tuple[str, str]":
    """``(input, output)`` residency a decision was made for: the named ones, else the operands' own side for the input, and for the output the device when the device answered over device inputs."""
    p = placement or {}
    data_in = p.get("data_in_residency")
    if data_in is None:
        data_in = _operands_residency(p["operands"]) if "operands" in p else "host"
    data_out = p.get("data_out_residency")
    if data_out is None:
        data_out = "device" if (answer and data_in == "device") else "host"
    return data_in, data_out


def ktc_device_chooser(owner: str, label: str, *, env: "str | None" = None, pairs: bool = False) -> Any:
    """The device-or-host decision of a kernel module whose ``kernel_tuner`` entry sits in ``_SPEC`` (module named ``owner``, pass ``__name__``).

    The returned function takes the row count (``pairs=True``: the row count and the pair count, the work being their product) and answers whether the device runs: never when the GPU is
    globally disabled; ``env`` (``0`` / ``1``) forces a side; else the per-host tuning cache; else the owner's ``DEVICE_FALLBACK_ROWS`` floor. ``_SPEC`` and the floor are read from the
    owner at call time, so a test or an operator replacing them takes effect. A failing ``choose`` is logged once per owner (throttled WARNING, with ``label``) and the floor decides.
    """
    import os

    logger = logging.getLogger(owner)

    def _decide(work: int, placement: "dict | None" = None) -> bool:
        """The decision of ``_decide_device``, noted on the open interval of the execution log (kernel label, work, device chosen)."""
        from ._fit_residency import default_placement

        placement = default_placement(placement)  # a resident fit asks for the device-in / device-out scenario when the caller named no placement
        answer = _decide_device(work, placement)
        _note_ktc(label, work, answer, *_residencies(placement, answer))
        return answer

    def _decide_device(work: int, placement: "dict | None" = None) -> bool:
        """Whether ``work`` (rows, or rows x pairs) runs on the device; ``placement`` (``operands`` / ``data_in_residency`` / ``data_out_residency``) selects the scenario entry of the caller's data."""
        module = sys.modules[owner]
        floor = module.DEVICE_FALLBACK_ROWS
        spec = module._SPEC
        if spec is None:
            return bool(work >= floor)
        try:
            return bool(str(spec.choose(n_samples=work, **(placement or {}))) == "device")
        except Exception as exc:
            log_throttle(logger, f"{owner}.ktc_choose_failed", logging.WARNING, "%s: KTC choose() failed (%s: %s); the %d-row floor decides", label, type(exc).__name__, exc, floor)
            return bool(work >= floor)

    if pairs:

        def pair_device_chosen(n: int, n_pairs: int, *, operands: Any = None, data_in_residency: "str | None" = None, data_out_residency: "str | None" = None) -> bool:
            """Whether ``n_pairs`` pairs over ``n`` rows are scored on the device (the work is rows x pairs); the keyword placement (the live arrays as ``operands``, or the named residencies) picks the
            scenario the data is in, host / host when none is given. Like the rows chooser: never when the GPU is globally disabled, and ``env`` (``0`` / ``1``) forces a side.
            """
            from ._gpu_policy import gpu_globally_disabled

            if gpu_globally_disabled():
                return False
            if env is not None:
                forced = os.environ.get(env, "").strip()
                if forced in ("0", "1"):
                    return forced == "1"
            return _decide(int(n) * int(n_pairs), _placement(operands, data_in_residency, data_out_residency))

        return pair_device_chosen

    def use_device(n_rows: int, *, operands: Any = None, data_in_residency: "str | None" = None, data_out_residency: "str | None" = None) -> bool:
        """Whether ``n_rows`` rows take the device path; the keyword placement (the live arrays as ``operands``, or the named residencies) picks the scenario the data is in, host / host when none is given."""
        from ._gpu_policy import gpu_globally_disabled

        if gpu_globally_disabled():
            return False
        if env is not None:
            forced = os.environ.get(env, "").strip()
            if forced in ("0", "1"):
                return forced == "1"
        return _decide(int(n_rows), _placement(operands, data_in_residency, data_out_residency))

    return use_device


#: the placements of the data a caller of a host-versus-device kernel can have, as ``(input, output)``: host arrays and a host result (the default), host inputs with the result moved to the device (host->gpu),
#: device-resident inputs read back on the host (gpu->host), and device-resident inputs with the result kept on the device (gpu->gpu).
SWEEP_PLACEMENTS = (("host", "host"), ("host", "device"), ("device", "host"), ("device", "device"))


def _cupy_usable() -> bool:
    """Whether cupy can be imported (the placements beyond host / host exist only then)."""
    import importlib.util

    return importlib.util.find_spec("cupy") is not None


def _everywhere(value: Any, convert: Callable[[Any], Any]) -> Any:
    """``convert`` applied to every numeric array in ``value`` (tuples, lists and dicts are walked); everything else is returned as it is."""
    if isinstance(value, tuple):
        return tuple(_everywhere(v, convert) for v in value)
    if isinstance(value, list):
        return [_everywhere(v, convert) for v in value]
    if isinstance(value, dict):
        return {k: _everywhere(v, convert) for k, v in value.items()}
    return convert(value)


def _to_device(value: Any) -> Any:
    """A numeric host array as a device array (other values untouched)."""
    if isinstance(value, np.ndarray) and value.dtype.kind in "biuf" and value.size:
        import cupy as cp

        return cp.asarray(value)
    return value


def _to_host(value: Any) -> Any:
    """A device array as a host array (other values untouched)."""
    if hasattr(value, "__cuda_array_interface__") and hasattr(value, "get"):
        import cupy as cp

        return cp.asnumpy(value)
    return value


def crit_dtype_tolerance(rtol: float, atol: float, *, f32_rtol: float, f32_atol: float) -> "tuple[float, float]":
    """``(rtol, atol)`` of a sweep's equivalence check when the device variant computes in the criterion dtype: ``(rtol, atol)`` under a double criterion dtype, the looser of each pair under
    float32 (the default), where the device result carries float32 rounding the double host reference does not. A double-only bound there rejects every device cell and leaves the kernel on
    the host at any size (the batched CMI ran 8.2 s on the host against 0.05 s on the device at 100000 x 4096). The float32 pair is the caller's: the error of a sum of logarithms grows with
    the terms it adds, so an absolute floor (``f32_atol``) is what a near-zero MI needs."""
    from ._fe_usability_signal import _crit_np_dtype

    if np.dtype(_crit_np_dtype()) == np.float32:
        return max(rtol, f32_rtol), max(atol, f32_atol)
    return rtol, atol


def host_device_sweep(owner: str, host: Any, device: Any, *, repeats: int = 3, rtol: float = 1e-9, atol: float | None = None, residency: "bool | str" = "auto") -> Any:
    """The kernel-tuning sweep of a host-versus-device kernel: time both per row count and require the device to agree with the host.

    ``host`` and ``device`` are the two callables; ``owner`` is the module's ``__name__``, in which ``_SWEEP_ROWS`` and ``_sweep_inputs`` are looked up at call time, so the module
    can define them after the sweep is built. ``atol`` defaults to ``rtol``.

    The verdict of a sweep holds for the placement of the data it timed, so the sweep runs once per placement of ``SWEEP_PLACEMENTS`` (the returned tuner carries them as ``.residencies``, which
    ``kernel_tuner`` takes for the entry): ``residency="auto"`` (the default, needs cupy) places the module's inputs on the device for the device-resident scenarios by itself, hands the host
    callable host copies of them (the read-back is part of what a host kernel costs on data that lives on the device), hands the device callable the device arrays (and, if it cannot take them,
    host copies: a pessimistic time, never an error) and converts the results to the side the scenario names. ``residency=True`` is the explicit contract: the module defines
    ``_sweep_place(inputs, residency)`` and both callables take ``data_out_residency=`` and return their result in that placement as a host-comparable value. ``residency=False`` keeps the host-only sweep.
    """
    explicit = residency is True
    automatic = residency == "auto" and _cupy_usable()

    def _run_sweep(data_in_residency: str = "host", data_out_residency: str = "host") -> list:
        """Time the host and the device kernel per row count in the given data placement; the device must agree with the host."""
        from pyutilz.dev.benchmarking import sweep_backend_grid

        module = sys.modules[owner]
        make_inputs = module._sweep_inputs
        host_fn, device_fn = host, device
        if explicit or (automatic and "_sweep_place" in vars(module)):
            place = vars(module).get("_sweep_place", lambda inputs, res: inputs)  # module hook, see the docstring
            make_inputs = lambda dims: place(module._sweep_inputs(dims), data_in_residency)  # noqa: E731 - small adapter
            host_fn = lambda *a: host(*a, data_out_residency=data_out_residency)  # noqa: E731
            device_fn = lambda *a: device(*a, data_out_residency=data_out_residency)  # noqa: E731
        elif automatic:
            on_device = data_in_residency == "device"
            result_side = _to_device if data_out_residency == "device" else _to_host
            if on_device:
                make_inputs = lambda dims: _everywhere(module._sweep_inputs(dims), _to_device)  # noqa: E731 - small adapter

            def host_fn(*a: Any) -> Any:
                """The host kernel on host copies of the inputs, its result on the side of the scenario."""
                return _everywhere(host(*_everywhere(a, _to_host)), result_side)

            def device_fn(*a: Any) -> Any:
                """The device kernel on the inputs as placed (host copies when it cannot take device arrays), its result on the side of the scenario."""
                try:
                    out = device(*a)
                except Exception:  # a kernel that only reads host arrays: the scenario then pays the read-back, which is its honest cost
                    if not on_device:
                        raise
                    out = device(*_everywhere(a, _to_host))
                return _everywhere(out, result_side)

        return list(
            sweep_backend_grid(
                {"host": host_fn, "device": device_fn},
                {"n_samples": module._SWEEP_ROWS},
                make_inputs,
                reference="host",
                repeats=repeats,
                equiv_rtol=rtol,
                equiv_atol=rtol if atol is None else atol,
            )
        )

    if explicit or automatic:
        _run_sweep.residencies = SWEEP_PLACEMENTS  # type: ignore[attr-defined]
    return _run_sweep


def selection_view(scores: object, top: int = 10, tie_band: float = 1e-4, width: int = 1024) -> np.ndarray:
    """What a selection step reads from a scoring pass, as a fixed-length vector: how many candidates were scored, and which of them are among the best ``top`` (those at or within
    the relative ``tie_band`` of the ``top``-th best).

    Two scorers that bin or round differently differ in the last digits of the scores (a few rows across a bin edge) while ranking the same candidates at the top; comparing this view
    lets a sweep hold both to the strict tolerance instead of a slack one on the score values."""
    scores = np.asarray(scores, dtype=np.float64)  # Intentional float64: comparison vector
    out = np.zeros(1 + int(width), dtype=np.float64)  # Intentional float64: comparison vector
    out[0] = scores.size
    if scores.size:
        kth = np.sort(scores)[-min(int(top), scores.size)]
        out[1 : 1 + min(scores.size, int(width))] = (scores >= kth - tie_band * abs(kth)).astype(np.float64)[: int(width)]  # Intentional float64: statistic / reference vector in double precision (compared exactly with its host twin)
    return out


def residency_report(owner: str, *, repeats: int = 3) -> list:
    """Per swept row count and declared scenario, the seconds of the host and of the device callable, and the transfer share of the device time.

    ``owner`` (pass ``__name__``) defines ``_SWEEP_ROWS``, ``_sweep_inputs``, ``_sweep_host``, ``_sweep_device`` and, for the scenarios beyond host-in / host-out, ``_SWEEP_RESIDENCIES``
    (a list of ``(in, out)`` pairs) and ``_sweep_place(inputs, residency)`` which puts the inputs where the scenario says (outside the timing). The transfer share is
    ``1 - device_time(device, device) / device_time(host, host)`` when both scenarios are declared, else ``None``. Rows are dicts: ``n_samples``, ``scenario``, ``host_s``, ``device_s``, ``transfer_share``.
    """
    import time

    module = sys.modules[owner]
    scenarios = list(vars(module).get("_SWEEP_RESIDENCIES", [("host", "host")]))
    place = vars(module).get("_sweep_place", lambda inputs, residency: inputs)

    def _sync() -> None:
        """Wait for the queued device work (nothing to do without a device)."""
        try:
            import cupy as cp

            cp.cuda.Stream.null.synchronize()
        except Exception:  # nosec B110 - no device: nothing to synchronise
            logging.getLogger(owner).debug("no device to synchronise before timing", exc_info=True)

    def _best(fn, args) -> float:
        """Best of ``repeats`` synchronised timings of ``fn(*args)`` after one warm-up call."""
        fn(*args)
        _sync()
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn(*args)
            _sync()
            times.append(time.perf_counter() - t0)
        return min(times)

    rows: list = []
    for n in module._SWEEP_ROWS:
        inputs = module._sweep_inputs({"n_samples": n})
        timings = {}
        for res_in, res_out in scenarios:
            placed = place(inputs, res_in)
            timings[(res_in, res_out)] = (_best(module._sweep_host, placed) if res_in == "host" else None, _best(module._sweep_device, placed))
        base = timings.get(("host", "host"))
        resident = timings.get(("device", "device"))
        share = None if base is None or resident is None else 1.0 - resident[1] / base[1]
        for scenario, (host_s, device_s) in timings.items():
            rows.append({"n_samples": n, "scenario": scenario, "host_s": host_s, "device_s": device_s, "transfer_share": share})
    return rows


def _main(argv: "list[str] | None" = None) -> int:
    """``python -m mlframe.feature_selection.filters._ktc_fallback <module> [repeats]``: print the residency report of a module that defines the sweep hooks (see :func:`residency_report`)."""
    import importlib
    import sys as _sys

    args = list(_sys.argv[1:] if argv is None else argv)
    if not args:
        _sys.stdout.write("usage: python -m mlframe.feature_selection.filters._ktc_fallback <module> [repeats]" + chr(10))
        return 2
    importlib.import_module(args[0])
    for row in residency_report(args[0], repeats=int(args[1]) if len(args) > 1 else 3):
        share = "n/a" if row["transfer_share"] is None else f"{row['transfer_share']:.2f}"
        _sys.stdout.write(f"n={row['n_samples']:>10}  scenario={row['scenario']}  host_s={row['host_s']}  device_s={row['device_s']:.6f}  transfer_share={share}" + chr(10))
    return 0


def strict_host_device_grid(host: Callable[..., Any], device: Callable[..., Any], axes: "dict[str, list]", sweep_inputs: Callable[[dict], tuple]) -> list:
    """Time ``host`` and ``device`` over the grid ``axes`` (three repeats, the host as reference); the device must agree with it to the summation order (rtol 1e-9, atol 1e-12)."""
    from pyutilz.dev.benchmarking import sweep_backend_grid

    return list(
        sweep_backend_grid(
            {"host": host, "device": device},
            {name: list(values) for name, values in axes.items()},
            sweep_inputs,
            reference="host",
            repeats=3,
            equiv_rtol=1e-9,
            equiv_atol=1e-12,
        )
    )


def fit_sweep_pair(
    pack: Callable[[Any], np.ndarray], host_fit: Callable[..., Any], device_fit: Callable[..., Any], *fit_args: Any
) -> "tuple[Callable[..., np.ndarray], Callable[..., np.ndarray]]":
    """``(sweep_host, sweep_device)`` callbacks of a solver twin for :func:`host_device_sweep`: the host fit of the arrays (as numpy) and the device fit of the arrays as placed,
    each called with ``fit_args`` after the data and flattened by ``pack``."""

    def sweep_host(X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """The host fit."""
        return pack(host_fit(np.asarray(X), np.asarray(y), *fit_args))

    def sweep_device(X: Any, y: Any) -> np.ndarray:
        """The device fit of the arrays as placed, returned on the host."""
        return pack(device_fit(X, y, *fit_args))

    return sweep_host, sweep_device


if __name__ == "__main__":
    raise SystemExit(_main())
