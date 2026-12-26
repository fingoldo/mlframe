"""Offline per-architecture checks of every production CUDA kernel: NVRTC to PTX, then ``ptxas -v``, no GPU needed.

Plan and critique: audits/2026-11-09/offline_ptxas_static_checks_plan.md (tracker GPU11-32). For each kernel variant (a source with the placeholders its
call site fills) and each compute capability this asserts: the source has no unresolved placeholder, NVRTC and ptxas accept it (static shared memory
over the limit is a ptxas error, so it fails here), every ``.entry`` has a resource block, none has a register SPILL (spill stores or spill loads), and ptxas prints no warning
outside the allowlist.

A STACK FRAME is read but not failed: a thread-private array indexed at run time (class counters, tile buffers, a small solver matrix) lives in the stack frame by
design, it is not a spill of live values. On sm_61, 32 distinct entries of the 276 variants carry one (32 bytes in ``modular_all_ops`` up to 3136 in ``treeshap_interactions``; the table is in the
tracker, GPU11-70). The frame sizes are in the report rows; the kernels that have a device-checked register-pressure entry are pinned for ``local_size_bytes`` by
``test_cuda_kernel_register_pressure.py``, with reasoned exemptions where the frame is the design.

What this does NOT prove: production compiles through cupy's NVRTC and the driver JIT, while this uses the toolkit's ptxas on the PTX NVRTC emits (its
``.version`` line is lowered when NVRTC is newer than ptxas). It is a PTX-validity and resource check under the toolkit's ptxas, not a statement about the
exact binary a user's driver builds.

Architectures: ``MLFRAME_OFFLINE_ARCHS`` (comma list, or ``all``); the default is sm_61 and sm_120 so a local run stays short, CI sets ``all``.
sm_52 and sm_61 are deprecated by nvcc 12.8 ("may be removed in a future release"): a toolchain that drops them skips those columns through the
TOOLCHAIN note below, never silently.
"""

from __future__ import annotations
from tests.test_meta._scan_guard import assert_scanned_enough

import os
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from _offline_kernel_report import ARCH_LIMITS, build_ptx_and_report, entry_reports, launch_bounds_violations, local_device_limits, markdown, occupancy, required_arch
from _offline_kernel_sources import KernelVariant, all_variants, leftover_placeholders

from py_ci_shared._core.perfile import checked_per_file, run_check

from tests.test_meta._gates_pass import gates

pytestmark = [pytest.mark.timeout(3600), pytest.mark.xdist_group("shared_gates")]  # the first gate test runs the whole shared pass, on one worker

_ALL_ARCHS = (61, 70, 75, 86, 89, 90, 120)  # sm_52 is out: double atomicAdd needs sm_60+, and its Maxwell cards are legacy
_DEFAULT_ARCHS = (61, 120)

# variant id -> reason a spill or warning is accepted for it, with the number that justifies it. Empty is the default: fix the kernel instead.
_SPILL_EXEMPT: dict = {
    "mlframe/feature_selection/filters/_honest_null_accept_bits.py::_SRC": (
        "root_split_accept at (512, MLF_THREADS_PER_SM / 512) spills 16 to 48 bytes/thread on sm_61 to sm_120 (32 to 42 register cap) and none on sm_75 (64 registers). Measured on the GTX 1050 Ti, 7 repeats, min "
        "(2026-11-12, bench of the three minBlocks values; gains bit-identical): minBlocks 4 = 10.05/12.81/60.21 ms, minBlocks 3 (40 regs, 16 B local) = 10.60/12.88/64.33 ms, minBlocks 2 (48 regs, no spill) "
        "= 10.72/13.01/62.55 ms at n = 20000/64000/100003. Removing the spill costs 0 to 7 percent, so the small L1-resident local spill is cheaper than the lost occupancy (CUDA.md section 3)."
    ),
    "mlframe/feature_selection/filters/_pairwise_modular_rank_gpu.py::_KERNEL_TEMPLATE[bounds=__launch_bounds__(128, MLF_THREADS_PER_SM / 128) int reduce_v1]": (
        "Versions 1 to 3 of residue_rank are built from ``_KERNEL_TEMPLATE`` with their real reduction fragments (the recipe compiled the template with an empty fragment until 2026-11-13). The capped build "
        "(``__launch_bounds__(128, MLF_THREADS_PER_SM / 128)``, version 3: version 2 at 32 registers) spills 8 to 24 bytes/thread on sm_61 only. The file itself records why version 4 exists: its leaner body is the one "
        "that meets the 32-register cap without spilling. Versions 1 and 2 (no cap) and every other arch assemble clean. Version 3 is a kept reference version (the default is 8, MLFRAME_MODULAR_RANK_KERNEL "
        "selects others); loosening its cap would change what that version measures."
    ),
    "mlframe/feature_selection/filters/_pairwise_modular_rank_gpu.py::_KERNEL_TEMPLATE[bounds=__launch_bounds__(128, MLF_THREADS_PER_SM / 128) int reduce_v2]": (
        "Versions 1 to 3 of residue_rank are built from ``_KERNEL_TEMPLATE`` with their real reduction fragments (the recipe compiled the template with an empty fragment until 2026-11-13). The capped build "
        "(``__launch_bounds__(128, MLF_THREADS_PER_SM / 128)``, version 3: version 2 at 32 registers) spills 8 to 24 bytes/thread on sm_61 only. The file itself records why version 4 exists: its leaner body is the one "
        "that meets the 32-register cap without spilling. Versions 1 and 2 (no cap) and every other arch assemble clean. Version 3 is a kept reference version (the default is 8, MLFRAME_MODULAR_RANK_KERNEL "
        "selects others); loosening its cap would change what that version measures."
    ),
    "mlframe/feature_selection/filters/_pairwise_modular_rank_gpu.py::_KERNEL_TEMPLATE[bounds=__launch_bounds__(128, MLF_THREADS_PER_SM / 128) long long reduce_v1]": (
        "Versions 1 to 3 of residue_rank are built from ``_KERNEL_TEMPLATE`` with their real reduction fragments (the recipe compiled the template with an empty fragment until 2026-11-13). The capped build "
        "(``__launch_bounds__(128, MLF_THREADS_PER_SM / 128)``, version 3: version 2 at 32 registers) spills 8 to 24 bytes/thread on sm_61 only. The file itself records why version 4 exists: its leaner body is the one "
        "that meets the 32-register cap without spilling. Versions 1 and 2 (no cap) and every other arch assemble clean. Version 3 is a kept reference version (the default is 8, MLFRAME_MODULAR_RANK_KERNEL "
        "selects others); loosening its cap would change what that version measures."
    ),
    "mlframe/feature_selection/filters/_pairwise_modular_rank_gpu.py::_KERNEL_TEMPLATE[bounds=__launch_bounds__(128, MLF_THREADS_PER_SM / 128) long long reduce_v2]": (
        "Versions 1 to 3 of residue_rank are built from ``_KERNEL_TEMPLATE`` with their real reduction fragments (the recipe compiled the template with an empty fragment until 2026-11-13). The capped build "
        "(``__launch_bounds__(128, MLF_THREADS_PER_SM / 128)``, version 3: version 2 at 32 registers) spills 8 to 24 bytes/thread on sm_61 only. The file itself records why version 4 exists: its leaner body is the one "
        "that meets the 32-register cap without spilling. Versions 1 and 2 (no cap) and every other arch assemble clean. Version 3 is a kept reference version (the default is 8, MLFRAME_MODULAR_RANK_KERNEL "
        "selects others); loosening its cap would change what that version measures."
    ),
    "mlframe/feature_selection/filters/_pairwise_modular_rank_gpu.py::_KERNEL_V4_TEMPLATE": (
        "Version 4 of residue_rank spills 8 bytes/thread on sm_70 only, at the 32-register cap of (128, MLF_THREADS_PER_SM / 128). It is a kept experimental version (the default is 8, "
        "MLFRAME_MODULAR_RANK_KERNEL selects others); loosening its cap would change what that version measures."
    ),
}
# NVRTC and ptxas warning substrings that are accepted everywhere, each with the reason.
_WARNING_ALLOWLIST = {
    "Architectures prior to": "NVRTC deprecation notice for sm_52/sm_61, not a defect of the kernel (TOOLCHAIN disposition in the plan)",
}


def _archs() -> tuple:
    """Compute capabilities to check: ``MLFRAME_OFFLINE_ARCHS`` (comma list or ``all``), else the short default."""
    raw = os.environ.get("MLFRAME_OFFLINE_ARCHS", "").strip().lower()
    if not raw:
        return _DEFAULT_ARCHS
    if raw == "all":
        return _ALL_ARCHS
    return tuple(int(x) for x in raw.split(",") if x.strip())


def _skip_or_fail(reason: str):
    """Skip when the toolchain is absent, or FAIL when ``MLFRAME_REQUIRE_OFFLINE=1`` (set it in the CI image that has the CUDA toolkit: a missing ptxas must not turn the whole suite into silent skips)."""
    if os.environ.get("MLFRAME_REQUIRE_OFFLINE", "").strip() == "1":
        pytest.fail(f"MLFRAME_REQUIRE_OFFLINE=1 but the offline toolchain is missing: {reason}")
    pytest.skip(f"CUDA toolkit component missing (ptxas / NVRTC not installed): {reason}")


def _ptxas() -> str:
    """Path of the toolkit's ptxas (CUDA_PATH, then PATH), or skip the test: the check needs the assembler, not a device."""
    exe = "ptxas.exe" if os.name == "nt" else "ptxas"
    candidates = []
    if os.environ.get("CUDA_PATH"):
        candidates.append(Path(os.environ["CUDA_PATH"]) / "bin" / exe)
    for base in os.environ.get("PATH", "").split(os.pathsep):
        candidates.append(Path(base) / exe)
    for path in candidates:
        if path.exists():
            return str(path)
    _skip_or_fail("no ptxas on PATH or under CUDA_PATH")


def _nvrtc_or_skip() -> None:
    """Import cupy's NVRTC binding, or skip (fail under ``MLFRAME_REQUIRE_OFFLINE=1``)."""
    try:
        import cupy_backends.cuda.libs.nvrtc  # noqa: F401
    except ImportError as exc:
        _skip_or_fail(f"cupy's NVRTC binding is not importable: {exc}")


def _variant_id(v: KernelVariant) -> str:
    """The id of one kernel build in a failure message and in the exemption table (source key plus label)."""
    return f"{v.key}[{v.label}]"


_VARIANTS = all_variants()
_REPORT_ROWS: list = []  # filled by the per-arch test as it runs; the report test below reads it (a partial list under xdist only shortens the report)


def test_every_spill_exemption_names_a_real_kernel_and_a_reason():
    """An exemption must match an extracted kernel source (or one variant of it, by its ``key[label]`` id) and carry a reason; a stale or empty one fails (the registry may be empty; nothing is skipped)."""
    known = {v.key for v in _VARIANTS} | {_variant_id(v) for v in _VARIANTS}
    assert known  # the extracted variants the exemptions are matched against
    stale = sorted(key for key in _SPILL_EXEMPT if key not in known)
    assert not stale, f"exemption for a kernel or variant that is not extracted: {stale}"
    empty = sorted(key for key, reason in _SPILL_EXEMPT.items() if not reason.strip())
    assert not empty, f"empty reason for {empty}"


def test_every_file_with_a_kernel_yields_a_variant():
    """Coverage diff: a production file that contains ``__global__`` but yields no variant is a silently dropped kernel (an extractor gap), not a pass."""
    from _offline_kernel_sources import ROOT

    have = {v.key.split("::")[0].split("mlframe/", 1)[1] for v in _VARIANTS}
    missing = []
    files = list(ROOT.rglob("*.py"))
    assert_scanned_enough(len(files), "src/mlframe")
    for path in files:
        if any(part in path.parts for part in ("_benchmarks", "kernel_prototypes")):
            continue
        if "__global__" in path.read_text(encoding="utf-8", errors="replace") and path.relative_to(ROOT).as_posix() not in have:
            missing.append(path.relative_to(ROOT).as_posix())
    assert not missing, f"files with a __global__ kernel but no extracted variant: {missing}"


def test_every_production_kernel_source_is_covered():
    """The extraction finds production kernels and every variant resolved all its placeholders (a table gap fails here, it is not skipped)."""
    assert len(_VARIANTS) >= 100, f"only {len(_VARIANTS)} kernel variants found"
    unresolved = {_variant_id(v): leftover_placeholders(v) for v in _VARIANTS if leftover_placeholders(v)}
    assert not unresolved, f"placeholders without a fill in tests/test_meta/_offline_kernel_sources.py: {unresolved}"


def test_every_elementwise_kernel_site_is_built():
    """Every ``cupy.ElementwiseKernel`` and ``cupy.ReductionKernel`` call is either all-literal or listed with the values its arguments are evaluated under, and no listing is stale: a site the table cannot build fails here, it is not skipped."""
    pytest.importorskip("cupy")
    import _offline_elementwise_sources as ew

    assert not ew.unresolved_sites(), f"elementwise kernel sites that are neither literal nor listed in _TEMPLATED: {ew.unresolved_sites()}"
    assert not ew.stale_templates(), f"_TEMPLATED entries that match no call site: {ew.stale_templates()}"
    built = {v.key for v in _VARIANTS if v.label.startswith(("ew", "red"))}
    sites = {s.key for s in ew.elementwise_sites() + ew.reduction_sites()}
    assert sites == {k.split("mlframe/", 1)[1] for k in built}, f"call sites without a build: {sorted(sites - {k.split('mlframe/', 1)[1] for k in built})}"


_FAILURE_ROWS: list = []  # (variant id, arch, first line of the failure), the per-architecture failure table of the report


@pytest.mark.parametrize("arch", _archs())
@pytest.mark.parametrize("variant", _VARIANTS, ids=_variant_id)
def test_kernel_assembles_without_spill_on_arch(variant: KernelVariant, arch: int, tmp_path):
    """NVRTC then ptxas -v: compiles, one resource block per entry, no register spill (stack frames are reported, not failed), no unlisted warning."""
    try:
        entry_names = _check_variant(variant, arch, tmp_path)
    except BaseException as exc:  # pytest.fail raises a BaseException subclass; recorded, then re-raised unchanged
        _FAILURE_ROWS.append((_variant_id(variant), arch, (str(exc).splitlines() or [type(exc).__name__])[0][:200]))
        raise
    assert entry_names, f"{_variant_id(variant)} sm_{arch}: no kernel entry was checked"


def _check_variant(variant: KernelVariant, arch: int, tmp_path) -> list[str]:
    """The body of the per-arch check (kept separate so the wrapper above can record its failure); returns the kernel entries it verified."""
    _nvrtc_or_skip()
    ptxas = _ptxas()
    if leftover_placeholders(variant):
        pytest.fail(f"unresolved placeholders {leftover_placeholders(variant)}")
    try:
        ptx_text, report = build_ptx_and_report(variant.source, variant.options, arch, ptxas, tmp_path)
    except RuntimeError as exc:
        pytest.fail(str(exc))
    ptx = ptx_text.encode()
    _REPORT_ROWS.extend(entry_reports(_variant_id(variant), arch, ptx_text, report))

    entry_names = [n.decode() for n in re.findall(rb"\.entry\s+(\w+)", ptx)]
    assert entry_names, "no .entry in the PTX"
    # ptxas prints a "Function properties for NAME" block per function (device helpers too): match them to the entries by name.
    block = r"Function properties for (\w+)\s+(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads"
    props = {m[0]: m[1:] for m in re.findall(block, report)}
    missing = [n for n in entry_names if n not in props]
    assert not missing, f"entries without a ptxas resource block: {missing}"
    spills = {n: props[n] for n in entry_names if props[n][1] != "0" or props[n][2] != "0"}
    # a ``__noinline__`` helper has its own resource block: a spill there costs every call, and a check on the entries alone never sees it
    helper_spills = {n: v for n, v in props.items() if n not in entry_names and (v[1] != "0" or v[2] != "0")}
    if variant.key not in _SPILL_EXEMPT and _variant_id(variant) not in _SPILL_EXEMPT:
        assert not spills, f"sm_{arch}: register spill (stack, spill st, spill ld) per entry: {spills}"
        assert not helper_spills, f"sm_{arch}: register spill (stack, spill st, spill ld) in a device helper: {helper_spills}"

    warnings = [ln for ln in report.splitlines() if "warning" in ln.lower() and not any(k in ln for k in _WARNING_ALLOWLIST)]
    assert not warnings, f"sm_{arch}: unlisted NVRTC or ptxas warnings: {warnings[:3]}"
    bounds_bad = launch_bounds_violations(ptx_text, report)
    assert not bounds_bad, f"sm_{arch}: __launch_bounds__ not honoured (entry, registers, cap): {bounds_bad}"
    return entry_names


_LITERAL_MIN_BLOCKS = re.compile(r"__launch_bounds__\(\s*\w+\s*,\s*\d+\s*\)")  # second argument a bare number


def _fits_every_arch(text: str) -> bool:
    """Both numbers literal and threads x blocks within 1024, the smallest threads-per-SM of any architecture here (sm_75)."""
    nums = re.findall(r"\d+", text)
    return len(nums) == 2 and int(nums[0]) * int(nums[1]) <= 1024


def test_no_kernel_hardcodes_the_min_blocks_of_launch_bounds():
    """``__launch_bounds__(T, B)`` with a literal ``B`` is a number tuned on one card: threads per SM are 2048, 1536 or 1024 by architecture, and a hint above the limit is
    ignored with a ptxas warning. ``B`` must come from a macro derived from ``__CUDA_ARCH__`` (the host-side launch-geometry gate does not see kernel source).
    """
    root = Path(__file__).resolve().parents[2] / "src" / "mlframe"
    hits = []
    files = list(root.rglob("*.py"))
    assert_scanned_enough(len(files), "src/mlframe")
    for path in files:
        if any(part in path.parts for part in ("_benchmarks", "kernel_prototypes")):
            continue
        for no, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            m = _LITERAL_MIN_BLOCKS.search(line)
            if "__launch_bounds__" in line and m and not line.lstrip().startswith("#") and not _fits_every_arch(m.group(0)):
                hits.append(f"{path.relative_to(root).as_posix()}:{no}: {line.strip()[:90]}")
    assert not hits, "literal minBlocks in __launch_bounds__: " + "; ".join(hits)


def test_occupancy_arithmetic_on_known_cases():
    """The occupancy model on hand-computed cases: thread-limited, register-limited, shared-memory-limited and block-count-limited."""
    assert occupancy(61, 32, 0, 128) == (1.0, "threads")  # 16 blocks of 128 = 2048 threads
    occ, why = occupancy(61, 255, 0, 256)  # 255 regs -> 8192 per warp-group x 8 warps = 65536: one block, 256 of 2048 threads
    assert (occ, why) == (0.125, "registers")
    occ, why = occupancy(75, 32, 48 * 1024, 128)  # 64 KB per SM / 48 KB: one block of 128 on a 1024-thread SM
    assert (occ, why) == (0.125, "shared")
    occ, why = occupancy(61, 16, 0, 32)  # 32-thread blocks: the 32-block cap, 1024 of 2048 threads
    assert (occ, why) == (0.5, "blocks")


_LOCAL_LIMITS = local_device_limits()


@pytest.mark.skipif(_LOCAL_LIMITS is None, reason="no CUDA device to read limits from")
@pytest.mark.skipif(_LOCAL_LIMITS is not None and _LOCAL_LIMITS[0] not in ARCH_LIMITS, reason="the local compute capability is not in the table")
def test_architecture_limit_table_matches_the_local_device():
    """The threads-per-SM and blocks-per-SM rows of ARCH_LIMITS agree with what the local device reports (the other rows are the documented table, not a measurement)."""
    assert _LOCAL_LIMITS is not None
    arch, threads, blocks = _LOCAL_LIMITS
    assert (threads, blocks) == ARCH_LIMITS[arch][:2], f"sm_{arch}: device says {(threads, blocks)}, table says {ARCH_LIMITS[arch][:2]}"


# kernel key -> reason a kernel that names an intrinsic needing an architecture newer than sm_61 is accepted (a text hit that is guarded by __CUDA_ARCH__, or a gate that skips the card).
_NEWER_ARCH_OK: dict = {}


def test_kernels_using_a_newer_architecture_intrinsic_are_listed():
    """Every kernel whose source names an intrinsic that needs more than sm_61 is accepted explicitly: the matrix compiles for sm_61 too, so an unguarded one would already fail there; a
    guarded one needs its reason recorded."""
    needs = {v.key: required_arch(v.source) for v in _VARIANTS}
    unlisted = {k: a for k, a in needs.items() if a > 61 and k not in _NEWER_ARCH_OK}
    assert not unlisted, f"kernels naming an intrinsic newer than sm_61 without a recorded reason: {unlisted}"


def test_report_builds_and_can_be_written():
    """The occupancy / FP64 / intrinsic report builds from the collected rows (every row sane); ``MLFRAME_OFFLINE_REPORT=<path>`` writes it (CI keeps it as an artifact)."""
    if not _REPORT_ROWS:
        _skip_or_fail("the per-arch test did not run in this process")
    if os.environ.get("MLFRAME_REQUIRE_OFFLINE", "").strip() == "1":
        built = {(r.variant, r.arch) for r in _REPORT_ROWS}
        failed = {(vid, arch) for vid, arch, _msg in _FAILURE_ROWS}
        expected = {(_variant_id(v), a) for v in _VARIANTS for a in _archs()}
        assert not (expected - built - failed), f"variants never built in this run: {sorted(expected - built - failed)[:5]}"
    for r in _REPORT_ROWS:
        assert r.registers > 0 and r.registers <= 255, r
        occ, _ = occupancy(r.arch, r.registers, r.static_shared, 256)
        assert 0.0 <= occ <= 1.0
    text = markdown(_REPORT_ROWS, {v.key: required_arch(v.source) for v in _VARIANTS}, failures=_FAILURE_ROWS)
    assert "Offline kernel report" in text
    assert "Per-architecture failure table" in text
    out = os.environ.get("MLFRAME_OFFLINE_REPORT")
    if out:
        Path(out).write_text(text, encoding="utf-8")


def _kernel_names_check():
    """The per-file form of :func:`_scan_kernel_names`."""
    from _offline_kernel_sources import ROOT, _EXCLUDED_PARTS
    from py_ci_shared.cuda_kernel_names import assert_cuda_kernel_names

    compiled: dict = {}
    for v in _VARIANTS:
        compiled.setdefault(v.key.split("::")[0].split("mlframe/", 1)[1], []).append(v.source)
    return assert_cuda_kernel_names.per_file(ROOT, compiled=compiled, exclude=_EXCLUDED_PARTS, min_files=500)


@checked_per_file(_kernel_names_check)
def _scan_kernel_names():
    """Call the shared gate; registered for the shared pass."""
    run_check(_kernel_names_check())


_kernel_names = gates.add(_scan_kernel_names)


def test_every_global_kernel_name_written_in_a_file_is_compiled():
    """Name-level coverage diff (py-ci-shared's ``cuda_kernel_names`` gate): every ``__global__`` kernel name in a production file appears in a variant compiled for that file, so a file with one extracted
    kernel and one dropped kernel fails; a template spelling like ``bin_codes_TYPENAME`` matches the concrete names its recipe builds."""
    _kernel_names()
