"""Every production CUDA kernel source of ``src/mlframe`` as concrete, compilable text, for the offline NVRTC/ptxas checks.

Kernel sources live in Python string constants with template placeholders that each module fills in its own way. The sources are found by AST
(no import side effects), then each placeholder is filled with the value the production call site uses. ``_benchmarks/`` and kernel prototypes are
out of scope by decision (audits/2026-11-09/offline_ptxas_static_checks_plan.md). A source that still carries a placeholder after filling is an
error in this table, never a silent skip: ``leftover_placeholders`` reports it and the test fails.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from py_ci_shared._core.source import clear_parse_cache
from py_ci_shared.cuda_kernel_sources import find_cuda_kernel_sources, module_str_constant

ROOT = Path(__file__).resolve().parents[2] / "src" / "mlframe"
_EXCLUDED_PARTS = ("_benchmarks", "kernel_prototypes")
_REAL_TYPES = ("float", "double")
_PLACEHOLDER_RE = re.compile(r"\{[A-Z_0-9]+\}|%[A-Z_0-9]+%|__[A-Z_0-9]+__")


@dataclass(frozen=True)
class KernelVariant:
    """One compilable build of a kernel source: its text, the ``-D`` options production passes, and the label that names it in a failure."""

    key: str
    label: str
    source: str
    options: tuple = ()


def _kernel_constants() -> dict:
    """``{"mlframe/path.py::NAME": source}`` for every assignment whose value holds a ``__global__`` kernel string (see ``py_ci_shared.cuda_kernel_sources``).

    The string may be a plain constant, wrapped in ``render(...)``/``.replace(...)``, concatenated, or an f-string; the first kernel-bearing string literal of the value is taken (its remaining
    placeholders are filled by the recipe table) and further literals of one assignment get ``NAME#2``, ``NAME#3``. Assignments inside functions are included, since several modules build their
    source at call time.
    """
    return find_cuda_kernel_sources(ROOT, exclude=_EXCLUDED_PARTS, key_base=ROOT.parent, min_files=500)


def _str_constant(rel_path: str, name: str) -> str:
    """The module-level string constant ``name`` of ``src/mlframe/<rel_path>``, read by AST (a ``__device__`` helper that production compiles in front of a kernel)."""
    return module_str_constant(ROOT / rel_path, name)


def _literal_constant(rel_path: str, name: str) -> dict:
    """The module-level literal ``name`` of ``src/mlframe/<rel_path>`` (a dict of C expressions that production splices into a kernel), read by AST."""
    tree = ast.parse((ROOT / rel_path).read_text(encoding="utf-8"))  # one-parse-ok: one module named by the caller
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        if any(isinstance(t, ast.Name) and t.id == name for t in targets) and node.value is not None:
            return ast.literal_eval(node.value)
    raise KeyError(f"{rel_path}::{name} is not a module-level literal")


def _pair_usability_variants(s: str) -> list:
    """The fused pair-usability kernel built for every form (``NF`` forms unrolled, ``FORMS`` the per-form assignments), as ``_kernel_for`` builds it."""
    form_c = _literal_constant("feature_selection/filters/_pair_usability_fused.py", "_FORM_C")
    forms = "\n        ".join(f"v[{k}] = {expr};" for k, expr in enumerate(form_c.values()))
    return [("all forms", f"#define NF {len(form_c)}\n" + _fill(s, **{"{REAL}": "float", "{ACC}": "double"}).replace("FORMS", forms), ())]


def _fill(src: str, **names: str) -> str:
    """``src`` with ``{REAL}``/``{ACC}`` and every ``{NAME}``/``__NAME__`` given in ``names`` replaced."""
    for k, v in names.items():
        src = src.replace(k, v)
    return src


def _define(**macros: object) -> str:
    """``#define`` lines for macros production injects as a prefix or as ``-D`` options."""
    return "".join(f"#define {k} {v}\n" for k, v in macros.items())


# key suffix -> builder returning ``[(label, source, options)]`` from the extracted source; the values are the ones the call sites use.
def _both_real(src: str, **extra: str) -> list:
    """One build per value type with ``{REAL}`` set and ``{ACC}`` double; ``extra`` fills any further placeholder."""
    return [(real, _fill(src, **{"{REAL}": real, "{ACC}": "double"}, **extra), ()) for real in _REAL_TYPES]


def _qbin_variants() -> dict:
    """The key type, bit reinterpretation and sign mask the quantile-bin coder fills per column type (read from the module so the recipe cannot drift from production)."""
    from mlframe.feature_selection.filters._fe_batched_qbin import _QBIN_VARIANTS

    return _QBIN_VARIANTS


def _twin_const(module: str, name: str) -> object:
    """A module-level constant of a twin module that production splices into its kernel (imported: the twin modules import without CUDA)."""
    import importlib

    return getattr(importlib.import_module(f"mlframe.feature_selection.filters.{module}"), name)


def _real_with_big(src: str) -> list:
    """One build per value type; a float build narrows the ``1e300`` sentinel to ``1e30f`` as the call site does (a float cannot hold 1e300)."""
    return [(r, _fill(src, **{"{REAL}": r, "{ACC}": "double"}).replace("1e300", "1e30f" if r == "float" else "1e300"), ()) for r in _REAL_TYPES]


def _xt_variant(src: str) -> list:
    """The bit-pack / operand kernels built for the 64-bit code type (``{XT}``) the call site passes."""
    return [("XT=long long", _fill(src, **{"{XT}": "long long", "{REAL}": "double", "{ACC}": "double"}), ())]


def _root_decision_variants(src: str) -> list:
    """The root-decision kernel as production compiles it: gamma helpers, the packed kernel and its dynamic-shared twin, with the thread cap and the verdict codes spliced in (double only)."""
    mod = "_numba_utils_root_decision_twin_gpu"
    gamma = str(_twin_const("_numba_utils_cross_module_twin_gpu", "GAMMA_SRC"))
    root, dyn = str(_twin_const(mod, "_ROOT_SRC")), str(_twin_const(mod, "_ROOT_DYN_KERNEL"))
    text = (gamma + root + dyn).replace("{REAL}", "double").replace("_MAX_T", str(_twin_const(mod, "_MAX_THREADS")))
    for name in ("ACCEPTED", "REJECTED", "UNDECIDED"):
        text = text.replace(name, str(_twin_const(mod, name)))
    return [("double", text, ())]


_RECIPES: dict = {
    "_discretization_edges_twin_gpu.py::_SRC": lambda s: [
        (f"{r} FIT={f}", _fill(s, **{"{REAL}": r, "{FIT}": f, "{ACC}": "double"}), ()) for r in _REAL_TYPES for f in ("double", "float")
    ],
    "_temporal_agg_fe_rolling_twin_gpu.py::_SRC": lambda s: [
        (f"{r} {tag}", _fill(s, **{"{TIME}": tc, "{TSUF}": ts, "{REAL}": r, "{ACC}": "double"}), ())
        for r in _REAL_TYPES
        for tag, tc, ts in (("float times", "double", "f64"), ("int64 times", "long long", "i64"))
    ],
    "_residual_rescue_fe_twin_gpu.py::_SRC": lambda s: [(r, _fill(s, **{"{REAL}": r, "{ACC}": "double", "{SWEEPS}": "100"}), ()) for r in _REAL_TYPES],
    "_safe_scale_twin_gpu.py::_SRC": lambda s: [
        (r, _fill(s, **{"{REAL}": r, "{ACC}": "double", "RELTOL": repr(float(_twin_const("_safe_scale_twin_gpu", "_REL_TOL")))}), ()) for r in _REAL_TYPES
    ],
    "_column_gather_twin_gpu.py::_SRC": lambda s: [
        (r, _fill(s, **{"{REAL}": r}).replace("TR", str(_twin_const("_column_gather_twin_gpu", "_TILE_ROWS"))), ()) for r in _REAL_TYPES
    ],
    "_unary_credit_stats_gpu.py::_SRC": lambda s: [
        ("double", _fill(s, **{"{REAL}": "double"}), ()),
        ("float", _fill(s, **{"{REAL}": "float"}).replace("1e-300", "1e-30f").replace("1.0e300", "1.0e30f"), ()),
    ],
    "_numba_utils_root_decision_twin_gpu.py::_ROOT_SRC": _root_decision_variants,
    "_numba_utils_root_decision_twin_gpu.py::_KERNEL_HEAD": lambda s: [],
    "_numba_utils_root_decision_twin_gpu.py::_ROOT_DYN_KERNEL": lambda s: [],
    "_numba_utils_cross_module_twin_gpu.py::GAMMA_SRC": lambda s: [("double", _fill(s, **{"{REAL}": "double"}), ())],
    "_pair_residual_screen_twin_gpu.py::_SRC": _real_with_big,
    "_mdlp_oos_honest_twin_gpu.py::_SRC": _real_with_big,
    "_confirm_predictor_engineered_twin_gpu.py::_SRC": _xt_variant,
    "_fe_batched_mi_guards_twin_gpu.py::_SRC": _xt_variant,
    "_pair_operand_arrays_twin_gpu.py::_SRC": _xt_variant,
    "_missingness_fe_twin_gpu.py::_SRC": _xt_variant,
    "_mdlp_oos_honest_null_twin_gpu.py::_SRC": lambda s: [("double", _fill(s, **{"{REAL}": "double", "{ACC}": "double"}), ())],
    "_batch_mi_noise_gate_bits.py::_PACK_SRC": lambda s: [
        (f"DT={c}", _fill(s, **{"{DT}": c}), ("-DCAP=32", "-DNYC=4")) for c in ("unsigned char", "unsigned short", "int")
    ],
    "_family_maxt_cuda_bits.py::_SOURCE_V2": lambda s: [(f"{r} NY1=4", _fill(s, **{"{REAL}": r, "{ACC}": "double"}), ("-DNY1=4",)) for r in _REAL_TYPES],
    "_family_maxt_cuda_bits.py::_SOURCE_V3": lambda s: [
        (f"{r} NY1={ny1} PB={pb} CAP={cap}", _fill(s, **{"{REAL}": r, "{ACC}": "double"}), (f"-DNY1={ny1}", f"-DPB={pb}", f"-DCAP={cap}"))
        for r in _REAL_TYPES
        for ny1, pb, cap in ((1, 4, 8), (2, 2, 8), (1, 2, 2), (3, 2, 5), (4, 2, 4), (2, 4, 4), (1, 4, 4))
    ],
    "_family_maxt_cuda_bits.py::_SOURCE_V5": lambda s: [
        (f"{r} NY1={ny1} PB={pb}", _fill(s, **{"{REAL}": r, "{ACC}": "double"}), (f"-DNY1={ny1}", f"-DPB={pb}")) for r in _REAL_TYPES for ny1, pb in ((1, 4), (2, 4), (3, 2), (4, 2))
    ],
    "_permutation_null_bits.py::_PACK_SRC": lambda s: [
        (f"{x}/{y} CAP={cap} B0={b0} CAPT={capt}", _fill(s, **{"{XT}": x, "{YT}": y}), (f"-DCAP={cap}", f"-DB0={b0}", f"-DCAPT={capt}", "-DWPT=8"))
        for x, y, cap, b0, capt in (("unsigned char", "int", 20, 0, 20), ("unsigned char", "unsigned char", 64, 32, 32), ("unsigned short", "int", 40, 0, 32), ("long long", "long long", 2, 0, 2))
    ],
    "_permutation_shuffle_cuda.py::_SRC_TIGHT": lambda s: [(c, _fill(s, **{"{DT}": c}), ()) for c in ("unsigned char", "short", "int", "long long")],
    "_family_maxt_cuda_bits.py::_SOURCE_V4": lambda s: [(f"{r} TC={tc}", _fill(s, **{"{REAL}": r, "{ACC}": "double"}), (f"-DTC={tc}",)) for r in _REAL_TYPES for tc in (1, 4, 12)],
    "_fe_accuracy_gate_kernel.py::_SRC_TEMPLATE": lambda s: [
        (
            f"{r} CALC={c}",
            _fill(s, **{"{REAL}": r, "{ACC}": "double", "{CALC}": c, "__MAXK__": "8", "__WARPS__": "8", "__MAXVA__": "8", "__BLOCK__": "256"}),
            ("-std=c++11",),
        )
        for r in _REAL_TYPES
        for c in _REAL_TYPES
    ],
    "_gpu_resident_fe.py::_PREWARP_TRANSFORM_SRC": lambda s: [
        (f"{x}->{r}", _fill(s, **{"{REAL}": r, "{XREAL}": x, "{ACC}": "double"}), ()) for x in _REAL_TYPES for r in _REAL_TYPES
    ],
    "_fe_batched_mi_mm_values.py::_MI_MM_FROM_VALUES_TEMPLATE": lambda s: [
        (f"{r}/{e}", _fill(s, **{"{REAL}": r, "{ACC}": "double", "{EDGE}": e}), ()) for r in _REAL_TYPES for e in _REAL_TYPES
    ],
    "_gpu_resident_discretize.py::_BIN_CODES_SRC": lambda s: [
        (f"{t}/edge double", _fill(s.replace("bin_codes_TYPENAME", f"bin_codes_{t}").replace("OUTTYPE", "int").replace("TYPE", t), **{"{EDGE}": "double"}), ())
        for t in _REAL_TYPES
    ],
    "_gpu_resident_discretize.py::_BIN_CODES_F32E_SRC": lambda s: [
        (o, s.replace("bin_codes_f32e_OUTNAME", "bin_codes_f32e_x").replace("OUTTYPE", o), ()) for o in ("signed char", "short", "int", "long long")
    ],
    "_fe_batched_qbin.py::_QBIN_CODER_TEMPLATE": lambda s: [
        (f"{r} out={o}", _fill(s, **{"{REAL}": r, "{OUT}": o, **{"{" + k + "}": v for k, v in _qbin_variants()[r].items()}}), ())
        for r in _REAL_TYPES
        for o in ("long long", "unsigned char")
    ],
    # the code dtypes of ``_batch_mi_noise_gate_bits._C_TYPES``: the gather / transpose kernels of the family gate and the Feistel shuffle are built once for the dtype of the codes they move
    "_family_columns_gather_cuda.py::_SRC": lambda s: [(dt, _fill(s, **{"{DT}": dt}), ()) for dt in ("signed char", "unsigned char", "short", "int", "long long")],
    "_cmi_cuda_gather.py::_SRC": lambda s: [(dt, _fill(s, **{"{DT}": dt}), ()) for dt in ("signed char", "unsigned char", "short", "unsigned short", "int")],
    "_cmi_cuda_gather.py::_SRC_B4": lambda s: [(dt, _fill(s, **{"{DT}": dt}), ()) for dt in ("signed char", "unsigned char")],
    "_dcd_pair_su_gpu.py::_SRC_TYPED": lambda s: [(dt, _fill(s, **{"{DT}": dt, "{ACC}": "double"}), ()) for dt in ("signed char", "unsigned char", "short", "unsigned short", "int")],
    "_permutation_shuffle_cuda.py::_SRC": lambda s: [(dt, _fill(s, **{"{DT}": dt}), ()) for dt in ("signed char", "unsigned char", "short", "int", "long long")],
    "_family_columns_dedupe_cuda.py::_SRC": lambda s: [(dt, _fill(s, **{"{DT}": dt}), ()) for dt in ("signed char", "unsigned char", "short", "int", "long long")],
    "_pair_mi_perm_cuda.py::_SRC": lambda s: [(f"KB={kb}", _fill(s, **{"{ACC}": "double"}), (f"-DKB={kb}",)) for kb in (1, 4, 8)],
    # the weighted root scan of the tied honest-null columns is built once per class count (``_kernel``: ``-DNC``, no fused multiply-add): a binary target, a few classes and the MDLP pseudo-class cap
    "_honest_null_weighted_gpu.py::_SOURCE": lambda s: [(f"NC={nc}", s, ("--fmad=false", f"-DNC={nc}")) for nc in (2, 3, 16)],
    # the device MDLP root screen is built once per label count (``_kernels``: ``-DNC`` up to ``MAX_CLASSES``, ``-DTHREADS`` the block width its shared
    # arrays are sized for)
    "_mdlp_edges_gpu.py::_SOURCE": lambda s: [
        (f"NC={nc}", s, (f"-DNC={nc}", f"-DTHREADS={_twin_const('discretization._mdlp_edges_gpu', '_THREADS')}"))
        for nc in (2, 3, int(_twin_const("discretization._mdlp_edges_gpu", "MAX_CLASSES")))
    ],
    # the coalesced accept scan over the precomputed tables, as the exact build and as the default cut-bar build (``_MODULE_PRE_CF``: ``ACCEPT_CUT_BAR``
    # defined in front)
    "_honest_null_accept_bits.py::_SRC_PRE_CO": lambda s: [
        (f"{r}{tag}", head + _fill(s, **{"{REAL}": r, "{ACC}": "double"}), ()) for r in _REAL_TYPES for tag, head in (("", ""), (" CUT_BAR", "#define ACCEPT_CUT_BAR 1\n"))
    ],
    "_pair_mi_perm_cuda_bin.py::_SRC": lambda s: [("default", _fill(s, **{"{ACC}": "double"}), ())],
    "_pair_mi_perm_cuda_bin.py::_SRC_LUT": lambda s: [("default", _fill(s, **{"{ACC}": "double"}), ())],
    # the warp-transform form is built once per permutations-a-pass (``_kernel_warp``): a cell over 2 lanes, 8, 32, and 32 lanes with 2 or 8 values each
    # the feature-major pair MI, version 2: the class count compiled in for a binary target (``NY`` 2) or read at run time (``NY`` 0)
    "_batch_pair_mi_cuda_fm.py::_PAIR_MI_FM_V2_SRC": lambda s: [(f"NY={ny}", _fill(s, **{"{ACC}": "double"}), (f"-DNY={ny}",)) for ny in (0, 2)],
    "_pair_mi_perm_cuda_bin.py::_SRC_WARP": lambda s: [(f"KB={kb}", _fill(s, **{"{ACC}": "double"}), (f"-DKB={kb}",)) for kb in (1, 3, 5, 6, 8)],
    # the label types of the encoded MDLP target (``_mdlp_gpu_presort._LABEL_CTYPE``): the unpack kernel is built once for the dtype of the labels
    "_mdlp_gpu_presort.py::_UNPACK_SRC": lambda s: [(dt, _fill(s, **{"{REAL}": "float", "{LAB}": dt}), ()) for dt in ("signed char", "unsigned char", "short", "unsigned short", "int", "unsigned int", "long long", "unsigned long long")],
    # the two same-type instances of the fused basis kernel and the widening one (a float32 column read into a double design, ``-DXIN_T=float``)
    "_basis_fused_gpu.py::_SRC": lambda s: [(r, _fill(s, **{"{REAL}": r}), ()) for r in _REAL_TYPES] + [("float->double", _fill(s, **{"{REAL}": "double"}), ("-DXIN_T=float",))],
    # the value, order and rank types ``_dense_rank_levels_gpu`` builds: float32 / double / integer rows through an int64 or int32 order into int32 ranks (4 items a thread) or int64 ids (8)
    "_dense_rank_levels_gpu.py::_SRC": lambda s: [
        (f"{t} order={i} out={o} items={k}", _fill(s, **{"{T}": t, "{I}": i, "{O}": o, "{ITEMS}": k}), ())
        for t, i, o, k in (
            ("float", "long long", "int", "4"),
            ("double", "long long", "int", "4"),
            ("float", "int", "int", "4"),
            ("long long", "long long", "long long", "8"),
            ("unsigned int", "long long", "long long", "8"),
        )
    ],
    # the code types ``_column_bounds_gpu`` builds the in-place column min / max for
    "_code_range_gpu.py::_SRC": lambda s: [(dt, _fill(s, **{"{CODE}": dt}), ()) for dt in ("signed char", "unsigned char", "short", "unsigned short", "int", "unsigned int", "long long")],
    "_column_bounds_gpu.py::_SRC": lambda s: [(dt, _fill(s, **{"{CODE}": dt}), ()) for dt in ("signed char", "unsigned char", "short", "unsigned short", "int", "long long")],
    "_fe_batched_cmi_groups.py::_SEG_COUNT_SRC": lambda s: [("default", _fill(s, **{"{XT}": "long long"}), ())],
    "_fe_batched_mi_cmi.py::_BATCHED_JOINT_ENTROPY_SRC": lambda s: [(xt, _fill(s, **{"{ACC}": "double", "{XT}": xt}), ()) for xt in ("long long", "unsigned char")],
    "_parity_gpu.py::_SRC": lambda s: [("default", _fill(s, **{"{ACC}": "double"}), ())],
    "_dcor_gpu.py::_SRC": lambda s: [("default", _fill(s, **{"{ACC}": "double"}), ())],
    "_hsic_gpu.py::_SRC": lambda s: [(r, _fill(s, **{"{REAL}": r, "{ACC}": "double", "EXPF": "expf" if r == "float" else "exp"}), ()) for r in _REAL_TYPES],
    "_pair_residual_gpu.py::_SRC": lambda s: [("default", _fill(s, **{"{ACC}": "double"}), ())],
    "_relaxmrmr_pair_gpu.py::_SRC": lambda s: [(ct, _fill(s, **{"{CT}": ct, "{ACC}": "double"}), ()) for ct in ("signed char", "int")],
    "_column_moments_fused_gpu.py::_SRC": lambda s: [
        (
            r,
            _fill(
                s,
                **{
                    "{REAL}": r,
                    "{BIG}": "3.402823466e38f" if r == "float" else "1.7976931348623157e308",
                    "{G}": str(_twin_const("_column_moments_fused_gpu", "DEFAULT_GROUP")),
                    "{MINB}": str(_twin_const("_column_moments_fused_gpu", "DEFAULT_MIN_BLOCKS")),
                },
            ),
            (),
        )
        for r in _REAL_TYPES
    ],
    "_parity_prep_gpu.py::_KERNEL_SRC": lambda s: [("float", _fill(s, **{"{REAL}": "float", "{ACC}": "double"}), ())],  # the one build the module makes
    "_fe_batched_cmi_groups.py::_SEG_XYZ_SRC": lambda s: [
        (f"{x}/{z}/{y}", _fill(s, **{"{XT}": x, "{ZT}": z, "{YT}": y}), ())
        for x, z, y in (("long long", "long long", "long long"), ("unsigned char", "short", "unsigned char"))
    ],
    "_fe_batched_cmi_groups.py::_SEG_XYZ_SMEM_SRC": lambda s: [
        (f"{x}/{z}/{y}", _fill(s, **{"{XT}": x, "{ZT}": z, "{YT}": y}), ())
        for x, z, y in (("long long", "long long", "long long"), ("unsigned char", "short", "unsigned char"))
    ],
    "_mrmr_degenerate_scan_gpu.py::_SRC": lambda s: [
        (
            r,
            _fill(
                s,
                **{
                    "{REAL}": r,
                    "{INF}": "__int_as_float(0x7f800000)" if r == "float" else "__longlong_as_double(0x7ff0000000000000LL)",
                    "{BITS}": "__float_as_uint" if r == "float" else "__double_as_longlong",
                },
            ),
            (),
        )
        for r in _REAL_TYPES
    ],
    "_rolling_window_gpu.py::_SRC": lambda s: [(tt, _fill(s, **{"{TT}": tt, "{ACC}": "double"}), ()) for tt in ("long long", "double")],
    "_cupy_polynom_optimizer.py::_BF_SRC": lambda s: [(r, _fill(s, **{"{REAL}": r, "{ATAN2}": "atan2f" if r == "float" else "atan2", "{LOG}": "logf" if r == "float" else "log", "{FABS}": "fabsf" if r == "float" else "fabs"}), ("--fmad=false",)) for r in _REAL_TYPES],
    "_fe_batched_mi.py::_MI_FROM_CODES_TILE_SRC": lambda s: [(ct, _fill(s, **{"{ACC}": "double", "{CT}": ct}), ()) for ct in ("long long", "unsigned char")],
    "_extra_fe_families_dispersion_resident.py::_COLUMN_SRC": lambda s: [(f"{r}->{e}", _fill(s, **{"{REAL}": r, "{EDGE}": e, "{FABS}": "fabsf" if r == "float" else "fabs"}), ()) for r in _REAL_TYPES for e in _REAL_TYPES],
    "_fe_pure_form_retention_gpu_resident.py::_GRAM_SRC": lambda s: [("default", _fill(s, **{"{ACC}": "double"}), ())],
    "_extra_fe_families_dispersion_resident.py::_CODES_SRC": lambda s: [(r, _fill(s, **{"{REAL}": r, "{EDGE}": "double"}), ()) for r in _REAL_TYPES],
    "_gpu_resident_operand_build.py::_BATCH_UNARY_TEMPLATE": lambda s: [(r, _fill(s, **{"{REAL}": r, "{EDGE}": "float"}), ()) for r in _REAL_TYPES],
    "_extra_basis_resident.py::_BSPLINE_SRC": lambda s: [(r, _fill(s, **{"{REAL}": r, "{ACC}": "double"}), ("--fmad=false",)) for r in _REAL_TYPES],
    "_order_stats_gpu.py::_SRC": lambda s: [("default", _fill(s, **{"{ACC}": "double"}), ())],
    "_fleuret_confirm_gpu.py::_SRC": lambda s: [(ct, _fill(s, **{"{CODE}": ct, "{ACC}": "double"}), ()) for ct in ("unsigned char", "short", "int")],
    "_grouped_quantile_gpu.py::_SRC": lambda s: [("float", _fill(s, **{"{REAL}": "float", "{ACC}": "double"}), ())],
    "_bin_fingerprint_gpu.py::_SRC": lambda s: [(c, s.replace("CT_", c), ()) for c in ("signed char", "short", "int", "long long")],
    "_gpu_resident_rank_bin.py::_RANK_CODES_SRC": lambda s: [(r, s.replace("VT_", r), ()) for r in _REAL_TYPES],
    "_usability_greedy_clf_batched.py::_FUSED_SRC": lambda s: [(r, s.replace("VT_", r), ()) for r in _REAL_TYPES],
    # production fills OUT_T from the value dtype and the {REAL} that its own gather reads with "double" (see the RawKernel call site)
    "_binned_numeric_agg_resident.py::_OOF_GATHER_MULTI_SRC": lambda s: [(r, _fill(s.replace("OUT_T", r), **{"{REAL}": "double"}), ()) for r in _REAL_TYPES],
    "_ksg_cd_gpu.py::_SRC": lambda s: [(f"{r} {ct}", _fill(s, **{"{REAL}": r, "{ACC}": "double", "{CT}": ct}), ()) for r in _REAL_TYPES for ct in ("int", "signed char")],
    "_meta_fingerprint_gpu.py::_SRC": lambda s: [(r, _fill(s, **{"{REAL}": r, "{ACC}": "double"}), ()) for r in _REAL_TYPES],
    "_cmim_min_gpu.py::_SRC": lambda s: [(ct, _fill(s, **{"{XT}": ct, "{ACC}": "double"}), ()) for ct in ("short", "unsigned char")],
    "_hinge_precheck_gpu.py::_SRC": lambda s: [(r, _fill(s, **{"{REAL}": r, "{ACC}": "double"}), ()) for r in _REAL_TYPES],
    "_gain_stats_codes_gpu.py::_SRC": lambda s: [(r, _fill(s, **{"{REAL}": r, "{EDGE}": "double", "{CODE}": "unsigned char"}), ()) for r in _REAL_TYPES],
    "_synergy_combo_gpu.py::_SRC": lambda s: [(ct, _fill(s, **{"{CT}": ct, "{ACC}": "double"}), ()) for ct in ("signed char", "int")],
    "_added_information_gpu.py::_SRC": lambda s: [(ct, _fill(s, **{"{CT}": ct, "{ACC}": "double"}), ()) for ct in ("signed char", "int")],
    "_residual_rescue_gpu.py::_SCORE_SRC": lambda s: [(qt, _fill(s, **{"{QT}": qt, "{ACC}": "double"}), ()) for qt in ("signed char", "int")],
    "_lof_gpu.py::_SRC": lambda s: [
        (f"{r} k={k} p={p}", _fill(s, **{"{REAL}": r, "{ACC}": "double", "{K}": str(k), "{P}": str(p), "{SINGLE_FILTER}": "1" if r == "float" else "0"}), ()) for r in _REAL_TYPES for k, p in ((20, 3), (64, 16))
    ],
    "_modular_codes_gpu.py::_SRC": lambda s: [(t, _define(SRC_T=t) + _fill(s, **{"{REAL}": "float", "{ACC}": "double"}), ()) for t in _REAL_TYPES],
    "_family_maxt_counts_device.py::_SRC": lambda s: [("MAXC=64", _fill(s, **{"MAXC": "64"}), ())],
    "_permutation_null_joint_kernel.py::_SRC": lambda s: [
        (f"{x}/{y}", _fill(s, **{"{XT}": x, "{YT}": y}), ()) for x, y in (("short", "signed char"), ("long long", "int"), ("unsigned char", "unsigned char"))
    ],
    "_permutation_null_joint_kernel.py::_SRC_V2": lambda s: [
        (f"{x}/{y}/G={g}/VEC={v}", _fill(s, **{"{XT}": x, "{YT}": y}), (f"-DG={g}", f"-DVEC={v}", "--maxrregcount=32"))
        for x, y, g, v in (("unsigned char", "unsigned char", 4, 1), ("short", "signed char", 4, 0), ("unsigned short", "unsigned char", 1, 0))
    ],
    "_null_max_perm_gpu.py::_SRC": lambda s: [(x, _fill(s, **{"{XT}": x, "{REAL}": "float", "{ACC}": "double"}), ()) for x in _REAL_TYPES],
    "_offset_product_gpu.py::_SRC": lambda s: [("default", _fill(s, **{"__NSUB__": "2000", "__NF__": "8", "__THREADS__": "256", "{ACC}": "double"}), ())],
    "_orthogonal_univariate_fe/_extra_basis_fourier_cuda.py::_SRC": lambda s: [
        (r, _fill(s, **{"{MUL_RN}": "__fmul_rn" if r == "float" else "__dmul_rn", "{REAL}": r, "{ACC}": "double"}), ()) for r in _REAL_TYPES
    ],
    "_orthogonal_univariate_fe/_fourier_batch_gpu.py::_SRC_TEMPLATE": lambda s: _both_real(s.replace("@VARIANCE_FLOOR@", "1e-12")),
    "_orthogonal_univariate_fe/_fourier_fused_gpu.py::_SRC_TEMPLATE": lambda s: _both_real(s.replace("@VARIANCE_FLOOR@", "1e-12")),
    "_orthogonal_xi_gpu.py::_SRC": lambda s: [(r, _fill(s, **{"{REAL}": r, "{ACC}": "double", "{WIDE}": "double"}), ()) for r in _REAL_TYPES],
    # every (element, column-mean) pair _MODULES_BY_REAL builds
    "_abs_corr_tiled_gpu.py::_SRC": lambda s: [(f"{r} mu={m}", _fill(s, **{"{REAL}": r, "{MU}": m, "{ACC}": "double"}), ()) for r in _REAL_TYPES for m in _REAL_TYPES],
    # every (input, output) pair _MODULES builds: the deviations are written in the criterion dtype
    "_absdev_transpose_gpu.py::_SRC": lambda s: [(f"{r}->{o}", _fill(s, **{"{REAL}": r, "{OUT}": o}), ()) for r in _REAL_TYPES for o in _REAL_TYPES],
    # one bit-copy kernel per element width (_SCATTER_TYPES), named after its type as kernel() names it
    "_device_row_split.py::_SCATTER_SRC": lambda s: [
        (t, s.replace("scatter_rows_{T}", "scatter_rows_" + t.replace(" ", "_")).replace("{T}", t), ())
        for t in ("unsigned char", "unsigned short", "unsigned int", "unsigned long long")
    ],
    "_column_scan.py::_KERNEL_SRC": lambda s: [(c, _fill(s, **{"{T}": c}), ()) for c in ("float", "double")],
    "_column_scan.py::_VAR_KERNEL_SRC": lambda s: [(c, _fill(s, **{"{T}": c}), ()) for c in ("float", "double")],
    "_occupied_joint_k_gpu.py::_SRC": lambda s: [("default", s.replace("MAXC", "12288"), ())],
    "_pair_usability_fused.py::_SRC": _pair_usability_variants,
    "discretization/_partition_codes_gpu.py::_CODES_SRC": lambda s: [(t, s.replace("CODE_T", t), ()) for t in ("signed char", "short", "int", "long long")],
    "discretization/_partition_codes_gpu.py::_CODES_RM_SRC": lambda s: [(t, s.replace("CODE_T", t), ()) for t in ("signed char", "short", "int", "long long")],
    # the second quantile select kernel, built once per shared-histogram size (``_kernel_v2``: 4096 ints up to the narrow rank count, else 8192)
    "discretization/_quantile_select_gpu.py::_SRC_V2": lambda s: [(f"SHN={shn}", s.replace("SHN", str(shn)), ("--std=c++14",)) for shn in (4096, 8192)],
    "discretization/_quantile_select_gpu.py::_SRC_V3": lambda s: [(f"SHN={shn}", s.replace("SHN", str(shn)), ("--std=c++14",)) for shn in (4096, 8192)],
    "_quantile_codes_gpu.py::_SRC": lambda s: [(r, _fill(s, **{"{REAL}": r, "{TAG}": "f32" if r == "float" else "f64"}), ()) for r in _REAL_TYPES],
    "_gpu_resident_basis_kernel_src.py::_ROBUST_SCALE_COMBINE_SRC": lambda s: [(f"{r} STAT={t}", _fill(s, **{"{REAL}": r, "{ACC}": "double", "{STAT}": t}), ()) for r in _REAL_TYPES for t in _REAL_TYPES],
    "_gpu_resident_basis_kernel_src.py::_HEAVY_TAIL_STATS_TILED_SRC": lambda s: [(f"{r} STAT={t}", _fill(s, **{"{REAL}": r, "{ACC}": "double", "{STAT}": t}), ()) for r in _REAL_TYPES for t in _REAL_TYPES],
    "_quantile_codes_gpu.py::_EDGES_SRC": lambda s: [(r, _fill(s, **{"{REAL}": r, "{TAG}": "f32" if r == "float" else "f64"}), ()) for r in _REAL_TYPES],
    "discretization/_discretization_cuda.py::_SEARCHSORTED_RIGHT_2D_TEMPLATE": lambda s: [
        (r, _fill(s, **{"{REAL}": r, "{ACC}": "double", "{EDGE}": "double"}), ()) for r in _REAL_TYPES
    ],
    "hermite_fe/_als_fused_gpu.py::_SRC": lambda s: [
        (f"{r} D={d}", _fill(s, **{"{REAL}": r, "{ACC}": "double"}), (f"-DD={d}", f"-DNACC={d * (d + 1) // 2 + d}")) for r in _REAL_TYPES for d in (3, 8)
    ],
    "hermite_fe/_als_kernels_gpu.py::_SRC": lambda s: [
        (f"{r} D={d}", _fill(s, **{"{REAL}": r, "{ACC}": "double"}), (f"-DD={d}", f"-DNACC={d * (d + 1) // 2 + d}")) for r in _REAL_TYPES for d in (3, 8)
    ],
    "../shap_proxied_fs/_shap_proxy_treeshap_gpu.py::_KERNEL_SRC": lambda s: [
        (f"{r} depth 6", _fill(_define(MAXW=8, MAXSP=28) + s, **{"{REAL}": r, "{ACC}": r}), ()) for r in _REAL_TYPES
    ],
    "../shap_proxied_fs/_shap_proxy_treeshap_table_gpu.py::_KERNEL_SRC": lambda s: [
        (r, _fill(_define(MAXSP=24) + s, **{"{REAL}": r, "{ACC}": r}), ()) for r in _REAL_TYPES
    ],
    "../shap_proxied_fs/_shap_proxy_treeshap_table_gpu.py::_PREORDER_SRC": lambda s: [
        (r, _fill(_define(MAXD=8) + s, **{"{REAL}": r, "{ACC}": r}), ()) for r in _REAL_TYPES
    ],
    "../shap_proxied_fs/_shap_proxy_treeshap_interactions_table_gpu.py::_KERNEL_SRC": lambda s: [
        (r, _fill(_define(MAXSP=24, STACK_SHARED=0) + s, **{"{REAL}": r, "{ACC}": r}), ()) for r in _REAL_TYPES
    ],
    "../shap_proxied_fs/_shap_proxy_treeshap_interactions_gpu.py::_KERNEL_SRC": lambda s: [
        (
            "depth 6",
            _fill(_define(MAXW=8, MAXLVL=9, MAXP=16) + _str_constant("feature_selection/shap_proxied_fs/_shap_proxy_treeshap_interactions_gpu.py", "_DEVICE_SRC") + s, **{"{REAL}": "float", "{ACC}": "double"}),
            (),
        )
    ],
}


def _modular_rank_reduces(template_name: str) -> list:
    """The reduction fragments a pairwise-modular-rank template is built with in production (versions 1 and 2 of ``_KERNEL_TEMPLATE``); the other templates have no fragment slot."""
    if template_name != "_KERNEL_TEMPLATE":
        return [("", "")]
    rel = "feature_selection/filters/_pairwise_modular_rank_gpu.py"
    return [("reduce_v1", _str_constant(rel, "_REDUCE_V1")), ("reduce_v2", _str_constant(rel, "_REDUCE_V2"))]


for _name, _bits in (
    ("_KERNEL_TEMPLATE", ("", "__launch_bounds__(128, MLF_THREADS_PER_SM / 128)")),
    ("_KERNEL_V4_TEMPLATE", ("", "__launch_bounds__(128, MLF_THREADS_PER_SM / 128)")),
    ("_KERNEL_V7_TEMPLATE", ("__launch_bounds__(128, MLF_THREADS_PER_SM / 128)",)),
):
    _RECIPES[f"_pairwise_modular_rank_gpu.py::{_name}"] = lambda s, _b=_bits, _n=_name: [
        (f"bounds={b or 'none'} {w} {rname}", _fill(s, **{"__BOUNDS__": b, "__COLT__": w, "__REDUCE__": rtext, "{REAL}": "float", "{ACC}": "double"}), ())
        for b in _b
        for w in ("int", "long long")
        for rname, rtext in _modular_rank_reduces(_n)
    ]


def _default_variant(src: str) -> list:
    """Sources with only ``{REAL}``/``{ACC}``/thread-count placeholders: one build per value type."""
    if "{REAL}" in src:
        return _both_real(src, **{"%THREADS%": "256", "%BLOCK%": "256"})
    return [("default", _fill(src, **{"{ACC}": "double", "%THREADS%": "256", "%BLOCK%": "256"}), ())]


def _arch_header() -> str:
    """The shared threads-per-SM macro header, put in front of every kernel as production does for the kernels that use it."""
    return _str_constant("feature_selection/filters/_kernel_arch_macros.py", "ARCH_THREADS_HEADER")


def all_variants() -> list:
    """Every production kernel as ``KernelVariant`` objects, in a stable order."""
    out = []
    for key, src in sorted(_kernel_constants().items()):
        recipe: Callable | None = next((fn for suffix, fn in _RECIPES.items() if key.endswith(suffix) or key.endswith(suffix.lstrip("./"))), None)
        for label, text, options in (recipe(src) if recipe else _default_variant(src)):
            out.append(KernelVariant(key, label, _arch_header() + text, tuple(options)))
    out.extend(_elementwise_variants())
    # This runs when the test module is imported: the variants are plain strings, so the trees parsed to find them must not stay for the whole session.
    clear_parse_cache()
    return out


def _elementwise_variants() -> list:
    """The ``cupy.ElementwiseKernel`` and ``cupy.ReductionKernel`` builds (see ``_offline_elementwise_sources``); none when cupy is not importable (the NVRTC tests skip then as well)."""
    try:
        from _offline_elementwise_sources import include_options, kernel_builds

        includes = include_options()
        return [KernelVariant(f"mlframe/{key}", label, text, includes + tuple(options)) for key, label, text, options in kernel_builds()]
    except ImportError:
        return []


def leftover_placeholders(variant: KernelVariant) -> list:
    """Placeholders still present in the source text; they must be resolved by a recipe, never skipped."""
    return sorted(set(_PLACEHOLDER_RE.findall(variant.source)) - {"__CUDA_ARCH__", "__LINE__", "__FILE__", "__VA_ARGS__"})
