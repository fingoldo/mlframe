"""Cross-package API of ``mlframe.feature_selection.filters.info_theory``: the helpers other packages may import, under public names.

The implementations stay in their (private) home modules; code outside ``mlframe.feature_selection.filters.info_theory`` imports them from here, so a
helper can move inside the package without breaking its users, and the private-import gate stays meaningful.
"""

from ._batch_kernel_selection import (
    select_batch_mi_kernel,
)
from ._batch_kernels import (
    check_joint_cardinality,
    joint_cardinality_cap,
)
from ._cmi_resident_cache import (
    _host_codes_for_upload as host_codes_for_upload,
    _widen_on_device as widen_on_device,
)
from ._cmi_cuda import (
    _cmi_forder_view as cmi_forder_view,
    _cpu_cmi_loop_parallel as cpu_cmi_loop_parallel,
    clear_cmi_resident_cache,
    conditional_mi_batched_dispatch,
    reset_cmi_gpu_circuit_breaker,
)
from ._cmi_cuda_gather import gather_applies, gathered_candidates
from ._group_mi import (
    group_blocked_mi,
    group_leak_verdict,
    group_relevance_mi,
    prepare_group_segments,
)
from ._class_encoding import merge_vars
from ._entropy_kernels import _entropy_x_onto_classes as entropy_x_onto_classes, entropy
from ._state_and_dispatch import (
    get_group_mi,
    set_group_mi,
)

from . import _state_and_dispatch as state_and_dispatch

from ._reject_count import reject_count
from ._class_mi_kernels_ktc import compute_relevance_score_auto, weighted_class_freqs_auto
from ._entropy_kernels_ktc import entropy_auto, entropy_miller_madow_auto
from ._joint_entropy_ktc import joint_entropy_2var_auto

__all__ = [
    "compute_relevance_score_auto",
    "entropy_auto",
    "entropy_miller_madow_auto",
    "joint_entropy_2var_auto",
    "weighted_class_freqs_auto",
    "check_joint_cardinality",
    "clear_cmi_resident_cache",
    "cmi_forder_view",
    "conditional_mi_batched_dispatch",
    "cpu_cmi_loop_parallel",
    "entropy",
    "entropy_x_onto_classes",
    "gather_applies",
    "gathered_candidates",
    "get_group_mi",
    "group_blocked_mi",
    "group_leak_verdict",
    "group_relevance_mi",
    "host_codes_for_upload",
    "joint_cardinality_cap",
    "merge_vars",
    "prepare_group_segments",
    "reject_count",
    "reset_cmi_gpu_circuit_breaker",
    "select_batch_mi_kernel",
    "set_group_mi",
    "state_and_dispatch",
    "widen_on_device",
]
