"""GPU twin of ``_mdlp_honest_bycol_njit._mi_from_joint``: the plug-in MI of a joint count matrix over n rows.

The kernel is shared with ``_mah_twin_gpu``; this module re-exports ``mi_from_joint_dev`` so both host modules use one implementation.
"""

from ._mah_twin_gpu import mi_from_joint_dev

__all__ = ["mi_from_joint_dev"]
