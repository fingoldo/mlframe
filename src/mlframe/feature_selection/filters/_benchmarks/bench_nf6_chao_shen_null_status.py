"""Evidence for critique N-F6: is the Chao-Shen (CS) MI estimator matched by its permutation null?

N-F1 was a real bug because the permutation null used plug-in while the observed statistic used Miller-Madow.
For CS the live dispatch is: ``set_mi_chao_shen`` is wired by MRMR.fit (``_mrmr_class.py`` / ``_mrmr_class_fit_helpers.py``), and both
``mi_or_su`` and ``mi_or_su_from_classes`` (used by the permutation relevance gate) route to the CS kernel when ``use_mi_chao_shen()``.

This script exercises that live dispatch: it toggles ``set_mi_chao_shen`` and scores an observed pair and a permuted-target null draw through
the same dispatcher, so any observed-vs-null estimator mismatch would show as the null staying plug-in while the observed value moves.

Run:
  python -m mlframe.feature_selection.filters._benchmarks.bench_nf6_chao_shen_null_status
"""
import numpy as np


def _demo_chao_shen_is_standalone():
    from mlframe.feature_selection.filters._chao_shen import chao_shen_mi
    from mlframe.feature_selection.filters.info_theory._class_mi_kernels import compute_mi_from_classes

    rng = np.random.default_rng(0)
    n, kx = 2000, 8
    x = rng.integers(0, kx, n).astype(np.int32)
    y = np.where(rng.random(n) < 0.2, x % 2, rng.integers(0, 2, n)).astype(np.int32)
    fx = np.bincount(x, minlength=kx).astype(np.float64) / n
    fy = np.bincount(y, minlength=2).astype(np.float64) / n
    plugin = compute_mi_from_classes(x, fx, y, fy, dtype=np.int32)
    cs = chao_shen_mi(x, y)
    print(f"standalone estimators: plug-in MI={plugin:.5f}  chao_shen MI={cs:.5f}  (CS is a direct call, not routed through any null)")


def _demo_chao_shen_follows_live_dispatch():
    """Show that toggling ``set_mi_chao_shen`` reroutes the observed score AND the permutation null through the same estimator."""
    from mlframe.feature_selection.filters.info_theory._class_mi_kernels import mi_or_su_from_classes
    from mlframe.feature_selection.filters.info_theory._state_and_dispatch import set_mi_chao_shen, use_mi_chao_shen

    rng = np.random.default_rng(0)
    n, kx = 2000, 8
    x = rng.integers(0, kx, n).astype(np.int32)
    y = np.where(rng.random(n) < 0.2, x % 2, rng.integers(0, 2, n)).astype(np.int32)
    fx = np.bincount(x, minlength=kx).astype(np.float64) / n
    fy = np.bincount(y, minlength=2).astype(np.float64) / n
    y_perm = rng.permutation(y)  # permutation null draw: relevance gate scores it through the same dispatcher as the observed value
    try:
        for active in (False, True):
            set_mi_chao_shen(active)
            obs = mi_or_su_from_classes(x, fx, y, fy, dtype=np.int32)
            null = mi_or_su_from_classes(x, fx, y_perm, fy, dtype=np.int32)
            print(f"use_mi_chao_shen()={use_mi_chao_shen()!s:5s} observed MI={obs:.5f}  null-draw MI={null:.5f}  (same dispatcher for both)")
    finally:
        set_mi_chao_shen(False)


if __name__ == "__main__":
    _demo_chao_shen_is_standalone()
    print()
    _demo_chao_shen_follows_live_dispatch()
