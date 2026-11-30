"""DBSCAN clustering demo/utility: run+plot a DBSCAN clustering with optional external metrics and printed cluster membership."""

from __future__ import annotations

import logging
from typing import Any, Sequence, Optional, cast
import numpy as np
from sklearn.cluster import DBSCAN

logger = logging.getLogger(__name__)

def _silhouette_without_noise(X, labels):
    """Silhouette over the clustered points only: DBSCAN noise (label -1) is not one cluster, so it is excluded (26-F15).

    Returns None when fewer than two real clusters remain, where the silhouette is undefined.
    """
    from sklearn import metrics

    labels = np.asarray(labels)
    keep = labels != -1
    if np.unique(labels[keep]).size < 2:
        return None
    return metrics.silhouette_score(np.asarray(X)[keep], labels[keep])


def list_cluster_members(labels: Sequence, true_lables: Sequence) -> None:
    """Print, for each non-negative cluster id in ``labels``, the list of ``true_lables`` entries assigned to it."""
    labels_arr = np.asarray(labels)
    if labels_arr.size == 0:
        return  # max([]) would raise; no clusters to list.
    for group in range(int(labels_arr.max()) + 1):
        print([true_lables[i] for i in np.where(labels_arr == group)[0]])  # noqa: T201 -- interactive display utility, this IS the function's job

def _log_cluster_metrics(X: Any, labels: Any, true_labels: Optional[Sequence]) -> None:
    """Log silhouette (noise excluded) and, when ground-truth labels exist, the supervised clustering scores."""
    from sklearn import metrics

    _sil = _silhouette_without_noise(X, labels)
    if _sil is not None: logger.info("Silhouette Coefficient: %0.3f", _sil)
    if true_labels is not None:
        logger.info("Homogeneity: %0.3f", metrics.homogeneity_score(true_labels, labels))
        logger.info("Completeness: %0.3f", metrics.completeness_score(true_labels, labels))
        logger.info("V-measure: %0.3f", metrics.v_measure_score(true_labels, labels))
        logger.info("Adjusted Rand Index: %0.3f", metrics.adjusted_rand_score(true_labels, labels))
        logger.info("Adjusted Mutual Information: %0.3f", metrics.adjusted_mutual_info_score(true_labels, labels))


def clusterize(X:Optional[Any]=None,true_labels:Optional[Sequence]=None,clusterizer:Optional[Any]=None,dim_reducer:Optional[Any]=None,
               show_plot:Optional[bool]=True,show_metrics:Optional[bool]=True,list_members:Optional[bool]=True,title:Optional[str]=None) -> np.ndarray:
    """Fit a (DBSCAN by default) clusterizer on ``X`` (optionally after ``dim_reducer`` + standardization), log clustering-quality metrics, render a scatter plot of the clusters, and return the cluster labels. Generates a synthetic 3-blob dataset when ``X`` is not given (demo/exploratory use)."""

    from sklearn.datasets import make_blobs
    from sklearn.preprocessing import StandardScaler

    if X is None:
        # Generate sample data
        centers = [[1, 1], [-1, -1], [1, -1]]
        X, true_labels = make_blobs(n_samples=750, centers=centers, cluster_std=0.4, random_state=0)

    if dim_reducer:X= dim_reducer.fit_transform(X)
    X = StandardScaler().fit_transform(X)

    # #############################################################################
    # Compute DBSCAN
    if clusterizer is None: clusterizer=DBSCAN(eps=0.8, min_samples=3)
    db = clusterizer.fit(X)
    core_samples_mask = np.zeros_like(db.labels_, dtype=bool)
    # Only DBSCAN/OPTICS expose core samples; for other estimators (KMeans, ...) every point is treated as core (36-F5).
    _core = getattr(db, "core_sample_indices_", None)
    if _core is None:
        core_samples_mask[:] = True
    else:
        core_samples_mask[_core] = True
    labels = db.labels_

    # Number of clusters in labels, ignoring noise if present.
    n_clusters_ = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise_ = list(labels).count(-1)

    logger.info("Estimated number of clusters: %d", n_clusters_)
    logger.info("Estimated number of noise points: %d", n_noise_)
    if show_metrics:
        _log_cluster_metrics(X, labels, true_labels)

    # #############################################################################
    # Plot result
    if show_plot:
        import matplotlib.pyplot as plt

        # Build an explicit fig/ax and close it: library code must not leak figures nor block on plt.show().
        fig, ax = plt.subplots()

        # Black removed and is used for noise instead.
        unique_labels = set(labels)
        colors = [plt.cm.Spectral(each) for each in np.linspace(0, 1, len(unique_labels))]  # type: ignore[attr-defined]  # matplotlib colormap accessor missing from stubs
        for k, col in zip(unique_labels, colors):
            if k == -1:
                # Black used for noise.
                col = [0, 0, 0, 1]

            class_member_mask = labels == k

            xy = X[class_member_mask & core_samples_mask]
            ax.plot(xy[:, 0], xy[:, 1], "o", markerfacecolor=tuple(col), markeredgecolor="k", markersize=14)

            xy = X[class_member_mask & ~core_samples_mask]
            ax.plot(xy[:, 0], xy[:, 1], "o", markerfacecolor=tuple(col), markeredgecolor="k", markersize=6)

        if title:
            ax.set_title(title)
        else:
            ax.set_title("Estimated number of clusters: %d" % n_clusters_)
        if true_labels is not None:
            for i in range(len(true_labels)):
                ax.annotate(true_labels[i], (X[i, 0], X[i, 1]))
        ax.axis("off")
        # plt.show() actually renders under an interactive backend (blocks until the window is closed) and
        # is a harmless no-op under a non-interactive backend like Agg (just logs a warning) -- either way
        # this is what "render a scatter plot" in the docstring means. The figure was previously closed
        # without ever being shown, saved, or returned, so the default show_plot=True call produced no
        # visible or persisted output at all. Still close it afterward so repeated calls don't leak figures.
        plt.show()
        plt.close(fig)

        if true_labels is not None:
            if list_members: list_cluster_members(labels,true_labels)

    return cast(np.ndarray, labels)


__all__ = ["list_cluster_members", "clusterize"]
