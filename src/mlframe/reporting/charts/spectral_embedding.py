"""Spectral graph embedding: lay a graph out by its Laplacian Fiedler eigenvectors (PZAD Spectral Graph Theory, visual).

``mlframe.feature_engineering.graph_spectral_features`` fingerprints a whole graph by its Laplacian spectrum. The same
Laplacian's low-frequency EIGENVECTORS give a natural 2-D layout: the 2nd and 3rd smallest-eigenvalue eigenvectors (the
Fiedler vector and the next) place tightly-connected nodes near each other, so a graph with two communities visibly splits
into two clusters. This chart reuses that eigen code path (the combinatorial Laplacian ``diag(deg) - A`` built via the FE
module's ``_dense_adjacency``) and exposes the eigenvector layout the FE descriptor does not.

The eigensolve is the cost: dense ``numpy.linalg.eigh`` is O(n^3), fine for the small graphs typical of graph
classification. For large graphs only the 3 smallest eigenvectors are needed, so ``scipy.sparse.linalg.eigsh(k=3,
which='SA')`` on the sparse Laplacian is used above ``_DENSE_MAX_NODES`` when SciPy is available (k-smallest, not a full
dense decomposition).
"""

from __future__ import annotations

from typing import Any

import logging

import numpy as np

from mlframe.reporting.colors import LINE_PALETTE, line_color
from mlframe.reporting.spec import AnnotationPanelSpec, FigureSpec, NetworkPanelSpec

logger = logging.getLogger(__name__)

# Above this node count a full dense O(n^3) eigendecomposition is wasteful when only 3 eigenvectors are needed; route to
# the sparse k-smallest ARPACK solver when SciPy is present (falls back to dense otherwise).
_DENSE_MAX_NODES: int = 500
# Hard ceiling for the DENSE fallback after the sparse solver failed: n x n adjacency + Laplacian is 16*n^2 bytes (8k nodes = 1 GB).
_DENSE_FALLBACK_MAX_NODES: int = 8_000


# An eigenvalue below this counts as zero when counting connected components: the Laplacian's zero eigenvalue has
# multiplicity equal to the component count, and ARPACK returns it as a small positive/negative number.
_ZERO_EIGENVALUE_TOL: float = 1e-8


def _laplacian_smallest_eigenvectors(n_nodes: int, edges, k: int = 3):
    """Return ``(eigvals, eigvecs)`` for the ``k`` smallest eigenvalues of the combinatorial Laplacian ``diag(deg) - A``.

    Reuses the FE module's ``_dense_adjacency`` so the graph is built identically to ``graph_spectral_features``.
    """
    kk = min(k, n_nodes)
    if n_nodes > _DENSE_MAX_NODES:
        try:
            from scipy.sparse import coo_matrix, diags
            from scipy.sparse.linalg import eigsh

            e = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
            src, dst = e[:, 0], e[:, 1]
            ones = np.ones(src.size, dtype=np.float64)
            # Symmetric adjacency straight from the edge list -- the dense (n, n) intermediate this branch used to
            # allocate is what it exists to avoid.
            adj = coo_matrix((np.concatenate([ones, ones]), (np.concatenate([src, dst]), np.concatenate([dst, src]))), shape=(n_nodes, n_nodes)).tocsr()
            deg_sp = np.asarray(adj.sum(axis=1)).ravel()
            lap = (diags(deg_sp) - adj).tocsr()
            k_eff = min(kk, n_nodes - 1)
            # Shift-invert just below zero converges where plain "SA" on a Laplacian often does not (its smallest eigenvalues cluster at 0); the
            # shifted matrix is positive definite, so the factorisation exists. Plain SA stays as the second attempt (audit 38-F12).
            for solver_kw in ({"sigma": -1e-3, "which": "LM"}, {"which": "SA"}):
                try:
                    vals, vecs = eigsh(lap, k=k_eff, **solver_kw)
                except Exception as exc:
                    logger.warning("sparse eigsh(%s) failed on a %d-node graph (%s: %s)", solver_kw, n_nodes, type(exc).__name__, exc)
                    continue
                order = np.argsort(vals)
                return vals[order], vecs[:, order]
        except ImportError as e:  # SciPy absent -> dense path below  # nosec B110
            logger.debug("scipy sparse unavailable, using dense eigh: %s", e)
        if n_nodes > _DENSE_FALLBACK_MAX_NODES:
            raise ValueError(
                f"spectral_layout: the sparse eigensolver failed or is unavailable and a dense eigendecomposition of {n_nodes:,} nodes "
                f"(> {_DENSE_FALLBACK_MAX_NODES:,}) would need O(n^2) memory and O(n^3) time; subsample the graph"
            )
        logger.warning("spectral_layout: falling back to a dense %d-node eigendecomposition after the sparse solver failed", n_nodes)

    from mlframe.feature_engineering.shared import dense_adjacency as _dense_adjacency

    A = _dense_adjacency(n_nodes, np.asarray(edges), None)
    deg = A.sum(axis=1)
    L = np.diag(deg) - A
    L = 0.5 * (L + L.T)  # symmetrize against FP drift so eigh/eigsh see an exactly-symmetric operator
    vals, vecs = np.linalg.eigh(L)
    return vals[:kk], vecs[:, :kk]


def spectral_layout(n_nodes: int, edges: Any, *, seed: int = 0) -> np.ndarray:
    """2-D spectral coordinates ``(n_nodes, 2)`` from the 2nd and 3rd smallest Laplacian eigenvectors.

    Handles disconnected / tiny graphs gracefully: missing higher eigenvectors leave a zero coordinate, and a fully
    degenerate layout (all coordinates collapsed, e.g. an edgeless graph) gets a small deterministic jitter so nodes
    remain distinguishable instead of stacking on one point.
    """
    if n_nodes < 1:
        raise ValueError("spectral_layout: require n_nodes >= 1.")
    vals, vecs = _laplacian_smallest_eigenvectors(n_nodes, edges, k=3)
    n_components = int(np.sum(np.asarray(vals) < _ZERO_EIGENVALUE_TOL))
    if n_components > 1:
        logger.warning(
            "spectral_layout: the graph has %d connected components (algebraic connectivity %.3g), so the zero "
            "eigenvalue is %d-fold degenerate and eigenvectors 2-3 are an ARBITRARY basis of that null space -- "
            "the layout separates the components but carries no within-component meaning.",
            n_components, float(vals[1]) if len(vals) > 1 else float("nan"), n_components,
        )
    coords = np.zeros((n_nodes, 2), dtype=np.float64)
    if vecs.shape[1] >= 2:
        coords[:, 0] = vecs[:, 1]
    if vecs.shape[1] >= 3:
        coords[:, 1] = vecs[:, 2]
    # Eigenvector SIGN is solver-dependent, so the dense and sparse paths could render mirrored pictures of the
    # same graph. Fix it deterministically: make the largest-magnitude entry of each axis positive.
    for axis in range(coords.shape[1]):
        col = coords[:, axis]
        if col.size and col[int(np.argmax(np.abs(col)))] < 0.0:
            coords[:, axis] = -col
    if float(coords.std()) < 1e-12:  # degenerate layout (edgeless / single-node): jitter so nodes don't stack
        rng = np.random.default_rng(seed)
        coords = rng.standard_normal((n_nodes, 2)) * 1e-3
    return coords


def _resolve_node_colors(node_color, n_nodes: int) -> tuple:
    """Resolve an optional integer community label array to palette color strings; uniform color when None."""
    if node_color is None:
        return tuple(LINE_PALETTE[0] for _ in range(n_nodes))
    labels = np.asarray(node_color).ravel()
    if labels.shape[0] != n_nodes:
        raise ValueError("spectral_embedding_panel: node_color length must equal n_nodes.")
    return tuple(line_color(int(c)) for c in labels)


def spectral_embedding_panel(n_nodes: int, edges: Any, *, node_color: Any = None, node_size: Any = None, seed: int = 0) -> NetworkPanelSpec:
    """``NetworkPanelSpec`` placing nodes at :func:`spectral_layout` coordinates with edges as int src/dst arrays."""
    coords = spectral_layout(n_nodes, edges, seed=seed)
    e = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    edge_src = np.ascontiguousarray(e[:, 0])
    edge_dst = np.ascontiguousarray(e[:, 1])
    deg = np.bincount(np.concatenate([edge_src, edge_dst]), minlength=n_nodes)
    colors = _resolve_node_colors(node_color, n_nodes)
    if node_size is None:
        # By DEGREE, not a flat 120. Both renderers cap node labels to the largest few, so with every size
        # identical the tie-break picked an arbitrary handful of node indices to name -- on a graph of any
        # size the labelled nodes were the uninformative ones. Sizing by degree makes the picture carry the
        # connectivity and makes the surviving labels the hubs, which are the nodes worth naming.
        sizes = 60.0 + 120.0 * (deg / max(int(deg.max()), 1))
    else:
        sizes = np.full(n_nodes, float(node_size), dtype=np.float64) if np.isscalar(node_size) else np.asarray(node_size, dtype=np.float64)  # type: ignore[arg-type]  # np.isscalar guards this to a real scalar; node_size's param type stays broad
    return NetworkPanelSpec(
        node_x=np.ascontiguousarray(coords[:, 0]),
        node_y=np.ascontiguousarray(coords[:, 1]),
        node_size=sizes,
        node_color=colors,
        node_label=tuple(str(i) for i in range(n_nodes)),
        node_hovertext=tuple(f"node {i}<br>degree={int(deg[i])}" for i in range(n_nodes)),
        edge_src=edge_src,
        edge_dst=edge_dst,
        edge_weight=np.ones(edge_src.shape[0], dtype=np.float64),
        title="",
        xlabel="Fiedler vector",
        ylabel="3rd eigenvector",
    )


def compose_spectral_embedding_figure(
    n_nodes: int, edges: Any, *, node_color: Any = None, node_size: Any = None, seed: int = 0,
    suptitle: str = "Spectral graph embedding",
) -> FigureSpec:
    """One-panel ``FigureSpec`` wrapping :func:`spectral_embedding_panel`."""
    n_edges = int(np.asarray(edges, dtype=np.int64).reshape(-1, 2).shape[0])
    if int(n_nodes) < 1 or n_edges == 0:
        # An empty graph propagated a ValueError out of the whole report, and an EDGELESS one returned a real-looking
        # panel whose coordinates carry no information at all: the layout is driven entirely by the edge set.
        panel_ann = AnnotationPanelSpec(
            text=(f"Spectral embedding unavailable: the graph has {int(n_nodes):,} nodes and {n_edges:,} edges. "
                  "The layout is derived from the graph Laplacian, so with no edge the coordinates would be "
                  "arbitrary rather than a picture of any structure."),
            title=suptitle,
        )
        return FigureSpec(suptitle=suptitle, panels=((panel_ann,),), figsize=(7.0, 6.0))
    panel = spectral_embedding_panel(n_nodes, edges, node_color=node_color, node_size=node_size, seed=seed)
    return FigureSpec(
        suptitle=suptitle,
        panels=((panel,),),
        figsize=(7.0, 6.0),
        caption=(
            "How to read: coordinates come from the graph Laplacian's low eigenvectors, so nodes drawn near each "
            "other are strongly connected THROUGH the graph. Only relative position carries meaning -- the axes have "
            "no units, and rotations or reflections of the whole picture are equivalent layouts. Distinct clusters "
            "mean the graph nearly separates; one diffuse blob means it does not."
        ),
    )


__all__ = [
    "spectral_layout",
    "spectral_embedding_panel",
    "compose_spectral_embedding_figure",
]
