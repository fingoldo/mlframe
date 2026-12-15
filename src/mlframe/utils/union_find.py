"""Union-find root lookup shared by the clustering helpers that keep their parent links in a dict."""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import TypeVar

K = TypeVar("K")


def find_root(parent: "MutableMapping[K, K]", k: K) -> K:
    """The root of ``k`` in the ``parent`` links, halving the path on the way (``parent`` is mutated)."""
    while parent[k] != k:
        parent[k] = parent[parent[k]]
        k = parent[k]
    return k
