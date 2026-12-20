"""``_pair_groups_by_chunk`` groups scan positions by the pair of operand chunks, the same as the plain dictionary walk."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters._mrmr_fe_step._step_pairs_prevalence import _pair_groups_by_chunk


def _reference(scan_pks: list, chunk: int) -> dict:
    """The one-pair-at-a-time dictionary walk the vectorised grouping replaces."""
    order: dict = {}
    for pk in scan_pks:
        for idx in pk:
            order.setdefault(idx, len(order))
    groups: dict = {}
    for pos, pk in enumerate(scan_pks):
        ca, cb = order[pk[0]] // chunk, order[pk[1]] // chunk
        groups.setdefault((min(ca, cb), max(ca, cb)), []).append(pos)
    return groups


@pytest.mark.parametrize("chunk", [1, 3, 7, 50])
def test_groups_and_their_order_equal_the_dictionary_walk(chunk):
    """Same keys in the same order and the same positions per key, on pairs with repeated operands and large ids."""
    rng = np.random.default_rng(chunk)
    pks = [(int(a), int(b)) for a, b in rng.integers(0, 40, (500, 2)) * 1000003]
    got = _pair_groups_by_chunk(pks, chunk)
    want = _reference(pks, chunk)
    assert list(got) == list(want)
    assert got == want


def test_no_pairs_gives_no_groups():
    """An empty scan has no groups."""
    assert _pair_groups_by_chunk([], 4) == {}
