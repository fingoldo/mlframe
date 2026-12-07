"""The packed radix sorts raise OutOfMemoryError in a pool that is short instead of letting thrust abort the process."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters._device_sort_safe import packed_f32_argsort
from mlframe.feature_selection.filters._ksg_cd_gpu import _packed_f32_order


@pytest.mark.parametrize("sorter", [lambda x: packed_f32_argsort(cp, x), lambda x: _packed_f32_order(cp, x)])
def test_short_pool_raises_instead_of_aborting(sorter):
    """A pool limited to the input itself cannot hold the 64-bit keys and thrust's temporaries: the ordinary error comes back."""
    pool = cp.cuda.MemoryPool()
    rng = np.random.default_rng(0)
    host = rng.standard_normal((16, 50000)).astype(np.float32)
    with cp.cuda.using_allocator(pool.malloc):
        x = cp.asarray(host)
        pool.set_limit(size=int(x.nbytes) + (1 << 20))
        with pytest.raises(cp.cuda.memory.OutOfMemoryError):
            sorter(x)


def test_roomy_pool_orders_every_row():
    """With room the packed sort still returns each row's ascending order."""
    rng = np.random.default_rng(1)
    host = rng.standard_normal((4, 3000)).astype(np.float32)
    order = cp.asnumpy(packed_f32_argsort(cp, cp.asarray(host)))
    assert np.array_equal(order, np.argsort(host, axis=1, kind="stable"))
