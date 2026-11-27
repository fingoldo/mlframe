"""``host_memory`` on Windows never reports more available memory than the free commit."""

import sys

import pytest

from mlframe.system import _ram_probe


@pytest.mark.skipif(sys.platform != "win32", reason="GlobalMemoryStatusEx is Windows only")
def test_available_is_capped_by_free_commit(monkeypatch):
    """A page file smaller than the free RAM leaves the commit headroom as the available figure."""
    status_type, size, byref, _probe = _ram_probe._status_type()

    def fake(ref):
        """Fill the structure with 8 GB free RAM and 2 GB free commit."""
        st = ref._obj
        st.ullAvailPhys, st.ullTotalPhys, st.ullAvailPageFile = 8 << 30, 16 << 30, 2 << 30
        return 1

    monkeypatch.setattr(_ram_probe, "_STATUS_TYPE", (status_type, size, byref, fake))
    assert _ram_probe._windows_memory() == (2 << 30, 16 << 30)
