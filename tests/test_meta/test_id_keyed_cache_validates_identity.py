"""A cache keyed by id() must validate the object identity on a hit, since ids are reused after garbage collection."""
from __future__ import annotations

from pathlib import Path

from py_ci_shared.id_keyed_cache_validates_identity import assert_id_keyed_cache_validates_identity

import pytest

from tests.test_meta._gates_pass import gates

pytestmark = [pytest.mark.timeout(3600), pytest.mark.xdist_group("shared_gates")]  # the first gate test runs the whole shared pass, on one worker

SRC = Path(__file__).resolve().parents[2] / "src" / "mlframe"


_id_keyed = gates.add(assert_id_keyed_cache_validates_identity, SRC, min_files=500)


def test_id_keyed_caches_validate_identity():
    """Every id()-keyed cache in the package checks identity (weakref or the object itself) on lookup."""
    _id_keyed()
