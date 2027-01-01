"""`load_mlframe_suite` must say which members failed to load, and refuse a target left with none.

`load_mlframe_model` returns None on any failure, and the suite loader simply skipped those: three of five ensemble
members could vanish and the caller would ensemble two believing it had five.
"""

from __future__ import annotations

import pickle  # nosec B403 - a file that this test writes itself
from pathlib import Path
from typing import Any

import pytest
import zstandard

import mlframe.training.core.predict as predict_mod
from mlframe.utils.safe_pickle import write_sidecar


@pytest.fixture
def suite(tmp_path: Path) -> Path:
    """Three members of one target on disk; what they hold does not matter, since the loader of one model is replaced."""
    members = tmp_path / "regression" / "t"
    members.mkdir(parents=True)
    for name in ("first", "second", "third"):
        (members / f"{name}.dump").write_bytes(b"x")
    metadata = {"slug_to_original_target_type": {}, "slug_to_original_target_name": {}}
    target = tmp_path / "metadata.pkl.zst"
    target.write_bytes(zstandard.ZstdCompressor(level=3).compress(pickle.dumps(metadata, protocol=5)))
    write_sidecar(str(target))
    return tmp_path


def test_a_partial_load_is_reported(suite: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One member of three fails: the message names it with the number left, and the other two are returned."""
    said: list[tuple[Any, ...]] = []
    monkeypatch.setattr(predict_mod, "log_throttle", lambda *args: said.append(args))
    monkeypatch.setattr(predict_mod, "load_mlframe_model", lambda path, *a, **k: None if Path(path).stem == "second" else object())
    models, _ = predict_mod.load_mlframe_suite(str(suite))
    assert len(models["regression"]["t"]) == 2
    (message,) = [args[3] % args[4:] for args in said]
    assert "1 model(s) for regression/t failed to load" in message
    assert "(2 loaded): ['second.dump']" in message


def test_a_target_with_no_loadable_model_raises(suite: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No member loads: an error, not an empty suite."""
    monkeypatch.setattr(predict_mod, "load_mlframe_model", lambda *a, **k: None)
    with pytest.raises(RuntimeError, match="every model"):
        predict_mod.load_mlframe_suite(str(suite))
