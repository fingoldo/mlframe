"""37-F39: one helper builds the component shims for the cross-target ensemble paths, and the split dummy-baseline emitter serves both splits."""

from types import SimpleNamespace

from mlframe.training.composite.post_shim import PrePipelinePredictShim, shims_for_entries


class _P:
    """A stub with a predict method."""

    def predict(self, X):
        """Echo the input."""
        return X


def test_names_use_original_positions_and_skip_unpredictable_entries():
    """Names carry the original entry position and entries without predict are skipped."""
    pp = object()
    entries = [SimpleNamespace(model=_P(), pre_pipeline=pp), SimpleNamespace(model=None), _P()]
    out = shims_for_entries(entries, "raw")
    # entry 1 has no predict (a SimpleNamespace without model falls back to the namespace itself): skipped, position kept
    assert [n for n, _ in out] == ["raw#0", "raw#2"]
    assert out and all(isinstance(s, PrePipelinePredictShim) for _, s in out)
    assert out[0][1].pre_pipeline is pp
    assert out[1][1].pre_pipeline is None


def test_none_or_empty_entries_give_no_components():
    """No entries, no components."""
    assert shims_for_entries(None, "raw") == []
    assert shims_for_entries([], "x") == []


def test_split_emitter_titles_and_plot_names(monkeypatch):
    """One emitter yields the VAL and TEST titles and plot names."""
    from mlframe.training.core import _phase_dummy_baselines as m

    seen = []
    monkeypatch.setattr(m, "report_model_perf", lambda *_args, **kw: seen.append(kw))
    monkeypatch.setattr(m, "_has_rows", lambda t: True)
    rep = SimpleNamespace(strongest="mean")
    split = lambda raw, tt: (raw, None)
    for name in ("val", "test"):
        m._emit_split_dummy_baselines(name, True, [1], [1], split, "binary", {"a": 1}, "plot", rep)
    assert [k["report_title"] for k in seen] == ["VAL (DUMMY) ", "TEST (DUMMY) "]
    assert [k["plot_file"] for k in seen] == ["plot_dummy_mean_val", "plot_dummy_mean_test"]
    m._emit_split_dummy_baselines("val", False, [1], [1], split, "binary", {}, "plot", rep)
    assert len(seen) == 2
