"""Report HTML image links, inline-display env parsing and render-failure counters."""

import threading
from unittest import mock

import pytest

from mlframe.reporting import report_html
from mlframe.reporting.renderers import save


def test_img_tag_quotes_special_characters(tmp_path):
    """A PNG whose name contains '#' is linked with a percent-quoted relative path."""
    png = tmp_path / "a#1.png"
    png.write_bytes(b"x" * 100)
    tag = report_html._img_tag(str(png), alt="c", out_dir=str(tmp_path), inline_png_max_bytes=10)
    assert "a%231.png" in tag


def test_img_tag_cross_drive_falls_back_to_file_uri(tmp_path):
    """A relpath ValueError (different drives) yields a file: URI instead of aborting."""
    png = tmp_path / "c.png"
    png.write_bytes(b"x" * 100)
    with mock.patch.object(report_html.os.path, "relpath", side_effect=ValueError("different drives")):
        tag = report_html._img_tag(str(png), alt="c", out_dir=str(tmp_path), inline_png_max_bytes=10)
    assert 'src="file:///' in tag


@pytest.mark.parametrize("value,expected", [("y", True), ("N", False), ("on", True), ("bogus", None)])
def test_inline_env_parsers_agree(monkeypatch, value, expected):
    """get_inline_display_mode and detect_interactive_session parse y/n identically."""
    monkeypatch.setenv("MLFRAME_PLOT_INLINE_DISPLAY", value)
    assert save.get_inline_display_mode() is expected
    if expected is not None:
        assert save.detect_interactive_session() is expected


def test_render_failure_counters_are_exact_under_threads():
    """Concurrent _record_render_failure calls lose no increments."""
    save.reset_render_failure_stats()

    def work():
        """Record 2000 failures."""
        for i in range(2000):
            save._record_render_failure(i % 2 == 0)

    threads = [threading.Thread(target=work) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    stats = save.get_render_failure_stats()
    save.reset_render_failure_stats()
    assert stats == {"total": 8000, "timeouts": 4000, "exceptions": 4000}
