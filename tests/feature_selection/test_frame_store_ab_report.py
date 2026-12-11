"""The frame-store A / B script reads the wall, the transfer totals and the selection from a ``fit_transfers.py`` report and prints the difference of the two sides."""

import subprocess

from mlframe.feature_selection._benchmarks.profiling import frame_store_ab as ab

_REPORT = "selected 3 columns, sum 9: [2, 3, 4]\nTOTAL_WALL {wall}\nTRANSFER_TOTAL D2H calls=9046 MB=833.5 seconds_in_call=38.5\nTRANSFER_TOTAL H2D calls=9013 MB={h2d} seconds_in_call=6.5\n"


def test_each_side_runs_with_its_own_mode_and_the_difference_is_printed(monkeypatch, capsys):
    """The ``0`` side and the default second side (``1``, forced on) get their own ``MLFRAME_FE_FRAME_STORE``; the printout holds both sides and the signed difference."""
    seen = []

    def fake_run(cmd, env=None, **_kw):
        """Return the report of the side whose mode the environment names."""
        mode = env["MLFRAME_FE_FRAME_STORE"]
        seen.append(mode)
        text = _REPORT.format(wall="200.0", h2d="9268.1") if mode == "0" else _REPORT.format(wall="190.0", h2d="6000.0")
        return subprocess.CompletedProcess(cmd, 0, stdout=text, stderr="")

    monkeypatch.setattr(ab.subprocess, "run", fake_run)
    assert ab.main(["frame_store_ab.py", "1000", "10"]) == 0
    assert seen == ["0", "1"]
    printed = capsys.readouterr().out
    assert "wall -10.0 s" in printed and "H2D -3268 MB" in printed and "same selection: True" in printed


def test_a_side_without_a_report_returns_one(monkeypatch, capsys):
    """A fit that printed nothing gives exit code 1 and a pointer to run the fit directly."""
    monkeypatch.setattr(ab.subprocess, "run", lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 1, stdout="", stderr="boom"))
    assert ab.main(["frame_store_ab.py"]) == 1
    assert "printed no report" in capsys.readouterr().out
