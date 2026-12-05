"""A / B of the frame store on one device: ``fit_transfers.py ROWS COLS default`` once with ``MLFRAME_FE_FRAME_STORE=0`` and once with ``auto``, one after the other (never together: one GPU fit at a time).

Usage: ``frame_store_ab.py [ROWS COLS]`` (default 100000 1000). Prints, per side, the wall, the host-to-device and device-to-host totals and the selected columns, then the difference. On a device under 8 GB ``auto``
leaves the store off, so both sides are the same run and the difference is the run-to-run noise (that is the control). On a card of 8 GB or more the difference decides whether ``auto`` can become the default:
less H2D with a wall that does not grow is a win (see ``audits/2026-12-05/raw_column_residency_experiment.md``).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

_SCRIPT = Path(__file__).with_name("fit_transfers.py")
_WALL = re.compile(r"^TOTAL_WALL ([0-9.]+)", re.M)
_TOTAL = re.compile(r"^TRANSFER_TOTAL (\S+) calls=(\d+) MB=([0-9.]+)", re.M)
_SELECTED = re.compile(r"^selected .*?: (\[.*\])", re.M)


def run_side(rows: str, cols: str, mode: str) -> dict:
    """One ``fit_transfers.py`` fit with ``MLFRAME_FE_FRAME_STORE=mode``: ``{"wall", "H2D", "D2H", "selected"}`` read from its report (``None`` for a value the report did not print)."""
    env = dict(os.environ, MLFRAME_FE_FRAME_STORE=mode)
    out = subprocess.run([sys.executable, str(_SCRIPT), rows, cols, "default"], env=env, capture_output=True, text=True, check=False).stdout  # nosec B603 - own script, fixed arguments
    wall = _WALL.search(out)
    totals = {name: float(mb) for name, _calls, mb in _TOTAL.findall(out)}
    chosen = _SELECTED.search(out)
    return {"wall": float(wall.group(1)) if wall else None, "H2D": totals.get("H2D"), "D2H": totals.get("D2H"), "selected": chosen.group(1) if chosen else None}


def main(argv: "list[str]") -> int:
    """Run both sides and print the comparison; the exit code is 1 when a side printed no report."""
    rows, cols = (argv[1], argv[2]) if len(argv) >= 3 else ("100000", "1000")
    results = {mode: run_side(rows, cols, mode) for mode in ("0", "auto")}
    for mode, res in results.items():
        print(f"FRAME_STORE={mode:<5} wall={res['wall']} s  H2D={res['H2D']} MB  D2H={res['D2H']} MB  selected={res['selected']}")
    off, auto = results["0"], results["auto"]
    if any(v is None for res in results.values() for v in res.values()):
        print("a side printed no report: see its stderr by running fit_transfers.py directly")
        return 1
    print(f"auto - off: wall {auto['wall'] - off['wall']:+.1f} s  H2D {auto['H2D'] - off['H2D']:+.0f} MB  D2H {auto['D2H'] - off['D2H']:+.0f} MB  same selection: {auto['selected'] == off['selected']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
