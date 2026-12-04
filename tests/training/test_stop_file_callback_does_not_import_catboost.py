"""Importing the stop-file callbacks only probes for catboost, it does not import it (the callback never touches it)."""

import subprocess
import sys


def test_importing_the_module_leaves_catboost_unimported():
    """The availability test was a real import (about 2.5 s), reached by every consumer of training.core."""
    code = "import sys, importlib; m = importlib.import_module('mlframe.training.callbacks.stop_file'); print('catboost' in sys.modules, m._HAS_CATBOOST)"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8", timeout=600)
    assert done.returncode == 0, done.stderr[-400:]
    imported, available = done.stdout.split()[-2:]
    assert imported == "False"
    assert available == "True"
