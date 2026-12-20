"""The ranker losses import and compute on a torch build without ``torch.jit.script`` (the 2.16 wheel of the CI matrices): the scripted kernel falls back to eager."""

from __future__ import annotations

import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("torch")

_SCRIPT = textwrap.dedent(
    """
    import torch

    if hasattr(torch.jit, "script"):
        del torch.jit.script
    assert not hasattr(torch.jit, "script")
    from mlframe.training.neural._ranker_losses import ranknet_pairwise_loss_precomputed

    scores = torch.tensor([0.5, -1.0, 2.0, 0.0])
    i_idx = torch.tensor([0, 2, 2])
    j_idx = torch.tensor([1, 1, 3])
    got = float(ranknet_pairwise_loss_precomputed(scores, i_idx, j_idx))
    want = float(torch.nn.functional.softplus(-(scores[i_idx] - scores[j_idx])).mean())
    assert abs(got - want) < 1e-6, (got, want)
    print("ok")
    """
)


def test_ranker_losses_import_and_compute_without_torch_jit_script():
    """Importing the loss module with ``torch.jit.script`` removed works and the loss equals the eager softplus mean."""
    done = subprocess.run([sys.executable, "-c", _SCRIPT], capture_output=True, text=True, timeout=300, check=False)
    assert done.returncode == 0 and "ok" in done.stdout, done.stderr[-1500:]
