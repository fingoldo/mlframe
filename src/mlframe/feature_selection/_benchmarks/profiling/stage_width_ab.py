"""Same-process A/B of releasing an ended stage's cores to the pools of the stages still running.

Needs the experimental RELEASE_ENDED_STAGES flag of _edge_pool (not in the tree: the experiment was reverted, see stage_sample_100k_gpu_2026_11_05.md)."""

import logging
import os
import sys
import time
import warnings
from typing import Any, cast


class _StageWallsHandler(logging.Handler):
    """Collects the "stage walls" log lines of the FE stage runner."""

    def __init__(self) -> None:
        super().__init__()
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        """Keep the message when it reports stage walls."""
        message = record.getMessage()
        if "stage walls" in message:
            self.lines.append(message)


def main() -> None:
    """Fit the same frame with the flag on and off, in the given order (argv: rows, columns, optional comma list of 1/0 flags), and print each arm's wall and selection size."""
    warnings.simplefilter("ignore", category=FutureWarning)
    warnings.simplefilter("ignore", category=DeprecationWarning)
    for key, value in {"MLFRAME_FE_GPU_STRICT": "1", "MLFRAME_CMI_GPU": "1", "MLFRAME_FE_VRAM_F32": "1", "MLFRAME_FE_GPU_DISCRETIZE": "1", "MLFRAME_FE_GPU_BINNING": "1"}.items():
        os.environ.setdefault(key, value)
    from mlframe.feature_selection._benchmarks.profiling import family_scale as F
    from mlframe.feature_selection.filters import _edge_pool as E
    from mlframe.feature_selection.filters.mrmr import MRMR

    if not hasattr(E, "RELEASE_ENDED_STAGES"):
        # Both arms would run identical code and the noise would print as an A/B result (13-F14).
        raise SystemExit("_edge_pool has no RELEASE_ENDED_STAGES flag (the experiment was reverted): this A/B would compare identical code, so it refuses to run")
    kw: dict[str, Any] = {f: True for f in F._flag_names()}
    kw["binning_scheme"] = "mdlp"
    MRMR(verbose=0, random_seed=0, n_jobs=1, **kw).fit(*F._make(20000, 30, 1))
    handler = _StageWallsHandler()
    logger = logging.getLogger("mlframe.feature_selection.filters._mrmr_fit_impl._fe_stage_concurrency")
    logger.setLevel(logging.DEBUG)
    logger.addHandler(handler)
    data = F._make(int(sys.argv[1]), int(sys.argv[2]), 0)
    order = [True, False, True, False] if len(sys.argv) < 4 else [x == "1" for x in sys.argv[3].split(",")]
    for flag in order:
        cast(Any, E).RELEASE_ENDED_STAGES = flag
        MRMR._FIT_CACHE.clear()
        handler.lines.clear()
        start = time.perf_counter()
        selector = MRMR(verbose=0, random_seed=0, n_jobs=1, **kw).fit(*data)
        wall = time.perf_counter() - start
        print("RELEASE" if flag else "FIXED", round(wall, 1), "sel", len(selector.get_feature_names_out()), handler.lines, flush=True)


if __name__ == "__main__":
    main()
