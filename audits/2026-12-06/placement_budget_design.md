# Array placement budget: what exists and what is missing (2026-12-06)

State of the planner (`_fe_plan`, `_fit_residency.py`): stage-level only. A stage is placed on the host or the device from reference walls and reference VRAM figures measured at 50000 rows (`CHAIN`, `HOST_SLOWDOWN` 2.0, link 6 GB/s). Which arrays a stage keeps on the card is decided at each site by its own rule (frame store 15 % of total memory, resident operands 25 % of total memory plus the growth reserve, pool blocks from `device_room`). Nothing connects the sites: a cache that takes room does not tell the others.

What the placement ledger (`_fe_placement_ledger.py`) now measures at 100000 x 500 / x 1000 (default mode): per cache, bytes placed, evicted, refused and uploaded again after eviction. Use it as the input of a budget, not as a log.

Missing, in order:
1. Per-array value: seconds saved per byte kept resident = (uploads avoided x bytes / link rate) / bytes, which the ledger gives per site once `reupload_after_evict` and the number of reads are counted. An array read once is worth nothing resident; an operand read by 200 stages is worth most.
2. One budget across the caches: total persistent VRAM = free above the cushion minus the reserve the later stages need. The reserve is the unknown: the device family gate needed a few hundred MB more than the pair stage left (the fit at 1000 columns moved to the host gate until the block-splitting fix), so the reserve should be learned from the previous stage's peak (`hardware_timeline` already records the pool peak per stage), not a fixed share.
3. Planner inputs from real sizes: replace the 50000-row reference VRAM of a stage by `stage_bytes(n, k)` from the ledger of the previous run on the same shape, so a stage whose arrays do not fit is placed on the host before it starts, not after its first OOM.

Policy asked for: a card with a lot of VRAM keeps everything it can resident; a small card keeps only the arrays with the highest seconds saved per byte. Items 1 and 2 give that ordering; item 3 makes the planner use it.
