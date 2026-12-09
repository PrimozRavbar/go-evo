# Phase 11: phase 9 continued from 280 h to 306 h

## Setup
- **Continuation of phase 9:** resumed from the full phase 9 training state at 280 h (model, optimizer, opponent pool), with the same settings:
  - 32 channels, 6 blocks, Chinese rules, own-eye filling banned (`--ban-eye-fill`);
  - lr 5e-5, GAE λ 0.95, 64 games per iteration, minibatch 2048, `--sym`;
  - opponents: the current policy (0.5), a recent snapshot, or an anchor (0.15): `runs/p7_s0/final.pt`, `work/p7b_s0/h80.pt`, `runs/p7b_s0/final.pt`.
- **Budget:** first to 294 h, then extended to 306 h. Iterations 5376 → 6009, games 344.1k → **384.6k** (40.5k new games).
- **Speed:** iterations took about 160–230 s instead of about 140 s at the end of phase 9. A guess: a slower machine after a container restart.
- **Files:** `runs/p11_s0/` holds:
  - `history.jsonl`: phases 7, 7b, 8, 9 and 11 together; rows are lost at each resume.
  - `final.pt`: the last 4 policies.
  - `full.pt`: policy plus value head.
  - `config.json`: stale. It still shows the start of phase 7.
- The training state (`state.pt`, 36 MB) was not committed.
- **Command** (in segments of `timeout 6600`):
  ```
  python -m goevo.ppo --out work/p11_s0 --rules chinese --ban-eye-fill --channels 32 --blocks 6 --sym --hours 306 --games 64 --lr 5e-5 --lam 0.95 --minibatch 2048 --bench-every 0 --anchors runs/p7_s0/final.pt work/p7b_s0/h80.pt runs/p7b_s0/final.pt --p-anchor 0.15 --resume
  ```

## Results

![curves](curves_p11.png)

From 200 h. Gray dashed lines: 240 h, start of phase 11 (280 h), extension (294 h). Red: own-eye filling banned (244.9 h, phase 9).

```
phase 11 PPO (work/p11_s0): 6009 iterations, 384576 games, 306.06 h. Win rate of the last 4 policies (all pairings x both colours)
vs own hour 280             0.500 ± 0.177  (n=8)
vs own hour 284             0.500 ± 0.177  (n=8)
vs own hour 288             0.375 ± 0.171  (n=8)
vs own hour 292             0.375 ± 0.171  (n=8)
vs own hour 296             1.000 ± 0.000  (n=8)
vs own hour 300             0.750 ± 0.153  (n=8)
vs own hour 302             0.375 ± 0.171  (n=8)
vs own hour 304             0.500 ± 0.177  (n=8)
vs own hour 305             0.625 ± 0.171  (n=8)
vs phase 9 final (280 h)    0.531 ± 0.088  (n=32)
vs phase 6b final (36 h)    0.625 ± 0.086  (n=32)
vs phase 7 final (60 h)     0.750 ± 0.077  (n=32)
vs phase 8 final (140 h)    0.844 ± 0.064  (n=32)
vs phase 7c final (140 h)   0.688 ± 0.082  (n=32)
```

The evaluation used the ban for both sides and was run in 3 parts because of the 2 h time limit; the outputs were joined. Phase 7b was left out of the checks and the evaluation; it is still a training anchor.

**Checks during training:** one snapshot against the previous 4 hourly snapshots and against the 6b final's 4 policies (n=8 each), ban for both sides. Until h284 the checks also played the 7b final.

| Hour | vs previous 4 | vs 6b final | vs 7b final |
|---|---|---|---|
| h282 | 2/8 | 4/8 | 7/8 |
| h284 | 2/8 | 4/8 | 7/8 |
| h286 | 2/8 | 6/8 | – |
| h288 | 3/8 | 6/8 | – |
| h290 | 3/8 | 4/8 | – |
| h292 | 2/8 | 7/8 | – |
| h294 | 6/8 | 3/8 | – |
| h296 | 2/8 | 3/8 | – |
| h298 | 3/8 | 6/8 | – |
| h300 | 6/8 | 6/8 | – |
| h302 | 3/8 | 5/8 | – |
| h304 | 6/8 | 5/8 | – |

Play is deterministic (masked argmax), with both colours, so n is small and single rows are noisy.

## Interpretation
- **No clear gain over phase 9:** the phase 11 final beat the phase 9 final 17 of 32 (53%), within noise of even.
- **Against the other finals, phase 11 scored lower than phase 9 did** (ban for both sides, 32 games each):

  | Opponent | Phase 9 final | Phase 11 final |
  |---|---|---|
  | 6b | 26 | 20 |
  | 7 | 27 | 24 |
  | 8 | 30 | 27 |
  | 7c | 26 | 22 |

  Each difference is within about 2 standard errors, but all four go the same way. A guess: the policy drifts between strategies that beat each other in turn, rather than getting steadily stronger.
- **Hourly checks against 6b:** 59 of 96 (61%) in phase 11, against 92 of 136 (68%) for h246–h278 in phase 9.
- **Against its own history:** about even with hours 280–305.
- **Training curves:** flat. Win rate against opponents about 0.65, entropy about 1.5, about 440 moves per game, KL about 0.0075.
- **For play, the phase 9 final is at least as good.** Both are in `notebooks/games_policy_colab.ipynb` (PPO 9 and PPO 11).
