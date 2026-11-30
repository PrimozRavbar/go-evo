# Phase 8: phase 7b continued to 140 h, with λ 0.95 and old versions as opponents

## Setup
- **Continuation of phase 7b:** same network (32 channels, 6 blocks, Chinese rules), resumed from the 7b checkpoint at 100 h. Settings: lr 5e-5, GAE λ 0.95 (unchanged from 7b), 64 games per iteration, minibatch 2048, `--sym`, entropy coefficient 0.01.
- **Same as phase 7c except:**
  - λ stays at 0.95 (7c switched to 0.99);
  - the anchors are on from the first iteration (7c added them at 125 h).
- **Anchors:** `--anchors runs/p7_s0/final.pt work/p7b_s0/h80.pt runs/p7b_s0/final.pt --p-anchor 0.15`.
  - With probability 0.15 the opponent is one of these three old versions: the phase 7 final, 7b hour 80, and the phase 7b final.
  - Otherwise the opponent is the current policy (0.5) or a recent snapshot (0.35).
- **Budget:** 40 more hours (100 → 140 h), from iteration 1868 to 2543. Games went from 119.5k to **162.8k** (43.3k new games). That is 3.9k games fewer than 7c in the same time.
- **Files:** `runs/p8_s0/` holds:
  - `history.jsonl`: phases 7, 7b and 8 together. It has 2,458 rows for 2,543 iterations, because one row is lost at each resume.
  - `final.pt`: the last 4 policies.
  - `full.pt`: policy plus value head.
  - `config.json`: **stale**. It is not rewritten on resume and still shows the start of phase 7.
- **Command** (in segments of `timeout 6600`):
  ```
  python -m goevo.ppo --out work/p8_s0 --rules chinese --channels 32 --blocks 6 --sym --hours 140 --games 64 --lr 5e-5 --lam 0.95 --minibatch 2048 --bench-every 0 --anchors runs/p7_s0/final.pt work/p7b_s0/h80.pt runs/p7b_s0/final.pt --p-anchor 0.15 --resume
  ```

## Results

![curves](curves_p8.png)

Dashed lines: lr change (31 h), start of 7b (60 h), start of phase 8 (100 h).

```
phase 8 PPO (work/p8_s0): 2543 iterations, 162752 games, 140.04 h. Win rate of the last 4 policies (all pairings x both colours)
vs own hour 80              0.375 ± 0.171  (n=8)
vs own hour 100             0.375 ± 0.171  (n=8)
vs own hour 106             0.625 ± 0.171  (n=8)
vs own hour 120             0.375 ± 0.171  (n=8)
vs own hour 130             0.750 ± 0.153  (n=8)
vs own hour 136             0.375 ± 0.171  (n=8)
vs own hour 138             0.125 ± 0.117  (n=8)
vs own hour 139             0.625 ± 0.171  (n=8)
vs phase 6b final (36 h)    0.406 ± 0.087  (n=32)
vs phase 7 final (60 h)     0.562 ± 0.088  (n=32)
vs phase 7b final (100 h)   0.438 ± 0.088  (n=32)
vs phase 7c final (140 h)   0.531 ± 0.088  (n=32)
```

The evaluation was run in three parts because of the 2 h time limit, and the outputs were joined.

**Checks during training:** one snapshot against the previous 4 hourly snapshots, against the 6b final's 4 policies, and against the 7b final's 4 policies (n=8 each).

| Hour | vs previous 4 | vs 6b final | vs 7b final |
|---|---|---|---|
| h102 | 5/8 | 1/8 | 7/8 |
| h104 | 5/8 | 3/8 | 1/8 |
| h106 | 4/8 | 1/8 | 4/8 |
| h108 | 4/8 | 4/8 | 5/8 |
| h110 | 5/8 | 3/8 | 6/8 |
| h112 | 4/8 | 1/8 | 3/8 |
| h114 | 6/8 | 5/8 | 4/8 |
| h116 | 5/8 | 2/8 | 4/8 |
| h118 | 5/8 | 4/8 | 5/8 |
| h120 | 6/8 | 2/8 | 5/8 |
| h122 | 4/8 | 5/8 | – |
| h124 | 5/8 | 3/8 | 4/8 |
| h126 | 3/8 | 3/8 | 3/8 |
| h128 | 4/8 | 3/8 | 5/8 |
| h130 | 4/8 | 3/8 | 6/8 |
| h132 | 4/8 | 6/8 | 6/8 |
| h134 | 5/8 | 3/8 | 2/8 |
| h136 | 3/8 | 6/8 | 5/8 |
| h138 | 4/8 | 2/8 | 2/8 |

The h122 check was cut off by the time limit before the 7b row. Play is deterministic (masked argmax), with both colours, so n is small and single rows are noisy.

## Interpretation
- **No clear gain over 7b:** the 140 h policies won 14 of 32 games (44%) against the phase 7b final, and 18 of 32 (56%) against the phase 7 final. Both are within noise of even.
- **Against phase 6b:** 13 of 32 (41%). That is about the same as 7b (14 of 32) and much better than 7c (3 of 32). Over hours 102–138, the hourly checks against 6b totalled 60 of 152 (39%).
- **Against phase 7c:** 17 of 32 (53%), about even.
- **Not transitive against its own history:** 6 of 8 against hour 130, but 1 of 8 against hour 138 and 3 of 8 against hours 80, 100, 120 and 136.
- **Training curves:**
  - Value loss stayed at about 0.03, unlike 7c, where it rose to about 0.13 after λ 0.99.
  - Entropy drifted from about 2.1 up to 2.2–2.3.
  - KL stayed at about 0.007.
  - Moves per game rose to about 700 near 114 h, then fell to about 620 by 140 h.
  - Win rate against opponents stayed at about 0.6.
- **A guess, not tested:** keeping λ 0.95 seems to have avoided 7c's drop against 6b. Even so, 40 more hours gave no measurable improvement over the 7b final.
