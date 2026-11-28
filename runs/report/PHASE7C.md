# Phase 7c: phase 7b continued to 140 h, with λ 0.99 and old versions as opponents

## Setup
- **Continuation of phase 7b:** same network (32 channels, 6 blocks, Chinese rules), resumed from the 7b checkpoint at 100 h. Settings: lr 5e-5, 64 games per iteration, minibatch 2048, `--sym`, entropy coefficient 0.01.
- **Two changes during the run:**
  - **λ 0.99** (GAE, previously 0.95) from iteration 1985 (106.2 h).
  - **Anchors** from iteration 2340 (125.2 h): `--anchors runs/p7_s0/final.pt work/p7c_s0/h80.pt runs/p7b_s0/final.pt --p-anchor 0.15`.
    - With probability 0.15 the opponent is one of these three old versions (the phase 7 final, hour 80, the phase 7b final). They stay in the opponent set for good.
    - Otherwise the opponent is the current policy (0.5) or a recent snapshot (0.35).
    - This is new code in `goevo/ppo.py`.
- **Budget:** 40 more hours (100 → 140 h), from iteration 1868 to 2612. Games went from 119.5k to **167.2k** (47.7k new games).
- **Files:** `runs/p7c_s0/` holds:
  - `history.jsonl`: phases 7, 7b and 7c together. It has 2,526 rows for 2,612 iterations, because one row is lost at each resume.
  - `final.pt`: the last 4 policies.
  - `full.pt`: policy plus value head.
  - `config.json`: **stale**. It is not rewritten on resume and still shows the start of phase 7.
- **Final command** (in segments of `timeout 6600`):
  ```
  python -m goevo.ppo --out work/p7c_s0 --rules chinese --channels 32 --blocks 6 --sym --hours 140 --games 64 --lr 5e-5 --lam 0.99 --minibatch 2048 --bench-every 0 --anchors runs/p7_s0/final.pt work/p7c_s0/h80.pt runs/p7b_s0/final.pt --p-anchor 0.15 --resume
  ```

## Results

![curves](curves_p7c.png)

Dashed lines: lr change (31 h), start of 7b (60 h), start of 7c (100 h), λ 0.99 (106 h), anchors (125 h).

```
phase 7c PPO (work/p7c_s0): 2612 iterations, 167168 games, 140.02 h. Win rate of the last 4 policies (all pairings x both colours)
vs own hour 59              0.750 ± 0.153  (n=8)
vs own hour 80              0.375 ± 0.171  (n=8)
vs own hour 100             0.500 ± 0.177  (n=8)
vs own hour 106             0.625 ± 0.171  (n=8)
vs own hour 120             0.875 ± 0.117  (n=8)
vs own hour 125             0.750 ± 0.153  (n=8)
vs own hour 130             0.625 ± 0.171  (n=8)
vs own hour 136             0.125 ± 0.117  (n=8)
vs own hour 138             0.375 ± 0.171  (n=8)
vs own hour 139             0.625 ± 0.171  (n=8)
vs phase 6b final (36 h)    0.094 ± 0.052  (n=32)
vs phase 7 final (60 h)     0.625 ± 0.086  (n=32)
vs phase 7b final (100 h)   0.531 ± 0.088  (n=32)
```

The last row was run separately because the full evaluation hit the 2 h time limit just before it.

**Checks during training:** one snapshot against the previous 4 hourly snapshots (n=8), and against the 6b final's 4 policies (n=8).

| Hour | vs previous 4 | vs 6b final | Note |
|---|---|---|---|
| h102 | 3/8 | 2/8 | |
| h104 | 3/8 | 3/8 | |
| h106 | 3/8 | 2/8 | λ 0.99 from 106.2 h |
| h108 | 4/8 | 1/8 | |
| h110 | 3/8 | 2/8 | |
| h112 | 5/8 | 5/8 | |
| h114 | 6/8 | 4/8 | |
| h116 | 1/8 | 3/8 | |
| h118 | 7/8 | 4/8 | |
| h120 | 6/8 | 3/8 | |
| h122 | 6/8 | 3/8 | |
| h124 | 6/8 | 1/8 | |
| h126 | 1/8 | 5/8 | anchors from 125.2 h |
| h128 | 3/8 | 2/8 | |
| h130 | 3/8 | 3/8 | |
| h132 | 2/8 | 3/8 | |
| h134 | 3/8 | 3/8 | |
| h136 | 7/8 | 1/8 | |
| h138 | 4/8 | 3/8 | |

Play is deterministic (masked argmax), with both colours, so n is small and single rows are noisy.

## Interpretation
- **No clear gain over 7b:** the 140 h policies won 17 of 32 games (53%) against the phase 7b final, and 20 of 32 (62%) against the phase 7 final. 7b had won 25 of 32 against phase 7.
- **Worse against phase 6b:** 3 of 32 (9%), down from 14 of 32 (44%) for 7b. The hourly checks against 6b stayed at about 1–5 of 8 throughout, so this low final number may partly be noise. With n=32 the drop from 44% to 9% is still large.
- **Not transitive against its own history:** 7 of 8 against hour 120, but 1 of 8 against hour 136 and 3 of 8 against hours 80 and 138.
- **Training curves:**
  - After λ 0.99, value loss rose from about 0.03 to about 0.13 and stayed there.
  - Entropy rose from about 2.2 to about 2.3–2.4.
  - KL went from about 0.007 to about 0.0055.
  - Moves per game stayed at about 650–700.
  - Win rate against the pool, which had fallen to about 0.4, rose to about 0.6 after the anchors were added. That is expected, since the anchors are older and easier opponents.
- **A guess, not tested:** λ 0.99 gives noisier value targets with reward only at game end, and may have slowed progress. The anchors ran for only 15 h, too short to judge.
