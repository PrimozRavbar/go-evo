# Phase 9: phase 8 continued to 280 h; own-eye filling banned from 244.9 h

## Setup
- **Continuation of phase 8:** same network (32 channels, 6 blocks, Chinese rules), resumed from the phase 8 checkpoint at 140 h.
  - Same opponents as phase 8: `--anchors runs/p7_s0/final.pt work/p7b_s0/h80.pt runs/p7b_s0/final.pt --p-anchor 0.15`, otherwise the current policy (0.5) or a recent snapshot.
  - GAE λ 0.95, 64 games per iteration, minibatch 2048, `--sym`, 3 PPO epochs, entropy coefficient 0.01 (all as in phase 8).
- **Learning rate:** 1e-4 from 140 to 148 h, then 5e-5 to the end.
- **Budget:** first 200 h, then extended to 240 h, then to 280 h. Total 140 more hours, iterations 2543 → 5376, games 162.8k → **344.1k** (181.3k new games).
- **Own-eye filling banned from 244.89 h** (`--ban-eye-fill`, new in `goevo/ppo.py`):
  - In the endgame the policies kept filling their own territory and eyes, which also makes games against a human awkward. From iteration 4410 (244.89 h) a player may no longer fill its own single-point eye.
  - Training was stopped at 245.10 h and resumed from the state saved at 244.89 h with the ban on; the 0.2 h in between were discarded.
  - Effect: games got shorter (about 650 → 430 moves), iterations faster (about 190 → 140 s), and policy entropy dropped (about 2.2 → 1.55). Win rate against opponents went from about 0.64 to 0.68.
  - All checks and the final evaluation after the ban use the ban **for both sides**, including the 6b, 7, 7b, 7c and 8 opponents that were trained without it.
- **Files:** `runs/p9_s0/` holds:
  - `history.jsonl`: phases 7, 7b, 8 and 9 together. It has 5,204 rows for 5,376 iterations, because rows are lost at each resume (container restarts and segment ends).
  - `final.pt`: the last 4 policies.
  - `full.pt`: policy plus value head.
  - `config.json`: **stale**. It is not rewritten on resume and still shows the start of phase 7.
- **Resume state:** at 231.6 h (iteration 4175) the full training state (`state.pt`, with optimizer) was committed to `runs/p9_s0/resume/` as a safety copy against container loss. It was removed in the final commit and is only in the history.
- **Command** (in segments of `timeout 6600`; `--ban-eye-fill` from 244.89 h):
  ```
  python -m goevo.ppo --out work/p9_s0 --rules chinese --ban-eye-fill --channels 32 --blocks 6 --sym --hours 280 --games 64 --lr 5e-5 --lam 0.95 --minibatch 2048 --bench-every 0 --anchors runs/p7_s0/final.pt work/p7b_s0/h80.pt runs/p7b_s0/final.pt --p-anchor 0.15 --resume
  ```

## Results

![curves](curves_p9.png)

From 100 h. Gray dashed lines: start of phase 9 (140 h), lr 1e-4 → 5e-5 (148 h), extensions (200 h, 240 h). Red: own-eye filling banned (244.9 h).

```
phase 9 PPO (work/p9_s0): 5376 iterations, 344064 games, 280.02 h. Win rate of the last 4 policies (all pairings x both colours)
vs own hour 140             0.875 ± 0.117  (n=8)
vs own hour 148             0.750 ± 0.153  (n=8)
vs own hour 200             0.750 ± 0.153  (n=8)
vs own hour 240             0.875 ± 0.117  (n=8)
vs own hour 244             0.625 ± 0.171  (n=8)
vs own hour 256             0.500 ± 0.177  (n=8)
vs own hour 264             0.500 ± 0.177  (n=8)
vs own hour 270             0.375 ± 0.171  (n=8)
vs own hour 276             0.500 ± 0.177  (n=8)
vs own hour 278             0.625 ± 0.171  (n=8)
vs own hour 279             0.375 ± 0.171  (n=8)
vs phase 6b final (36 h)    0.812 ± 0.069  (n=32)
vs phase 7 final (60 h)     0.844 ± 0.064  (n=32)
vs phase 8 final (140 h)    0.938 ± 0.043  (n=32)
vs phase 7b final (100 h)   0.906 ± 0.052  (n=32)
vs phase 7c final (140 h)   0.812 ± 0.069  (n=32)
```

The evaluation used the ban for both sides and was run in parts because of the 2 h time limit; the outputs were joined.

**Checks during training:** one snapshot against the previous 4 hourly snapshots, against the 6b final's 4 policies, and against the 7b final's 4 policies (n=8 each). From h246 the checks use the ban for both sides.

| Hour | vs previous 4 | vs 6b final | vs 7b final |
|---|---|---|---|
| h142 | 3/8 | 2/8 | 4/8 |
| h144 | 6/8 | 1/8 | 6/8 |
| h146 | 2/8 | 2/8 | 2/8 |
| h148 | 3/8 | 3/8 | 4/8 |
| h150 | 6/8 | 2/8 | 4/8 |
| h152 | 5/8 | 6/8 | 5/8 |
| h154 | 1/8 | 4/8 | 6/8 |
| h156 | 3/8 | 4/8 | 6/8 |
| h158 | 4/8 | 5/8 | 5/8 |
| h160 | 2/8 | 5/8 | 5/8 |
| h162 | 3/8 | 3/8 | 4/8 |
| h164 | 2/8 | 2/8 | 3/8 |
| h166 | 6/8 | 6/8 | 6/8 |
| h168 | 5/8 | 6/8 | 3/8 |
| h170 | 1/8 | 4/8 | 6/8 |
| h172 | 2/8 | 5/8 | 7/8 |
| h174 | 4/8 | 3/8 | 5/8 |
| h176 | 5/8 | 6/8 | 4/8 |
| h178 | 4/8 | 3/8 | 7/8 |
| h180 | 2/8 | 3/8 | 5/8 |
| h182 | 5/8 | 5/8 | 5/8 |
| h184 | 6/8 | 4/8 | 3/8 |
| h186 | 4/8 | 4/8 | 6/8 |
| h188 | 2/8 | 4/8 | 4/8 |
| h190 | 4/8 | 2/8 | 6/8 |
| h192 | 6/8 | 5/8 | 6/8 |
| h194 | 4/8 | 5/8 | 8/8 |
| h196 | 1/8 | 6/8 | 4/8 |
| h198 | 3/8 | 5/8 | 5/8 |
| h200 | 3/8 | 6/8 | 5/8 |
| h202 | 5/8 | 4/8 | 6/8 |
| h204 | 5/8 | 4/8 | 6/8 |
| h206 | 3/8 | 3/8 | 3/8 |
| h208 | 6/8 | 5/8 | 8/8 |
| h210 | 6/8 | 3/8 | 4/8 |
| h212 | 4/8 | 6/8 | 6/8 |
| h214 | 4/8 | 6/8 | 8/8 |
| h216 | 5/8 | 4/8 | 7/8 |
| h218 | 3/8 | 6/8 | 7/8 |
| h220 | 5/8 | 3/8 | 5/8 |
| h222 | 5/8 | 7/8 | 4/8 |
| h224 | 5/8 | 6/8 | 8/8 |
| h226 | 1/8 | 4/8 | 7/8 |
| h228 | 4/8 | 6/8 | 5/8 |
| h230 | 3/8 | 6/8 | 6/8 |
| h232 | 4/8 | 6/8 | 7/8 |
| h234 | 3/8 | 2/8 | 5/8 |
| h236 | 4/8 | 3/8 | 5/8 |
| h238 | 2/8 | 6/8 | 8/8 |
| h240 | 7/8 | 4/8 | 6/8 |
| h242 | 3/8 | 6/8 | 7/8 |
| h244 | 5/8 | 5/8 | 5/8 |
| h246 | 4/8 | 3/8 | 7/8 |
| h248 | 4/8 | 6/8 | 5/8 |
| h250 | 6/8 | 7/8 | 6/8 |
| h252 | 4/8 | 5/8 | 7/8 |
| h254 | 4/8 | 7/8 | 7/8 |
| h256 | 1/8 | 8/8 | 6/8 |
| h258 | 7/8 | 3/8 | 7/8 |
| h260 | 1/8 | 5/8 | 8/8 |
| h262 | 2/8 | 4/8 | 8/8 |
| h264 | 6/8 | 7/8 | 8/8 |
| h266 | 6/8 | 7/8 | 8/8 |
| h268 | 4/8 | 6/8 | 6/8 |
| h270 | 4/8 | 7/8 | 6/8 |
| h272 | 4/8 | 3/8 | 7/8 |
| h274 | 7/8 | 3/8 | 8/8 |
| h276 | 5/8 | 5/8 | 7/8 |
| h278 | 3/8 | 6/8 | 8/8 |

Play is deterministic (masked argmax), with both colours, so n is small and single rows are noisy.

## Interpretation
- **Against phase 6b**, the long-standing best:
  - hourly checks h142–h244 (no ban): 226 of 416 (54%), up from 39% in phase 8;
  - hourly checks h246–h278 (ban for both sides): 92 of 136 (68%);
  - final evaluation (ban): 26 of 32 (81%).
- **Final evaluation against the other finals (ban for both sides):** phase 7 27 of 32 (84%), phase 7b 29 of 32 (91%), phase 7c 26 of 32 (81%), phase 8 30 of 32 (94%).
- **Against phase 7b:** checks h142–h244 282 of 416 (68%); h246–h278 119 of 136 (88%).
- **Against its own history:** the final policies beat hours 140, 148, 200 and 240 7, 6, 6 and 7 of 8, but are about even with hours 256–279.
- **Training curves:** value loss about 0.03–0.05, KL about 0.007, entropy and moves per game drop sharply at the ban and then stay flat.
- **A guess, not tested:** part of the gain against 6b after 244.9 h may come from the ban itself, since 6b also plays under it in these games and can no longer fill its own eyes. The same games without the ban were not run.
