# Phase 12: latent next-state prediction (JEPA-style) on top of P9

## Names
| Name | What it is | Files | Status |
|---|---|---|---|
| **P9** | the original, no thinking | `runs/p9_s0` | done |
| **P12a** | P9 + predictor, P9 frozen, with thinking | `runs/p12_wmf_s0` | done, wins 77% against P9 |
| **P12b** | copy of P9 and predictor trained together; the JEPA loss trains only the predictor | `runs/p12b_s0` | done |
| **P12c** | joint loss: the JEPA loss also trains the network; latent after block 2 | | next |

* **Network:** the policy/value net (P9 or its trained copy). **Predictor:** the recurrent net that imagines the next latent (`P` in formulas). **Thinking:** imagining moves with the predictor before choosing one.
* Earlier predictors (`p12_wm_s0`, `p12_wmh_s0`) were steps towards P12a. One-move PPO + JEPA (section "B" below) was built first and never trained.

There are two ways to train the predictor:
* **A. World model alone, P9 frozen, several moves in a row** (`goevo/worldmodel.py`). This comes first.
* **B. Together with PPO, one move** (`goevo/ppo.py --jepa-coef`). Everything from "Architecture" on describes B.

## A. Recurrent world model with P9 frozen
`zhat_1 = P(z_0, a_0)`, `zhat_2 = P(zhat_1, a_1)`, ... The predictor (same network as in B) is fed its own output for `--unroll` real moves (default 4). Every step is compared with P9's features of the real position; the loss is the mean of the normalised errors.

* **Only the predictor is trained** (47,136 parameters). P9 plays the games and provides the targets. No PPO, no EMA; the targets are fixed, so they cannot collapse.
* **Data:** self-play of P9 against itself with sampled moves. Both sides are used, so consecutive positions are complete. Each stretch gets one random board symmetry for all its moves.

```bash
python -m goevo.worldmodel --out work/p12_wm_s0 --hours 2 --resume
```
The same command starts and resumes. Use segments of `timeout 6600`. It writes `wm.pt` (predictor), `state.pt` and `history.jsonl`; load the result with `goevo.worldmodel.load_worldmodel`. The settings (`--unroll`, `--blocks`, `--lr`, `--batch`, ...) are first guesses.

**Head loss** (`--policy-coef`, `--value-coef`, off by default): P9's frozen heads must read the imagined positions like the real ones. It adds `policy_coef · KL(policy on real z || policy on imagined z)` over the legal moves and `value_coef · (value difference)²`. `--init wm.pt` starts from an earlier predictor. Second run:
```bash
python -m goevo.worldmodel --out work/p12_wmh_s0 --init runs/p12_wm_s0/wm.pt --policy-coef 0.1 --value-coef 1 --hours 2 --resume
```

Every `--eval-every` iterations it is tested on held-out games for 1 to 8 imagined moves:

| Value | Meaning |
|---|---|
| `error` | 0 = perfect, 1 = no better than the mean features |
| `error_wrong` | same with another legal move put in; must be clearly higher than `error` |
| `error_capture` | `error` where the move captured |
| `policy_kl`, `top1` | P9's policy head on the imagined vs the real position |
| `value_diff` | difference in P9's value; must be well below `value_spread` (always guessing the mean) |

For latent thinking, `top1`, `policy_kl` and `value_diff` matter most: they show whether P9's heads can be trusted on imagined positions.

### Results: `runs/p12_wm_s0` (2 h, 222 iterations, defaults)
Last evaluation (iteration 220, 512 stretches from 16 held-out games):

| Imagined moves | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| `error` | 0.09 | 0.07 | 0.09 | 0.11 |
| `error_wrong` | 0.11 | 0.09 | 0.11 | 0.13 |
| `error_capture` | 0.12 | 0.08 | 0.12 | 0.12 |
| `top1` | 0.38 | 0.44 | 0.38 | 0.39 |
| `policy_kl` | 1.37 | 1.00 | 1.23 | 1.57 |
| `value_diff` | 0.07 | 0.06 | 0.07 | 0.09 |
| `value_spread` | 0.42 | 0.40 | 0.41 | 0.42 |

* The rollout is stable: the error grows little up to 8 moves, with 4 in training.
* The predictor uses the move, but the effect on the total error is small.
* P9 picks the same top move on only about 40% of the imagined positions, so they are not yet good enough for choosing moves.
* The error has been nearly flat since about iteration 120.

### Results: `runs/p12_wmh_s0` (from `p12_wm_s0`, 2 h more with the head loss, 188 iterations)
Iteration 180, same held-out games:

| Imagined moves | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| `error` | 0.09 | 0.07 | 0.09 | 0.12 |
| `error_wrong` | 0.11 | 0.10 | 0.11 | 0.14 |
| `error_capture` | 0.13 | 0.09 | 0.13 | 0.13 |
| `top1` | 0.46 | 0.52 | 0.48 | 0.45 |
| `policy_kl` | 0.74 | 0.59 | 0.77 | 0.92 |
| `value_diff` | 0.06 | 0.05 | 0.06 | 0.08 |

The policy KL fell by about 40-50% and the same top move rose from about 40% to 45-52%. The latent error stayed the same.

### Training on alternatives (`--candidates`, `--inner`)
* **`--candidates 5`:** at a share of the self-play positions, each of P9's 5 best moves is played on a real board and continued with P9's best replies. The predictor is trained on all 5 lines. Two extra losses compare the *differences between the 5 lines* (their values minus the mean of the 5), in the features (`dz`) and in P9's value (`dv`). Both are divided by the size of the real differences, so 1 = "all moves look the same" and 0 = perfect.
* **`--inner 3`:** the predictor's two residual blocks run 3 times per move with the same weights, so a move can reach further over the board (8 points per round) without more parameters.
* **Evaluation:** `corr` is the correlation between the imagined and real value differences; `same_best` is how often the best-valued line is the same.
```bash
python -m goevo.worldmodel --out work/p12_wmc_s0 --init runs/p12_wmh_s0/wm.pt --inner 3 --candidates 5 --batch 125 --games 8 --policy-coef 0.1 --value-coef 1 --latent-diff-coef 0.3 --value-diff-coef 0.3 --eval-seqs 256 --hours 3.6 --resume
```

**Result:** stopped after 0.5 h. `corr` rose to about 0.5 within 10 iterations and stayed there.

**Pilot: why?** One move ahead, 30 min on one core per variant, trained from scratch on a fixed set of 5,107 positions, tested on 320 others:

| Predictor | Weights | Steps | corr, z only | corr, z + real board |
|---|---|---|---|---|
| 32 channels, 2 blocks × 3 rounds | 48k-52k | about 6,500 | 0.58 | 0.60 |
| 80 channels, 4 blocks | 490k-499k | about 2,150 | 0.56 | 0.62 |

Neither size nor the missing board makes a clear difference in this time. A guess: `z` is the output of P9's *last* layer, so the predictor has to imitate all of P9's layers at once.

### Early latent (`--latent first`): the predictor of P12a
The latent is P9's *first* conv output instead of its last features, and P9's own frozen layers compute the rest from the predicted latent. A move's effect is mostly local there. The predictor is recurrent and trained as before; the other losses are measured after P9's remaining layers.

Pilot, one move ahead, 30 min on one core per variant, 58k weights, tested on 400 other positions:

| Latent after | error in last features | error in differences | corr | same top move |
|---|---|---|---|---|
| **first conv** | **0.024** | **0.32** | 0.66 | **76%** |
| block 1 | 0.037 | 0.33 | 0.69 | 66% |
| block 2 | 0.051 | 0.34 | 0.66 | 59% |
| block 4 | 0.096 | 0.42 | 0.62 | 52% |
| last layer (first pilot, 48k-490k weights) | 0.15-0.17 | 0.54-0.56 | 0.56-0.58 | not measured |

All four early variants were still improving at the end.

Pilot on the predictor itself (first conv as latent, same test, 30 min):

| Predictor (2 blocks) | Steps | error in last features | error in differences | corr | same top move |
|---|---|---|---|---|---|
| 32 channels, 3 rounds, norm | 4,405 | 0.031 | 0.38 | 0.61 | 75% |
| 32 channels, 3 rounds, no norm | 5,003 | 0.031 | 0.27 | 0.71 | 78% |
| 64 channels, 1 round, no norm | 4,390 | 0.022 | 0.26 | 0.77 | 78% |
| 64 channels, 3 rounds, no norm | 2,503 | 0.023 | 0.29 | 0.75 | 78% |

Without normalisation is better. The last one learns most per step and is used for the long run (179k weights, 5.4 h):
```bash
python -m goevo.worldmodel --out work/p12_wmf_s0 --latent first --no-norm --width 64 --inner 3 --candidates 5 --games 8 --batch 80 --lr 2e-3 --lr-final 1e-4 --policy-coef 0.1 --value-coef 1 --latent-diff-coef 0.3 --value-diff-coef 0.1 --eval-seqs 256 --hours 5.4 --resume
```

**Result of the long run** (`runs/p12_wmf_s0`, 5.35 h, 242 iterations; stopped by the segment limit just before 5.4 h). Last evaluation, iteration 240:

| Imagined moves | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| same top move | 76% | 79% | 71% | 77% |
| corr of value differences | 0.86 | 0.83 | 0.80 | 0.76 |
| same best candidate | 75% | 81% | 78% | 76% |

### Latent thinking with P9 frozen (`goevo/think.py`, no training)
For each of P9's 5 best moves: imagine a line of 4 moves (P9's own best move at every imagined position), let P9's value head rate the end, and play the move with the highest `log policy + beta · value`. `--beta 0` is exactly P9.
```bash
python -m goevo.think --wm runs/p12_wm_s0/wm.pt --games 64
```
`--dynamics real` follows the same lines on real boards. It shows what a perfect predictor would give, so it separates predictor errors from value-head errors.

**Results** (`p12_wmh_s0`, 96 games per setting against plain P9, 5 candidates, depth 4; the same 48 sampled openings with both colours; [`phase12_think.txt`](phase12_think.txt)):

| beta | imagined positions | real positions |
|---|---|---|
| 3 | 0.52 ± 0.05 | 0.65 ± 0.05 |
| 10 | 0.54 ± 0.05 | 0.79 ± 0.04 |
| 30 | 0.43 ± 0.05 | **0.93 ± 0.03** |

* With real positions the look-ahead is much stronger than P9, so P9's value head and the method are good enough.
* With imagined positions there is no gain: the predictor is the bottleneck.
* **Why** (272 positions from 16 other games, one-off check): what counts is the value *difference* between the 5 candidates. After 4 moves it has a spread of 0.060 on real positions and 0.022 on imagined ones, with a correlation of 0.26 (0.51 after 1 move). The imagined positions hardly depend on which candidate was played.

**P12a** (early-latent predictor, `p12_wmf_s0`, same test, 96 games each; [`phase12_think_early.txt`](phase12_think_early.txt)):

| depth | beta | wins against plain P9 |
|---|---|---|
| 1 | 30 | 0.65 ± 0.05 |
| 2 | 30 | 0.63 ± 0.05 |
| 4 | 10 | 0.65 ± 0.05 |
| 4 | 30 | 0.64 ± 0.05 |
| 4 | 100 | 0.72 ± 0.05 |
| 6 | 30 | 0.78 ± 0.04 |

Latent thinking now makes P9 stronger in every setting. The best of six settings is partly luck, so it was replayed on 100 new openings with both colours: **0.77 ± 0.03 (200 games)**, and the same 0.77 with beta 100 ([`phase12_think_confirm.txt`](phase12_think_confirm.txt)). The gain is real.

### P12b and P12c: joint training with thinking in the games (`goevo/joint.py`)
The policy that plays is `softmax(policy logits + beta · (Q − mean Q))`, where Q comes from latent thinking and is zero for all but the candidate moves. Each iteration of P12b:
1. **Self-play with thinking** on a random share of the moves (`--think-share`, to save time), against itself or earlier versions.
2. **PPO** on the policy network, the value head and beta. Q is stored with the move and treated as part of the observation: no gradient goes through the imagination, so PPO is exact and costs no more than before.
3. **World-model steps** for the predictor on fresh real lines of the updated network, so it follows the network's changes. Its loss does not change the policy network.

**P12b during training:** trained for 7.1 h (66 iterations) in four segments; after each one the new version played the previous one, both thinking with depth 6 and beta 30 ([`phase12_p12b.txt`](phase12_p12b.txt)).

**Correction:** these matches were first reported as 192 games each. They were three runs of 64 games with seeds s, s+1, s+2, which share 31 of 32 openings, and play is deterministic. Each match has only **68 different games**, so the errors and p-values below are larger than first reported:

| P12b after | against | wins | one-sided p |
|---|---|---|---|
| segment 1 (1.8 h) | P12a | 0.59 ± 0.06 | 0.09 |
| segment 2 (3.5 h) | segment 1 | 0.56 ± 0.06 | 0.20 |
| segment 3 (5.25 h) | segment 2 | 0.64 ± 0.06 | 0.02 |
| segment 4 (7.1 h) | segment 3 | 0.48 ± 0.06 | 0.64 |

The version after segment 4 is the final P12b (`runs/p12b_s0`). Its matches were replayed with seeds far enough apart that all games are different:

| match | openings (seeds) | wins |
|---|---|---|
| P12b vs P12a | 2000–2099 | **0.595 ± 0.035** (200 games, one-sided p 0.004) |
| P12b vs its segment 3 version | 3000–3099 | 0.570 ± 0.035 (200 games, one-sided p 0.02) |
| P12b vs P9 | 2000–2099 | 0.840 ± 0.026 (200 games) |
| P12b vs P9 | 4000–4099 | 0.705 ± 0.032 (200 games) |
| P12b vs P9, both sets | | **0.773 ± 0.021** (400 games) |
| P12a vs P9 | 1000–1099 | 0.770 ± 0.030 (200 games) |
| P12a vs P9 | 2000–2099 | 0.755 ± 0.030 (200 games) |
| P12a vs P9, both sets | | **0.763 ± 0.021** (400 games) |

So P12b beats P12a directly, by a modest margin, but does not beat P9 more often than P12a does. Results against P9 differ between opening sets by more than the stated errors suggest (0.84 and 0.71; also 0.625 on the 32 openings from seed 901, which repeated exactly). The errors count every game as independent, although each opening is played twice, so they may be too small.

**P12c, the joint loss (`--jepa-coef` λ > 0):** steps 2 and 3 become one loss in every PPO minibatch, `L = L_PPO + λ · L_JEPA`. `L_JEPA` then trains the predictor *and* P9's layers before the latent, so the latent can become easier to predict. Targets come from an EMA copy of the network. This needs a latent with several layers before it: `goevo.worldmodel --latent block2` trains a predictor for the output of block 2. Watch `jepa_var` (variance of the latent) for collapse.

It starts from a copy of P9; `runs/p9_s0` is not touched. `goevo.think --opp` plays two such players against each other.
```bash
python -m goevo.joint --out work/p12_joint_s0 --wm runs/p12_wmf_s0/wm.pt --resume
```

## Architecture
P9 is unchanged: 13 input planes, conv stem, 6 residual blocks, norm + tanh, giving features `z` of shape 32 × 19 × 19. The policy (1×1 conv, pass logit from the mean) and value heads both read `z`.

| Part | What it is | Trained by |
|---|---|---|
| Online encoder | P9's own trunk, up to `z` (`PPONet.encode`) | PPO + latent loss |
| Predictor | conv 34 → 32, 2 residual blocks (same block as P9), norm + tanh; 47,136 parameters | latent loss only |
| Target encoder | EMA copy of the online network, decay 0.99 per minibatch step | nothing (no gradients) |

* **Move input:** 2 extra planes: the point played (one-hot, all zero for a pass) and a plane of ones for a pass.
* **Why `z` is taken after the last norm + tanh:** it is exactly what both heads read, so they can be applied to a predicted `z` directly. The predictor ends in the same norm + tanh, so it has the same range.
* The predictor and target are used only in training. `full.pt` and `final.pt` keep their format, so all existing evaluation and notebooks work on the new runs.

## Loss
`total = PPO loss (as before) + jepa_coef · mean((zhat − z*)²) / var(z*)`

* `var(z*)` is the per-channel variance of the target features in the minibatch, averaged over channels and treated as a constant. This is the plain L2 loss times a number.
* **Why divide:** the weight does not depend on the feature scale, the network cannot lower the loss just by shrinking its features, and the number is readable: 0 = perfect, 1 = no better than always predicting the mean features.
* **Collapse** (constant features) is countered by the stop-gradient, the EMA target and the PPO losses on the same features. It is not ruled out: watch `jepa_var` in `history.jsonl`.
* The predictor has its own Adam and its own gradient clipping, so it cannot shrink the PPO step.

## Go-specific points
* **Perspective:** planes are always seen by the player to move, so `z*` at t+1 is seen by the *opponent*. The predictor must learn this swap. In return, a predicted `z` has the form the network expects for the next position. Its value is therefore the opponent's value: flip the sign when chaining predictions.
* **Orientation:** with `--sym` every move is stored in its own random orientation, so consecutive stored states do not match. The real successor is encoded again in the orientation of move t.
* **Pool games:** only the learner's moves are used, but the successor is the position right after the move, not the learner's next turn.
* **End of game:** the last move of a game has no next position to move from and is left out of the latent loss (not out of PPO).
* **Captures and liberties:** the target network sees the real next position, with its liberty, legal-move and "opponent just passed" planes. The tests replay every stored move on the independent Python engine to check them.
* **Not guaranteed:** a low latent error does not show that rule-critical information (ko, liberties, legality) is kept. The target only contains what the encoder keeps, and a few wrong points hardly change an average over 361. So the evaluation reports captures, passes and changed points separately, plus a wrong-move control.

## Settings (`goevo.ppo`)
| Flag | Default | Meaning |
|---|---|---|
| `--jepa-coef` | 0 | weight of the latent loss; 0 = off, plain PPO |
| `--jepa-blocks` | 2 | residual blocks of the predictor |
| `--jepa-lr` | 3e-4 | predictor learning rate |
| `--jepa-ema` | 0.99 | target decay per minibatch step |
| `--jepa-detach` | off | train only the predictor; the policy trains exactly as in plain PPO |
| `--init` | none | start a new run from a `full.pt` |

The defaults are first guesses, not tuned.

## Training
P9's `state.pt` at 280 h is not in the repo, so runs start from its final weights with a new optimizer and opponent pool. That restart may itself change the play, so compare with a control started the same way (first command), not only with P9.
```bash
python -m goevo.ppo --out work/p12_ctl_s0 --init runs/p9_s0/full.pt --rules chinese --ban-eye-fill --channels 32 --blocks 6 --sym --games 64 --lr 5e-5 --minibatch 2048 --bench-every 0 --anchors runs/p7_s0/final.pt runs/p7b_s0/final.pt --p-anchor 0.15 --hours 1000 --max-iters 700 --resume
```
```bash
python -m goevo.ppo --out work/p12_s0 --jepa-coef 0.1 --init runs/p9_s0/full.pt --rules chinese --ban-eye-fill --channels 32 --blocks 6 --sym --games 64 --lr 5e-5 --minibatch 2048 --bench-every 0 --anchors runs/p7_s0/final.pt runs/p7b_s0/final.pt --p-anchor 0.15 --hours 1000 --max-iters 700 --resume
```
* Run in segments of `timeout 6600`; the same command starts and resumes (`--init` is ignored on resume).
* The budget is in iterations because the latent loss makes the update slower (5.8 → 8.9 s in one small check), so equal hours would not be equal training. 700 iterations is an example: about 25 h at P9's last speed (127 s per iteration), more with the latent loss.
* P9's third anchor (7b, hour 80) is not in the repo and is left out of both runs.

## Evaluation
Latent prediction on new self-play games:
```bash
python -m goevo.eval_jepa --run work/p12_s0 --games 16
```
Playing strength against P9 and the control:
```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -c "
from dataclasses import replace
from goevo.eval_phase5 import main
from goevo.match import CHINESE
main('work/p12_s0', (), out_file='runs/report/phase12_eval.txt', gc=replace(CHINESE, forbid_own_eye_fill=True),
     others=[('phase 9 final', 'runs/p9_s0/final.pt'), ('control', 'work/p12_ctl_s0/final.pt')])"
```
