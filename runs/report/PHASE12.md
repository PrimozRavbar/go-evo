# Phase 12: latent next-state prediction (JEPA-style) on top of P9

Status: **implemented, not trained yet.** No results here.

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
