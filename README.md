# go-evo

Small Go networks for 19×19 that learn only by playing against themselves, on a 4-core CPU. The current work adds a **world model**: the network imagines the next moves in its own latent space and thinks ahead before it plays.

The project started with evolution (phases 1–4), switched to reinforcement learning with PPO (phases 5–9), and is now in phase 12.

## Current players

| Name | What it is | Result | Files |
|---|---|---|---|
| **P9** | PPO self-play network, 280 h of training, no look-ahead | beats the final players of phases 6b–8 in 81–94% of games | `runs/p9_s0` |
| **P12a** | P9 (frozen) + predictor, thinks before each move | **beats P9 in 76% of 400 games** | `runs/p12_wmf_s0` |
| **P12b** | copy of P9 and the predictor trained together; the JEPA loss trains only the predictor | beats P12a in 60% of 200 games; beats P9 in 77% of 400, no better than P12a does | `runs/p12b_s0` |
| **P12c** | joint loss: the JEPA loss also trains the network | next | |

**Names in the notebooks:** they still use the older labels. The last number says which of a run's last 4 saved versions it is; 3 is the newest.

| Notebook label | Name | File |
|---|---|---|
| `PPO 9 3` | P9 | `runs/p9_s0/final.pt`, player 3 (same weights as `full.pt`) |
| `PPO 9 0`, `1`, `2` | P9, saved slightly earlier | `runs/p9_s0/final.pt`, players 0–2 |
| `PPO 9 + P` | P12a | `runs/p12_wmf_s0/wm.pt` + `runs/p9_s0/full.pt` |
| `PPO 8 3`, `PPO 7b 3`, ... | P8, P7b, ... | `runs/p8_s0/final.pt`, `runs/p7b_s0/final.pt`, ... |

## Quick start

**In Colab**, open a notebook and run all cells:

| Notebook | What for |
|---|---|
| `games_policy_colab` [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PrimozRavbar/go-evo/blob/main/notebooks/games_policy_colab.ipynb) | play or watch games, with the network's move probabilities next to the board; has P9 |
| `games_click_colab` [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PrimozRavbar/go-evo/blob/main/notebooks/games_click_colab.ipynb) | play the players of phases 2–6 by clicking on the board |
| `games_colab` [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PrimozRavbar/go-evo/blob/main/notebooks/games_colab.ipynb) | watch games between the players of phases 2–6 |
| `ppo_training_colab` [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PrimozRavbar/go-evo/blob/main/notebooks/ppo_training_colab.ipynb) | train with PPO, every step written out |

To add P12a in `games_policy_colab`, run this after the cell that loads the players. Keep the label: the notebook picks the rules from its first part.
```python
from goevo.think import ThinkingPlayer
from goevo.webview import watch_game

PLAYERS["PPO 9 + P"] = ThinkingPlayer("runs/p12_wmf_s0/wm.pt")
rec = watch_game(PLAYERS["PPO 9 + P"], PLAYERS["PPO 9 3"], rules_for("PPO 9 + P", "PPO 9 3"), np.random.default_rng(0))
```

**Locally:**
```bash
git clone --depth 1 https://github.com/PrimozRavbar/go-evo.git
```
```bash
pip install -r requirements.txt
```
```bash
python -m pytest -q tests
```
Play P12a against P9, 20 games (several minutes):
```bash
python -m goevo.think --wm runs/p12_wmf_s0/wm.pt --games 20 --depth 6 --beta 30
```

## How it works

**Rules:** Chinese rules with area scoring and komi 7.5; two passes end the game, and a game stops at 1083 moves. P9 and P12 may not fill their own single-point eyes.

**Network (P9):** 13 input planes → conv layer (32 channels) → 6 residual blocks → policy head (361 points + pass) and value head (who is winning). About 116,000 weights. The planes hold stones, empty points, legal moves, liberties, the board edge, whether the opponent just passed, and the colour to move.

**Self-play training (PPO):** the network plays itself and its older versions, then moves that led to wins are made more likely.

**Predictor (world model):** takes the latent `z` of a position and a move, and returns the latent of the next position:

`z(t+1) = P(z(t), move)`

It is recurrent: feeding its output back in imagines several moves in a row, without touching a board. It is trained with a JEPA loss, which compares the imagined latent with the real one, and with losses that keep the network's policy and value right on imagined positions. In P12a, `z` is the output of the first conv layer, and P9's other layers do the rest. 179,000 weights.

**Thinking:** for each of the network's 5 best moves, imagine a line of 6 moves, let the value head judge the end, and play the move with the highest `log policy + β · value`.

Details, all results and the training settings: [`runs/report/PHASE12.md`](runs/report/PHASE12.md).

## Training

Long runs save their state; the same command with `--resume` continues them.

P12a's predictor, 5.4 h:
```bash
python -m goevo.worldmodel --out work/p12_wmf_s0 --latent first --no-norm --width 64 --inner 3 --candidates 5 --games 8 --batch 80 --lr 2e-3 --lr-final 1e-4 --policy-coef 0.1 --value-coef 1 --latent-diff-coef 0.3 --value-diff-coef 0.1 --eval-seqs 256 --hours 5.4 --resume
```
P12b, joint training (add `--jepa-coef` for the joint loss of P12c):
```bash
python -m goevo.joint --out work/p12_joint_s0 --wm runs/p12_wmf_s0/wm.pt --depth 4 --resume
```
A new network from scratch with PPO:
```bash
python -m goevo.ppo --out work/my_run --rules chinese --ban-eye-fill --channels 32 --blocks 6 --sym --games 64 --lr 1e-4 --minibatch 2048 --hours 60 --resume
```

## Code

| File (`goevo/`) | What it does |
|---|---|
| `engine.py`, `fastgo.py`, `scoring.py` | Go engines (the numba one is the fast one) and scoring |
| `match.py`, `player.py` | playing a game, rules, networks, loading and saving players |
| `ppo.py` | PPO self-play training |
| `jepa.py`, `worldmodel.py` | the predictor and its training with a frozen network |
| `think.py` | latent thinking, `ThinkingPlayer`, matches |
| `joint.py` | joint training of network and predictor |
| `webview.py`, `policyview.py`, `clickboard.py`, `viz.py` | watching and playing in a notebook |
| `evolve.py`, `phase1.py`–`phase4.py`, `tournament.py`, `parallel.py`, `analysis.py` | evolution (phases 1–4) |
| `eval_*.py` | evaluations for the reports |

* `runs/`: final results of each run, and the reports in `runs/report/`.
* `work/`: git-ignored, for running experiments.
* `*.pt` files are git-ignored; only the final checkpoints of a run are committed.

## History

| Phase | What | Outcome |
|---|---|---|
| 1 | 10-layer networks play a tournament | tools for playing and watching |
| [2–2d](runs/report/REPORT.md) | evolution: mutate the winners | selection works; the conv network wins 88.5% against a random mover |
| [3](runs/report/PHASE3.md) | evolution with low-rank weights | fast at first, then flat; weaker than 2d |
| [4](runs/report/PHASE4.md) | evolution of a residual conv network | beats 2d 81% |
| [5](runs/report/PHASE5.md) | PPO self-play, same network as phase 4 | beats phase 4's result after 1 h; final wins 100% |
| [5b](runs/report/PHASE5B.md), [5c](runs/report/PHASE5C.md), [5d](runs/report/PHASE5D.md), [5e](runs/report/PHASE5E.md) | bigger network (32 channels, 6 blocks), 48 h | beats the small one 59% |
| [6](runs/report/PHASE6.md), [6b](runs/report/PHASE6B.md) | small network from scratch under Chinese rules, 36 h | 6b beats 6 78% |
| [7](runs/report/PHASE7.md), [7b](runs/report/PHASE7B.md), [7c](runs/report/PHASE7C.md) | bigger network under Chinese rules, 140 h | 7b almost level with 6b (44%); 7c weaker (3 of 32) |
| [8](runs/report/PHASE8.md) | 7b continued to 140 h with old versions as opponents | 41% against 6b |
| [9](runs/report/PHASE9.md) | 8 continued to 280 h, own-eye filling banned | first clear win over 6b (81%) |
| [12](runs/report/PHASE12.md) | world model and latent thinking | P12a beats P9 77% |

Phases 1–5 used forced passing (pass only when nothing else is legal). The full notes on phases 1–9, with settings and commands: [`runs/report/HISTORY.md`](runs/report/HISTORY.md).
