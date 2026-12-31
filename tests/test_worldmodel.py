"""Phase 12: recurrent latent world model with a frozen policy network (goevo.worldmodel)."""
import json

import numpy as np
import torch

from goevo import NativeGo
from goevo.jepa import Predictor
from goevo.ppo import load_full, save_full
from goevo.worldmodel import (encode_all, evaluate, full_game, head_loss, latent_loss, load_worldmodel, main,
                              sample_sequences, unroll)
from test_jepa import N, make_model, params, rollout


def games(m, k=4):
    return [full_game(rollout(m, seed, sym=False, successors=False)) for seed in range(k)]


def test_sequences_follow_the_real_game():
    """Every step of every sampled stretch, replayed on the python engine in the stretch's orientation."""
    X, A = sample_sequences(games(make_model()), 60, 5, np.random.default_rng(0))
    assert X.shape == (60, 6, 13, N, N) and A.shape == (60, 5)
    for x, a in zip(X, A):
        for k in range(5):
            g = NativeGo(N, 7.5)
            g._board[:] = x[k, 0] - x[k, 1]
            g.play(int(a[k]))
            np.testing.assert_array_equal(x[k + 1, 1].astype(int) - x[k + 1, 0], g.board)
            assert (x[k + 1, 12] == 1 - x[k, 12]).all()
    assert (A == N * N).any()


def test_unroll_is_recurrent_and_gradients_reach_only_the_predictor():
    m = make_model().requires_grad_(False)
    p = Predictor(m.cfg, 1)
    X, A = sample_sequences(games(m), 8, 3, np.random.default_rng(0))
    Z, A = encode_all(m, X), torch.from_numpy(A)
    out = unroll(p, Z[:, 0], A)
    assert out.shape == Z[:, 1:].shape
    torch.testing.assert_close(out[:, 2], p(p(p(Z[:, 0], A[:, 0]), A[:, 1]), A[:, 2]))
    kl, vl = head_loss(m, out, Z[:, 1:], X[:, 1:])
    assert kl.item() > 0 and vl.item() > 0
    (latent_loss(out, Z[:, 1:]) + kl + vl).backward()
    assert [q.item() for q in head_loss(m, Z[:, 1:], Z[:, 1:], X[:, 1:])] == [0, 0]
    assert all(q.grad.abs().sum() > 0 for q in p.parameters())
    assert all(q.grad is None for q in m.parameters())


def test_perfect_predictions_score_zero():
    m = make_model().requires_grad_(False)
    X, A = sample_sequences(games(m), 16, 3, np.random.default_rng(0))
    Z, step = encode_all(m, X), iter(range(100))

    def oracle(z, a):  # evaluate(): 3 unroll steps, then one wrong-move call per step
        k = next(step)
        return Z[:, k + 1] if k < 3 else torch.zeros_like(z)
    ev = evaluate(m, oracle, X, A, np.random.default_rng(0))
    assert ev["error"] == [0, 0, 0] and ev["top1"] == [1, 1, 1] and ev["value_diff"] == [0, 0, 0]
    assert min(ev["error_wrong"]) > 0


def test_training_script_resumes_and_keeps_the_policy_frozen(tmp_path):
    m = make_model()
    net = str(tmp_path / "full.pt")
    m.cfg.board_size = 19  # weights do not depend on the board size
    save_full(net, m)
    before = params(m)
    args = ["--net", net, "--out", str(tmp_path / "w"), "--workers", "2", "--unroll", "2", "--blocks", "1",
            "--batch", "8", "--steps", "3", "--games", "2", "--buffer", "4", "--max-moves", "60",
            "--eval-every", "1", "--eval-games", "2", "--eval-seqs", "8", "--eval-unroll", "3", "--resume"]
    main(args + ["--max-iters", "1"])
    main(args + ["--max-iters", "2", "--policy-coef", "0.1", "--value-coef", "1"])
    hist = [json.loads(r) for r in open(tmp_path / "w/history.jsonl")]
    assert [h["it"] for h in hist] == [1, 2] and len(hist[1]["eval"]["error"]) == 3
    assert torch.equal(params(load_full(net)), before)
    main(args + ["--max-iters", "1", "--out", str(tmp_path / "x"), "--init", str(tmp_path / "w/wm.pt")])
    net2, pred = load_worldmodel(str(tmp_path / "w/wm.pt"))
    assert torch.equal(params(net2), before) and sum(p.numel() for p in pred.parameters()) > 0
