"""Phase 12: recurrent latent world model with a frozen policy network (goevo.worldmodel)."""
import json

import numpy as np
import torch

from goevo import NativeGo
from goevo.jepa import EarlyLatent, EarlyPredictor, Predictor
from goevo.ppo import load_full, save_full
from goevo.worldmodel import (encode_all, _branch_game, between, difference_losses, evaluate,
                              evaluate_branches, full_game, head_loss, latent_loss, load_worldmodel, main,
                              sample_branches, sample_sequences, unroll)
from test_jepa import CFG, GC, N, make_model, params, rollout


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
    main(args + ["--max-iters", "1", "--out", str(tmp_path / "b"), "--init", str(tmp_path / "w/wm.pt"),
                 "--candidates", "3", "--inner", "2", "--branch-share", "1"])
    row = json.loads(open(tmp_path / "b/history.jsonl").readlines()[-1])
    assert row["dz"] > 0 and row["dv"] > 0 and len(row["branches"]["corr"]) == 2
    assert load_worldmodel(str(tmp_path / "b/wm.pt"))[1].inner == 2
    early = args + ["--out", str(tmp_path / "e"), "--candidates", "3", "--branch-share", "1", "--latent", "first",
                    "--no-norm", "--width", "12", "--policy-coef", "0.1", "--lr-final", "1e-5"]
    main(early + ["--max-iters", "1"])
    main(early + ["--max-iters", "2"])
    enet, epred = load_worldmodel(str(tmp_path / "e/wm.pt"))
    assert isinstance(enet, EarlyLatent) and epred.out.weight.shape[1] == 12
    assert torch.equal(params(enet.net), before)
    net2, pred = load_worldmodel(str(tmp_path / "w/wm.pt"))
    assert torch.equal(params(net2), before) and sum(p.numel() for p in pred.parameters()) > 0


def test_candidate_lines_are_real_and_share_their_start():
    m = make_model()
    M, K = 4, 3
    Xs, As = _branch_game((m.genome(), m.value_head(), 0, CFG, GC, M, K, 0.3))
    assert len(Xs) > 5
    X, A = sample_branches(list(zip(Xs, As)), 12, np.random.default_rng(0))
    assert X.shape == (12 * M, K + 1, 13, N, N) and A.shape == (12 * M, K)
    for g in range(12):
        x, a = X[g * M:(g + 1) * M], A[g * M:(g + 1) * M]
        assert (x[:, 0] == x[0, 0]).all() and len(set(a[:, 0])) == M
        for i in range(M):
            for k in range(K):
                e = NativeGo(N, 7.5)
                e._board[:] = x[i, k, 0] - x[i, k, 1]
                e.play(int(a[i, k]))
                np.testing.assert_array_equal(x[i, k + 1, 1].astype(int) - x[i, k + 1, 0], e.board)


def test_difference_losses():
    m = make_model().requires_grad_(False)
    Xs, As = _branch_game((m.genome(), m.value_head(), 0, CFG, GC, 3, 2, 0.5))
    X, A = sample_branches(list(zip(Xs, As)), 6, np.random.default_rng(0))
    Z = encode_all(m, X)
    assert [q.item() for q in difference_losses(m, Z[:, 1:], Z[:, 1:], 3)] == [0, 0]
    same = Z[:, 1:].reshape(6, 3, *Z[:, 1:].shape[1:])[:, :1].expand(-1, 3, -1, -1, -1, -1).flatten(0, 1)
    np.testing.assert_allclose([q.item() for q in difference_losses(m, same, Z[:, 1:], 3)], 1, atol=1e-3)
    assert between(torch.arange(6.0), 3).tolist() == [[-1, 0, 1]] * 2
    p = Predictor(m.cfg, 1, inner=2)
    sum(difference_losses(m, unroll(p, Z[:, 0], torch.from_numpy(A)), Z[:, 1:], 3)).backward()
    assert all(q.grad.abs().sum() > 0 for q in p.stem.parameters())
    steps = iter(range(9))
    ev = evaluate_branches(m, lambda z, a: Z[:, next(steps) + 1], X, A, 3)
    np.testing.assert_allclose(ev["corr"], 1, atol=1e-5)
    assert ev["same_best"] == [1, 1]


def test_early_latent_is_the_same_network():
    m = make_model().requires_grad_(False)
    e = EarlyLatent(m)
    X, A = sample_sequences(games(m), 6, 2, np.random.default_rng(0))
    x = torch.from_numpy(X[:, 0].astype(np.float32))
    for got, want in zip(e.heads(e.encode(x)), m(x)):
        assert torch.equal(got, want)
    assert torch.equal(e.features(e.encode(x)), m.encode(x))
    for norm in (True, False):
        p = EarlyPredictor(m.cfg, 1, 2, 12, norm)
        out = unroll(p, e.encode(x), torch.from_numpy(A))
        assert out.shape == encode_all(e, X)[:, 1:].shape
        e.heads(out.flatten(0, 1))[1].sum().backward()
        assert all(q.grad is not None for q in p.parameters()) and all(q.grad is None for q in m.parameters())
