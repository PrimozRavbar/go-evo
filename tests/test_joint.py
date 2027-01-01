"""Phase 12, step 4: PPO with thinking + world model (goevo.joint)."""
import json
from dataclasses import replace

import numpy as np
import torch

from goevo.engine import make_game
from goevo.joint import _rollout, bonus, main, think
from goevo.match import CHINESE
from goevo.player import encode_planes
from goevo.ppo import allowed_moves, load_full
from goevo.think import choose, match
from goevo.worldmodel import SHAPE, load_worldmodel

WM = "runs/p12_wmf_s0/wm.pt"
GC = replace(CHINESE, forbid_own_eye_fill=True, max_moves=40).resolved()


def setup():
    view, pred = load_worldmodel(WM)
    d = torch.load(WM, weights_only=False)
    me = {"net": view.net.state_dict(), "pred": pred.state_dict(), "beta": 30.0}
    return view, pred, me, {k: d[k] for k in SHAPE}


def test_think_agrees_with_the_match_player():
    view, pred, *_ = setup()
    g, rng = make_game(19, 7.5, "auto"), np.random.default_rng(3)
    for _ in range(50):
        g.play(int(rng.choice(np.flatnonzero(g.legal_mask()[:-1]))))
        legal = g.legal_mask()
        allowed = allowed_moves(g, legal, GC)
        with torch.no_grad():
            cand, q, lg, _ = think(view, pred, encode_planes(g, legal, 2), allowed, g, 5, 3)
        assert set(cand) <= set(np.flatnonzero(allowed)) and q.any()
        want, _ = choose(view, pred, g, GC, 5, 3, 1e3)
        assert cand[np.argmax(lg[cand] + 1e3 * q)] == want


def test_stored_log_probs_match_the_ppo_policy():
    """Log-prob at play time = log-prob recomputed in the update (PPO ratio starts at 1), with and without thinking."""
    view, _, me, shape = setup()
    for opp in (None, me):
        for t in _rollout((me, opp, 1, 0, view.cfg, shape, GC, 5, 2, 0.5, True))[0]:
            thought = np.abs(t["q"]).sum(1) > 0
            assert 0 < thought.sum() < len(thought)
            with torch.no_grad():
                lg, v = view.net(torch.from_numpy(t["planes"].astype(np.float32)))
                lg = lg + bonus(torch.from_numpy(t["cand"]), torch.from_numpy(t["q"]), 30.0, lg.shape[1])
                lp = torch.log_softmax(lg.masked_fill(~torch.from_numpy(t["allowed"]), -1e9), 1)
            np.testing.assert_allclose(lp.numpy()[np.arange(len(lp)), t["actions"]], t["logp"], atol=2e-3)
            np.testing.assert_allclose(v.numpy(), t["values"], atol=1e-4)


def test_bonus_gradient_reaches_beta_only_through_thinking():
    beta = torch.tensor(2.0, requires_grad=True)
    b = bonus(torch.tensor([[1, 3], [0, 0]]), torch.tensor([[0.5, -0.5], [0.0, 0.0]]), beta, 5)
    assert b.tolist() == [[0, 1, 0, -1, 0], [0] * 5]
    b[0, 1].backward()
    assert beta.grad.item() == 0.5


def test_joint_script_trains_both_and_keeps_p9(tmp_path):
    p9 = open("runs/p9_s0/full.pt", "rb").read()
    out = str(tmp_path / "j")
    args = ["--out", out, "--wm", WM, "--games", "2", "--workers", "2", "--depth", "1", "--max-moves", "24",
            "--epochs", "1", "--minibatch", "64", "--wm-steps", "1", "--wm-batch", "10", "--wm-games", "1",
            "--wm-share", "1", "--snapshot-every", "1", "--eval-every", "100", "--resume"]
    main(args + ["--max-iters", "1"])
    main(args + ["--max-iters", "2"])
    hist = [json.loads(r) for r in open(out + "/history.jsonl")]
    assert [h["it"] for h in hist] == [1, 2] and hist[1]["beta"] != 30
    (new, npred), (old, opred) = load_worldmodel(out + "/wm.pt"), load_worldmodel(WM)
    for x, y in ((new, old), (npred, opred)):
        assert any(not torch.equal(p, q) for p, q in zip(x.parameters(), y.parameters()))
    assert open("runs/p9_s0/full.pt", "rb").read() == p9
    assert load_full(out + "/full.pt").cfg == old.cfg
    wr, _ = match(out + "/wm.pt", 2, workers=2, opening=4, max_moves=12, depth=1, opp=WM, opp_beta=30.0)
    assert 0 <= wr <= 1


def test_joint_loss_trains_predictor_and_only_the_layers_before_the_latent():
    from goevo.jepa import EarlyLatent, EarlyPredictor
    from goevo.worldmodel import training_loss
    online, target = (EarlyLatent(load_full("runs/p9_s0/full.pt"), 2) for _ in range(2))
    target.requires_grad_(False)
    pred = EarlyPredictor(online.cfg, 1, 1, 8, False)
    rng = np.random.default_rng(0)
    X, A = rng.integers(0, 2, size=(6, 3, 13, 19, 19)).astype(np.int8), rng.integers(0, 362, size=(6, 2))
    coef = dict(feature=0.3, policy=0.1, value=1.0, latent_diff=0.3, value_diff=0.1)
    x = torch.from_numpy(X[:, 0].astype(np.float32))
    for got, want in zip(online(x), online.heads(online.encode(x))):
        torch.testing.assert_close(got, want)
    training_loss(target, pred, X, A, 3, coef, online)[0].backward()
    before = {id(p) for p in online.encoder_parameters()}
    assert len(before) == 2 + 2 * 8
    for p in online.net.parameters():
        assert (p.grad is not None and p.grad.abs().sum() > 0) == (id(p) in before)
    assert all(p.grad is None for p in target.parameters())
    assert all(p.grad is not None for p in pred.parameters())


def test_joint_script_with_joint_loss(tmp_path):
    from goevo.jepa import EarlyPredictor
    from goevo.worldmodel import load_worldmodel as load
    cfg = load_full("runs/p9_s0/full.pt").cfg
    shape = dict(blocks=1, inner=1, latent="block2", width=8, norm=False)
    wm = str(tmp_path / "wm.pt")
    torch.save({"net": "runs/p9_s0/full.pt", **shape, "predictor": EarlyPredictor(cfg, 1, 1, 8, False).state_dict()}, wm)
    args = ["--out", str(tmp_path / "j"), "--wm", wm, "--games", "2", "--workers", "2", "--depth", "1", "--max-moves", "24",
            "--epochs", "1", "--minibatch", "64", "--wm-batch", "10", "--wm-games", "1", "--wm-share", "1",
            "--jepa-coef", "0.1", "--eval-every", "100", "--resume"]
    main(args + ["--max-iters", "1"])
    main(args + ["--max-iters", "2"])
    hist = [json.loads(r) for r in open(tmp_path / "j/history.jsonl")]
    assert len(hist) == 2 and all(h["jepa_var"] > 0 and h["wm"]["loss"] > 0 for h in hist)
    assert load(str(tmp_path / "j/wm.pt"))[0].level == 2
