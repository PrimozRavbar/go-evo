"""Phase 12: latent world model (goevo.jepa) and its hooks in goevo.ppo."""
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from goevo import GameConfig, NativeGo, NetConfig, random_genome
from goevo.engine import liberty_map
from goevo.jepa import JEPA, Predictor, action_planes, load_jepa
from goevo.ppo import PPONet, _rollout, gae, load_full, main, ppo_update

N = 9
CFG = NetConfig(board_size=N, arch="resnet", channels=8, blocks=2, extra_planes=2)
GC = GameConfig(board_size=N, pass_rule="free", forbid_own_eye_fill=True, max_moves=120).resolved()
ARGS = SimpleNamespace(epochs=2, minibatch=64, clip=0.2, vf_coef=0.5, ent_coef=0.01, max_grad=0.5, target_kl=1e9)


def make_model(seed=0):
    torch.manual_seed(seed)
    m = PPONet(CFG)
    m.set_genome(random_genome(CFG, np.random.default_rng(seed)))
    return m


def rollout(m, seed=0, sym=True, successors=True, opp=None, gc=GC):
    return _rollout((m.genome(), m.value_head(), opp, 1, seed, CFG, gc, sym, successors))[0]


def batch_of(trajs):
    cat = lambda k: np.concatenate([t[k] for t in trajs])
    adv, ret = zip(*[gae(t["values"], t["reward"]) for t in trajs])
    return ((cat("planes"), cat("allowed"), cat("actions"), cat("logp"), np.concatenate(adv), np.concatenate(ret)),
            (cat("next_planes"), cat("next_valid")))


def params(m):
    return torch.nn.utils.parameters_to_vector(m.parameters()).detach().clone()


# ------------------------------------------------------------------ shapes, action encoding
def test_p9_checkpoint_shapes():
    m = load_full("runs/p9_s0/full.pt")
    x = torch.rand(3, 13, 19, 19)
    z = m.encode(x)
    assert z.shape == (3, 32, 19, 19)
    out = Predictor(m.cfg)(z, torch.tensor([0, 200, 361]))
    assert out.shape == z.shape and out.abs().max() <= 1
    # forward was split into encode + heads: the policy must still be the original ResNet
    logits, v = m(x)
    assert torch.equal(logits, m.pi(x)) and v.shape == (3,)


def test_action_planes():
    p = action_planes(torch.tensor([0, 2 * N + 5, N * N]), N)
    assert p.shape == (3, 2, N, N)
    assert p[0, 0, 0, 0] == 1 and p[0].sum() == 1
    assert p[1, 0, 2, 5] == 1 and p[1].sum() == 1
    assert (p[2, 0] == 0).all() and (p[2, 1] == 1).all()


# ------------------------------------------------------------------ successor states
@pytest.mark.parametrize("sym", [False, True])
def test_successors_are_the_real_next_positions(sym):
    """Replay every stored move on the independent python engine, in the stored orientation."""
    captures = passes = 0
    for seed in range(4):
        for t in rollout(make_model(seed), seed, sym):
            for x, a, xn, ok in zip(t["planes"], t["actions"], t["next_planes"], t["next_valid"]):
                if not ok:
                    continue
                g = NativeGo(N, 7.5)
                g._board[:] = x[0] - x[1]          # mover = Black here
                g.play(int(a))
                np.testing.assert_array_equal(xn[0], g.board == -1)  # opponent is to move now
                np.testing.assert_array_equal(xn[1], g.board == 1)
                libs = liberty_map(g.board)
                for k, own in ((4, xn[0]), (7, xn[1])):
                    np.testing.assert_array_equal(xn[k], own * (libs == 1))
                    np.testing.assert_array_equal(xn[k + 2], own * (libs >= 3))
                assert (xn[11] == (a == N * N)).all()   # "opponent just passed"
                assert (xn[12] == 1 - x[12]).all()      # colour flips
                captures += xn[0].sum() < x[1].sum()
                passes += a == N * N
    assert captures > 0 and passes > 0


def test_successor_validity_and_pairing():
    m = make_model()
    own = rollout(m, sym=False)
    assert sum((~t["next_valid"]).sum() for t in own) == 1  # only the game's very last move
    b, w = own if own[0]["planes"][0, 12, 0, 0] == 1 else own[::-1]
    k = min(len(b["actions"]), len(w["actions"])) - 1
    np.testing.assert_array_equal(b["next_planes"][:k], w["planes"][:k])
    np.testing.assert_array_equal(w["next_planes"][:k], b["planes"][1:k + 1])
    (t,) = rollout(m, opp=make_model(1).genome())           # pool game: learner's moves only
    assert len(t["next_planes"]) == len(t["next_valid"]) == len(t["actions"])
    assert (~t["next_valid"]).sum() <= 1


def test_collecting_successors_does_not_change_the_game():
    m = make_model()
    for p, q in zip(rollout(m, successors=False), rollout(m, successors=True)):
        assert "next_planes" not in p
        for k in p:
            np.testing.assert_array_equal(p[k], q[k])


# ------------------------------------------------------------------ gradients, updates
def loss_inputs(m):
    (X, _, A, *_), (XN, V) = batch_of(rollout(m))
    return torch.from_numpy(X.astype(np.float32)), torch.from_numpy(A), torch.from_numpy(XN.astype(np.float32)), \
        torch.from_numpy(V)


@pytest.mark.parametrize("detach", [False, True])
def test_gradient_flow(detach):
    m = make_model()
    j = JEPA(m, detach=detach)
    X, A, XN, V = loss_inputs(m)
    loss, var = j.loss(m.encode(X), A, XN, V)
    loss.backward()
    assert loss.item() > 0 and var > 0
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in j.predictor.parameters())
    assert all(p.grad is None and not p.requires_grad for p in j.target.parameters())
    trunk = [m.pi.stem.weight, m.pi.blocks[0].c1.weight, m.pi.norm.weight]
    heads = [*m.pi.point.parameters(), *m.pi.pass_.parameters(), *m.v1.parameters(), *m.v2.parameters()]
    assert all((p.grad is None) == detach for p in trunk)
    assert all(p.grad is None for p in heads)


def test_loss_ignores_rows_without_successor():
    m = make_model()
    j = JEPA(m)
    X, A, XN, V = loss_inputs(m)
    z = m.encode(X)
    junk = XN.clone()
    junk[~V] = 5.0
    assert (~V).any() and torch.equal(j.loss(z, A, XN, V)[0], j.loss(z, A, junk, V)[0])
    none, _ = j.loss(z, A, XN, torch.zeros_like(V))
    none.backward()
    assert none.item() == 0


def test_target_is_ema():
    m = make_model()
    j = JEPA(m, ema=0.9)
    old = params(j.target)
    assert torch.equal(old, params(m))
    with torch.no_grad():
        for p in m.parameters():
            p.add_(1.0)
    online = params(m)
    j.step(m)
    torch.testing.assert_close(params(j.target), 0.9 * old + 0.1 * online)
    assert torch.equal(params(m), online)


def test_detached_loss_leaves_ppo_update_unchanged_and_attached_does_not():
    out = []
    for kw in (None, dict(detach=True), dict(detach=False)):
        m = make_model()
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        batch, succ = batch_of(rollout(m))
        np.random.seed(0)
        j = JEPA(m, coef=1.0, **kw) if kw else None
        stats = ppo_update(m, opt, batch, ARGS, j, succ if j else None)
        assert ("jepa" in stats) == (j is not None)
        out.append(params(m))
    assert torch.equal(out[0], out[1])
    assert not torch.equal(out[0], out[2])


def test_predictor_can_learn_and_uses_the_move():
    m = make_model()
    j = JEPA(m, lr=3e-3, detach=True)
    X, A, XN, V = loss_inputs(m)
    X, A, XN, V = X[:64], A[:64], XN[:64], V[:64]
    z = m.encode(X).detach()
    first = j.loss(z, A, XN, V)[0].item()
    for _ in range(150):
        j.opt.zero_grad()
        loss = j.loss(z, A, XN, V)[0]
        loss.backward()
        j.step(m)
    wrong = j.loss(z, A.roll(1), XN, V)[0].item()
    assert loss.item() < 0.5 * first
    assert wrong > 1.2 * loss.item()


# ------------------------------------------------------------------ whole training script
def small_run(out, *extra):
    main(["--out", str(out), "--rules", "chinese", "--ban-eye-fill", "--channels", "4", "--blocks", "1", "--sym",
          "--games", "2", "--workers", "2", "--minibatch", "512", "--epochs", "1", "--bench-every", "0", *extra])


def test_training_script_init_resume_and_eval(tmp_path):
    from goevo.eval_jepa import evaluate
    small_run(tmp_path / "base", "--max-iters", "1")
    st = torch.load(tmp_path / "base/state.pt", weights_only=False)
    assert "jepa" not in st and not (tmp_path / "base/jepa.pt").exists()
    init = ("--init", str(tmp_path / "base/full.pt"), "--jepa-coef", "0.1")
    small_run(tmp_path / "j", *init, "--max-iters", "1")
    small_run(tmp_path / "j", *init, "--max-iters", "2", "--resume")
    hist = [json.loads(l) for l in open(tmp_path / "j/history.jsonl")]
    # (the baseline's --resume drops the last completed row, so only iteration 2 is left)
    assert hist[-1]["it"] == 2 and all(h["jepa"] > 0 and h["jepa_var"] > 0 for h in hist)
    with pytest.raises(SystemExit):
        small_run(tmp_path / "j", "--max-iters", "3", "--resume")
    m = load_full(str(tmp_path / "j/full.pt"))
    j = load_jepa(str(tmp_path / "j/jepa.pt"), m)
    gc = replace(GC, board_size=19, max_moves=60)
    trajs = _rollout((m.genome(), m.value_head(), None, 1, 0, m.cfg, gc, True, True))[0]
    (X, _, A, *_), (XN, V) = batch_of(trajs)
    res = evaluate(m, j, X[V], A[V], XN[V], np.random.default_rng(0))
    assert res["n all moves"] == V.sum() and np.isfinite(res["error all moves"])
