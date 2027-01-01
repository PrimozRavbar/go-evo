"""Phase 12, step 4: PPO and the latent world model trained together, with thinking during the games.

The player thinks as in ``goevo.think``: for each of its best moves it imagines a line with the recurrent
predictor P and lets the value head rate the end (Q). The policy that plays is

    softmax( policy logits(s) + beta * (Q - mean Q) )        Q only for the candidate moves

Each iteration:
1. self-play with this policy (thinking on a random share ``--think-share`` of the moves, to save time);
2. PPO on policy network, value head and beta. Q counts as part of the observation: it is stored with the
   move and gets no gradient, so PPO stays exact and as cheap as without thinking;
3. world-model (JEPA) steps for P on fresh real lines of the *updated* network, so the imagination follows
   the network. Targets are constants; this loss does not change the policy network.

With ``--jepa-coef`` > 0 steps 2 and 3 become one joint loss, L = L_PPO + jepa_coef * L_JEPA, in every PPO
minibatch: L_JEPA then trains P *and* the network's layers before the latent, so the latent can become
easier to predict. The targets come from a slowly following copy (EMA) of the network.

Starts from a copy of P9 and its predictor; ``runs/p9_s0`` is never written.

    python -m goevo.joint --out work/p12_joint_s0 --wm runs/p12_wmf_s0/wm.pt --resume
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from dataclasses import asdict, replace

import numpy as np
import torch
import torch.nn as nn

from .engine import EMPTY, make_game
from .jepa import EarlyLatent, target_variance
from .match import CHINESE
from .player import encode_planes, save_population
from .ppo import PPONet, _sample, _sym, _worker_init, allowed_moves, gae, ppo_update, save_full, sym_perm
from .think import imagine
from .worldmodel import (SHAPE, branch_positions, build, evaluate_branches, latent_level, load_worldmodel, sample_branches,
                         training_loss)


def bonus(cand, q, beta, size):
    """Thinking result as a (B, size) addition to the logits. ``cand`` (B, M) moves, ``q`` (B, M) centred Q."""
    return torch.zeros(len(cand), size).scatter_add(1, cand, beta * q)


def think(view, predictor, x, allowed, game, M, depth):
    """Q of the M best moves on the (possibly rotated) planes ``x``. -> moves (M,), Q minus its mean under
    the policy (M,), logits, value. Fewer than 2 allowed moves: all zero."""
    z0 = view.encode(torch.from_numpy(x)[None])
    logits, v = view.heads(z0)
    lg = np.where(allowed, logits[0].numpy(), -np.inf)
    cand, q = np.zeros(M, np.int64), np.zeros(M, np.float32)
    m = min(M, int(allowed.sum()))
    if M and m > 1:
        first = np.argsort(-lg, kind="stable")[:m]
        r = imagine(view, predictor, z0, first, (x[2] == 0).ravel(), depth)
        if game._passes > 0:  # a pass ends the game: its result is known
            r[first == len(allowed) - 1] = game.winner() * game.to_play
        p = np.exp(lg[first] - lg[first].max())
        cand[:m], q[:m] = first, r - (p * r).sum() / p.sum()
    return cand, q, logits[0].numpy(), float(v[0])


class JointLoss:
    """L_JEPA for ``ppo_update``: world-model loss on real lines, with gradient into the encoder."""

    def __init__(self, online, target, predictor, opt, coef, parts_coef, ema, M, batch, rng):
        self.online, self.target, self.predictor, self.opt = online, target, predictor, opt
        self.coef, self.parts_coef, self.ema, self.M, self.batch, self.rng = coef, parts_coef, ema, M, batch, rng
        self.buf, self.parts = [], []

    def minibatch_loss(self, h, act, succ, idx):
        X, A = sample_branches(self.buf, self.batch // self.M, self.rng)
        loss, parts = training_loss(self.target, self.predictor, X, A, self.M, self.parts_coef, self.online)
        self.parts.append(list(parts.values()))
        with torch.no_grad():  # collapse check: how much the latent still varies
            var = target_variance(self.target.encode(torch.from_numpy(X[::self.M, 0].astype(np.float32)))).item()
        return loss, var

    def step(self, model):
        nn.utils.clip_grad_norm_(self.predictor.parameters(), 1.0)
        self.opt.step()
        with torch.no_grad():
            for t, p in zip(self.target.net.parameters(), model.parameters()):
                t.lerp_(p, 1.0 - self.ema)


def _rebuild(shape, cfg, player):
    """(EarlyLatent or PPONet, predictor, beta) from plain state dicts."""
    from .jepa import EarlyPredictor, Predictor
    net = PPONet(cfg)
    net.load_state_dict(player["net"])
    if shape["latent"] != "last":
        net, pred = EarlyLatent(net, latent_level(shape["latent"])), EarlyPredictor(cfg, shape["blocks"], shape["inner"], shape["width"], shape["norm"])
    else:
        pred = Predictor(cfg, shape["blocks"], shape["inner"])
    pred.load_state_dict(player["pred"])
    return net.eval(), pred.eval(), player["beta"]


def _rollout(job):
    """One game; both sides think. -> (learner trajectories as in ``ppo._rollout`` plus cand / q, length)."""
    me, opp, lcol, seed, cfg, shape, gc, M, depth, share, sym = job
    rng = np.random.default_rng(seed)
    learner = _rebuild(shape, cfg, me)
    other = _rebuild(shape, cfg, opp) if opp is not None else None
    game, n = make_game(gc.board_size, gc.komi, gc.backend), gc.board_size
    traj = {1: [], -1: []}
    with torch.no_grad():
        while not game.is_over() and game.move_number < gc.max_moves:
            legal, c = game.legal_mask(), game.to_play
            allowed = allowed_moves(game, legal, gc)
            x = encode_planes(game, legal, cfg.extra_planes)
            k = int(rng.integers(8)) if sym else 0
            perm = sym_perm(n, k)
            x = np.ascontiguousarray(_sym(x, k))
            allowed = np.append(allowed[:-1][perm], allowed[-1])
            mine = other is None or c == lcol
            net, pred, beta = learner if mine else other
            cand, q, lg, v = think(net, pred, x, allowed, game, M if rng.random() < share else 0, depth)
            if len(cand) == 0:
                cand, q = np.zeros(M, np.int64), np.zeros(M, np.float32)
            lg = lg.copy()
            np.add.at(lg, cand, np.float32(beta) * q)
            a, lp = _sample(lg, allowed, rng)
            if mine:
                traj[c].append((x.astype(np.int8), allowed, a, lp, v, cand, q))
            game.play(int(perm[a]) if a < n * n else a)
    w, out = game.winner(), []
    for c, s in traj.items():
        if s:
            col = [np.stack([r[i] for r in s]) for i in range(7)]
            out.append(dict(planes=col[0], allowed=col[1], actions=col[2].astype(np.int64),
                            logp=col[3].astype(np.float32), values=col[4].astype(np.float32), cand=col[5], q=col[6],
                            reward=float(w * c), vs_self=other is None))
    return out, game.move_number


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="work/p12_joint_s0")
    ap.add_argument("--wm", default="runs/p12_wmf_s0/wm.pt", help="start: predictor and the network it belongs to")
    ap.add_argument("--hours", type=float, default=12.0)
    ap.add_argument("--max-iters", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    # thinking
    ap.add_argument("--moves", type=int, default=5, help="candidate moves")
    ap.add_argument("--depth", type=int, default=4, help="imagined moves per line")
    ap.add_argument("--beta", type=float, default=30.0, help="start value of beta (learned)")
    ap.add_argument("--beta-lr", type=float, default=1e-3, help="learning rate of log beta")
    ap.add_argument("--think-share", type=float, default=0.25, help="share of moves with thinking")
    # PPO (defaults: phase 9)
    ap.add_argument("--games", type=int, default=64)
    ap.add_argument("--p-self", type=float, default=0.5)
    ap.add_argument("--pool-size", type=int, default=20)
    ap.add_argument("--snapshot-every", type=int, default=5)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minibatch", type=int, default=2048)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--max-grad", type=float, default=0.5)
    ap.add_argument("--target-kl", type=float, default=0.03)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--no-sym", dest="sym", action="store_false")
    ap.add_argument("--max-moves", type=int, default=None)
    # world model
    ap.add_argument("--jepa-coef", type=float, default=0.0,
                    help="weight of the joint latent loss, which also trains the layers before the latent "
                         "(0 = world model trained on its own, network by PPO only)")
    ap.add_argument("--jepa-ema", type=float, default=0.99, help="with --jepa-coef: target decay per minibatch")
    ap.add_argument("--wm-steps", type=int, default=30, help="world-model steps per iteration")
    ap.add_argument("--wm-batch", type=int, default=80)
    ap.add_argument("--wm-lr", type=float, default=3e-4)
    ap.add_argument("--wm-games", type=int, default=4, help="games per iteration for its real lines")
    ap.add_argument("--wm-share", type=float, default=0.25)
    ap.add_argument("--wm-buffer", type=int, default=4000)
    for k, v in dict(feature=0.3, policy=0.1, value=1.0, latent_diff=0.3, value_diff=0.1).items():
        ap.add_argument(f"--{k.replace('_', '-')}-coef", type=float, default=v)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(argv)

    os.makedirs(a.out, exist_ok=True)
    src = torch.load(a.wm, weights_only=False)
    shape = {k: v for k, v in {"inner": 1, "latent": "last", "width": 32, "norm": True, **src}.items() if k in SHAPE}
    view, predictor = load_worldmodel(a.wm)
    early = shape["latent"] != "last"
    model = view.net if early else view
    model.requires_grad_(True)
    cfg = model.cfg
    frozen, _ = build(src["net"], shape)  # the world model's view of the current network (no gradients)
    frozen_net = frozen.net if early else frozen
    if a.jepa_coef and not early:
        raise SystemExit("--jepa-coef needs a predictor with an early latent")
    gc = replace(CHINESE, forbid_own_eye_fill=True, max_moves=a.max_moves).resolved()
    coef = {k: getattr(a, k + "_coef") for k in ("feature", "policy", "value", "latent_diff", "value_diff")}
    log_beta = nn.Parameter(torch.tensor(float(np.log(a.beta))))
    opt = torch.optim.Adam([{"params": list(model.parameters()), "lr": a.lr},
                            {"params": [log_beta], "lr": a.beta_lr}])
    wm_opt = torch.optim.Adam(predictor.parameters(), lr=a.wm_lr)
    rng = np.random.default_rng(a.seed)
    np.random.seed(a.seed)
    player = lambda: {"net": {k: v.clone() for k, v in model.state_dict().items()},
                      "pred": {k: v.clone() for k, v in predictor.state_dict().items()},
                      "beta": float(log_beta.exp().item())}
    it, elapsed, games_total = 0, 0.0, 0
    state_path, hist_path = f"{a.out}/state.pt", f"{a.out}/history.jsonl"
    if a.resume and os.path.exists(state_path):
        st = torch.load(state_path, weights_only=False)
        model.load_state_dict(st["model"])
        predictor.load_state_dict(st["predictor"])
        with torch.no_grad():
            log_beta.copy_(st["log_beta"])
        opt.load_state_dict(st["opt"])
        wm_opt.load_state_dict(st["wm_opt"])
        frozen_net.load_state_dict(st["target"])
        for o, lrs in ((opt, (a.lr, a.beta_lr)), (wm_opt, (a.wm_lr,))):
            for g, lr in zip(o.param_groups, lrs):
                g["lr"] = lr
        it, elapsed, games_total, pool_players = st["it"], st["elapsed"], st["games"], st["pool"]
        rng.bit_generator.state = st["rng"]
        with open(hist_path) as f:
            rows = [r for r in f if json.loads(r)["it"] <= it]
        with open(hist_path, "w") as f:
            f.writelines(rows)
        print(f"resumed at iteration {it}, {elapsed / 3600:.2f} h used", flush=True)
    else:
        pool_players = [player()]
        with open(f"{a.out}/config.json", "w") as f:
            json.dump({"args": vars(a), "net": asdict(cfg), "game": asdict(gc), "predictor": shape,
                       "start_net": src["net"]}, f, indent=1)
        open(hist_path, "w").close()

    pool = mp.get_context("fork").Pool(a.workers, initializer=_worker_init)
    torch.set_num_threads(a.workers)
    lines = lambda seeds, share: branch_positions(pool, frozen_net, gc, seeds, a.moves, 4, share)
    print(f"joint: PPO + world model from {a.wm}, think {a.moves}x{a.depth} on {a.think_share:.0%} of moves, "
          f"budget {a.hours} h", flush=True)
    buf = []

    joint = JointLoss(view, frozen, predictor, wm_opt, a.jepa_coef, coef, a.jepa_ema, a.moves, a.wm_batch,
                      rng) if a.jepa_coef else None

    def new_lines():
        return (buf + lines(rng.integers(2 ** 31, size=a.wm_games if buf else 4 * a.wm_games), a.wm_share))[-a.wm_buffer:]

    def save():
        torch.save({"model": model.state_dict(), "predictor": predictor.state_dict(), "log_beta": log_beta.detach(),
                    "opt": opt.state_dict(), "wm_opt": wm_opt.state_dict(), "target": frozen_net.state_dict(), "it": it, "elapsed": elapsed,
                    "games": games_total, "pool": pool_players, "rng": rng.bit_generator.state}, state_path + ".tmp")
        os.replace(state_path + ".tmp", state_path)
        info = {"it": it, "games": games_total, "hours": elapsed / 3600, "beta": float(log_beta.exp().item())}
        save_full(f"{a.out}/full.pt", model, info)
        save_population(f"{a.out}/final.pt", [model.genome()], cfg, ["final0"], info)
        torch.save({"net": f"{a.out}/full.pt", **shape, "predictor": predictor.state_dict(), **info}, f"{a.out}/wm.pt")

    while elapsed < a.hours * 3600 and (a.max_iters <= 0 or it < a.max_iters):
        t0 = time.time()
        me = player()
        jobs = []
        for k in range(a.games):
            opp = None if rng.random() < a.p_self else pool_players[int(rng.integers(len(pool_players)))]
            jobs.append((me, opp, 1 if k % 2 == 0 else -1, int(rng.integers(2 ** 31)), cfg, shape, gc, a.moves,
                         a.depth, a.think_share, a.sym))
        res = pool.map(_rollout, jobs, chunksize=1)
        t1 = time.time()
        trajs = [t for r in res for t in r[0]]
        cat = lambda k: np.concatenate([t[k] for t in trajs])
        adv, ret = zip(*[gae(t["values"], t["reward"], a.lam) for t in trajs])
        cand, q = torch.from_numpy(cat("cand")), torch.from_numpy(cat("q"))
        if joint:
            buf, parts = new_lines(), []
            joint.buf, joint.parts = buf, parts
        stats = ppo_update(model, opt, (cat("planes"), cat("allowed"), cat("actions"), cat("logp"),
                                        np.concatenate(adv), np.concatenate(ret)), a, joint,
                           adjust=lambda lg, i: lg + bonus(cand[i], q[i], log_beta.exp(), lg.shape[1]))
        t2 = time.time()
        if not joint:
            frozen_net.load_state_dict(model.state_dict())
            buf, parts = new_lines(), []
        for _ in range(0 if joint else a.wm_steps):
            X, A = sample_branches(buf, a.wm_batch // a.moves, rng)
            loss, p = training_loss(frozen, predictor, X, A, a.moves, coef)
            wm_opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(predictor.parameters(), 1.0)
            wm_opt.step()
            parts.append(list(p.values()))
        it += 1
        games_total += a.games
        if it % a.snapshot_every == 0:
            pool_players = (pool_players + [player()])[-a.pool_size:]
        elapsed += time.time() - t0
        pw = [t["reward"] > 0 for t in trajs if not t["vs_self"]]
        wm = dict(zip(("loss", "kl", "vl", "dz", "dv"), np.mean(parts, 0).tolist())) if parts else {}
        rec = dict(it=it, hours=round(elapsed / 3600, 4), games=games_total, steps=len(cand),
                   moves=float(np.mean([r[1] for r in res])), win_vs_pool=float(np.mean(pw)) if pw else None,
                   beta=float(log_beta.exp().item()), t_play=round(t1 - t0, 1), t_ppo=round(t2 - t1, 1),
                   t_wm=round(time.time() - t2, 1), **stats, wm=wm)
        msg = (f"[joint] it {it:4d} {elapsed / 3600:5.2f}h moves={rec['moves']:.0f} ent={stats['ent']:.2f} "
               f"kl={stats['kl']:.4f} vl={stats['vl']:.3f} beta={rec['beta']:.1f} wm_loss={wm.get('loss', 0):.3f} "
               f"wm_dz={wm.get('dz', 0):.3f} ({rec['t_play']}+{rec['t_ppo']}+{rec['t_wm']}s)")
        if it == 1 or it % a.eval_every == 0:  # fresh positions of the current network
            Xe, Ae = sample_branches(lines(2 ** 31 + 5000 + np.arange(4), a.wm_share / 2), 100,
                                     np.random.default_rng(1), sym=False)
            rec["branches"] = evaluate_branches(frozen, predictor, Xe, Ae, a.moves)
            msg += " corr=" + "/".join(f"{v:.2f}" for v in rec["branches"]["corr"])
        print(msg, flush=True)
        with open(hist_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        save()
    pool.close()
    pool.join()
    print(f"done: {it} iterations, {elapsed / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
