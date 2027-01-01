"""Phase 12: train the recurrent latent world model alone, with the policy network frozen.

    z_t = encoder(s_t),   zhat_t+1 = P(z_t, a_t),   zhat_t+2 = P(zhat_t+1, a_t+1), ...

The predictor (``goevo.jepa.Predictor``) is unrolled for ``--unroll`` real moves on its own output;
every step is compared with the frozen encoder's features of the real position. The policy network
(``--net``) plays the games and is never changed, so there is no PPO, no EMA and no collapse.

States are seen by the player to move, so the view swaps at every step, and ``net.heads(zhat)`` gives
the policy and value of the player to move in the imagined position.

    python -m goevo.worldmodel --out work/p12_wm_s0 --hours 2 --resume

``--candidates M`` trains on alternatives: from one position, each of the policy's M best moves is
played on a real board and continued with the policy's best replies. Extra losses on the *differences*
between the M lines make the predictor tell the moves apart, which is what choosing a move needs.
"""
from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import os
import time
from dataclasses import replace

import numpy as np
import torch
import torch.nn as nn

from .jepa import EarlyLatent, EarlyPredictor, Predictor, target_variance
from .engine import make_game
from .match import CHINESE
from .player import encode_planes
from .ppo import (PPONet, _rollout, _sample, _sym, _worker_init, allowed_moves, load_full, load_value_head,
                  sym_perm)


def full_game(trajs):
    """Both sides of one ``_rollout`` self-play game (without ``sym``) -> planes (T, P, n, n), moves (T,)."""
    sides = sorted(trajs, key=lambda t: -t["planes"][0, 12, 0, 0])  # plane 12: mover is Black; Black starts
    T = sum(len(t["actions"]) for t in sides)
    X = np.empty((T,) + sides[0]["planes"].shape[1:], np.int8)
    A = np.empty(T, np.int64)
    for k, t in enumerate(sides):
        X[k::2], A[k::2] = t["planes"], t["actions"]
    return X, A


def play_games(pool, net, gc, seeds):
    """Self-play games of the frozen network (moves sampled at temperature 1, as in its training)."""
    pol, vh = net.genome(), net.value_head()
    jobs = [(pol, vh, None, 1, int(s), net.cfg, gc, False, False) for s in seeds]
    return [full_game(r[0]) for r in pool.map(_rollout, jobs, chunksize=1)]


def sample_sequences(games, batch, K, rng, sym=True):
    """``batch`` random stretches of K moves: planes (batch, K + 1, P, n, n), moves (batch, K).

    One random board symmetry per stretch, the same for all its positions and moves."""
    starts = np.array([max(len(A) - K, 0) for _, A in games])
    X_out, A_out = [], []
    for g in rng.choice(len(games), size=batch, p=starts / starts.sum()):
        X, A = games[g]
        t, k = int(rng.integers(starts[g])), int(rng.integers(8)) if sym else 0
        n = X.shape[-1]
        inv = np.append(np.argsort(sym_perm(n, k)), n * n)  # original point -> transformed point; pass stays
        X_out.append(_sym(X[t:t + K + 1], k))
        A_out.append(inv[A[t:t + K]])
    return np.stack(X_out), np.stack(A_out)


def _branch_game(job):
    """One self-play game; at a share ``p`` of its positions, M real lines of K moves: the policy's M best
    moves, each continued with its best replies. -> planes (G, M, K + 1, P, n, n), moves (G, M, K).

    Positions where a line would end the game, or with fewer than M moves, are skipped."""
    pol, vh, seed, cfg, gc, M, K, p = job
    net = PPONet(cfg).eval()
    net.set_genome(pol)
    load_value_head(net, vh)
    rng = np.random.default_rng(seed)
    game, Xs, As = make_game(gc.board_size, gc.komi, gc.backend), [], []

    def look(g):
        legal = g.legal_mask()
        return encode_planes(g, legal, cfg.extra_planes), allowed_moves(g, legal, gc)

    def lines(x0, first):
        gs = [copy.deepcopy(game) for _ in first]
        X, A, a = [np.stack([x0] * len(first))], [], first
        for k in range(K):
            A.append(a)
            for g, m in zip(gs, a):
                g.play(int(m))
            if any(g.is_over() for g in gs):
                return None
            obs = [look(g) for g in gs]
            X.append(np.stack([o[0] for o in obs]))
            if k < K - 1:
                z = net(torch.from_numpy(X[-1]))[0].numpy()
                a = np.where(np.stack([o[1] for o in obs]), z, -np.inf).argmax(1)
        return np.stack(X, 1).astype(np.int8), np.stack(A, 1)

    with torch.no_grad():
        while not game.is_over() and game.move_number < gc.max_moves:
            x, allowed = look(game)
            z = net(torch.from_numpy(x)[None])[0][0].numpy()
            if rng.random() < p and allowed.sum() >= M:
                got = lines(x, np.argsort(-np.where(allowed, z, -np.inf), kind="stable")[:M])
                if got is not None:
                    Xs.append(got[0])
                    As.append(got[1])
            game.play(_sample(z, allowed, rng)[0])
    return Xs, As


def branch_positions(pool, net, gc, seeds, M, K, p=0.25):
    """-> list of (planes (M, K + 1, P, n, n), moves (M, K)), one per position."""
    pol, vh = net.genome(), net.value_head()
    res = pool.map(_branch_game, [(pol, vh, int(s), net.cfg, gc, M, K, p) for s in seeds], chunksize=1)
    return [g for Xs, As in res for g in zip(Xs, As)]


def sample_branches(groups, n_groups, rng, sym=True):
    """Random positions with all their lines -> planes (n_groups * M, K + 1, ...), moves (n_groups * M, K).

    One random symmetry per position, the same for all its lines."""
    X_out, A_out = [], []
    for g in rng.choice(len(groups), size=n_groups, replace=n_groups > len(groups)):
        X, A = groups[g]
        n, k = X.shape[-1], int(rng.integers(8)) if sym else 0
        inv = np.append(np.argsort(sym_perm(n, k)), n * n)
        X_out.append(_sym(X, k))
        A_out.append(inv[A])
    return np.concatenate(X_out), np.concatenate(A_out)


def encode_all(net, X, chunk=1024):
    """(B, K + 1, P, n, n) planes -> (B, K + 1, C, n, n) features of the frozen encoder."""
    flat = torch.from_numpy(X.reshape((-1,) + X.shape[2:]).astype(np.float32))
    with torch.no_grad():
        z = torch.cat([net.encode(c) for c in flat.split(chunk)])
    return z.reshape(X.shape[:2] + z.shape[1:])


def unroll(predictor, z0, actions):
    """Feed the predictor its own output along ``actions`` (B, K). Returns (B, K, C, n, n)."""
    out, z = [], z0
    for k in range(actions.shape[1]):
        z = predictor(z, actions[:, k])
        out.append(z)
    return torch.stack(out, 1)


def latent_loss(pred, target):
    """Mean over the K steps of the normalised error (1 = no better than the mean features)."""
    return ((pred - target) ** 2).mean() / target_variance(target.flatten(0, 1))


def head_loss(net, pred, target, planes):
    """The frozen heads must read the imagined positions like the real ones.

    Returns (KL(policy on real || policy on imagined) over the legal moves, value squared error).
    ``planes``: the real positions (B, K, P, n, n), for their legal moves."""
    legal = torch.from_numpy(planes[:, :, 3].reshape(-1, planes.shape[-1] ** 2) != 0)
    illegal = ~torch.cat([legal, torch.ones(len(legal), 1, dtype=torch.bool)], 1)
    with torch.no_grad():
        lp, v = net.heads(target.flatten(0, 1))
    lq, w = net.heads(pred.flatten(0, 1))
    lp, lq = (torch.log_softmax(q.masked_fill(illegal, -1e9), 1) for q in (lp, lq))
    return (lp.exp() * (lp - lq)).sum(1).mean(), ((v - w) ** 2).mean()


def between(x, M):
    """x (G * M, ...) minus its mean over the M lines of the same position."""
    x = x.reshape((-1, M) + x.shape[1:])
    return x - x.mean(1, keepdim=True)


def line_values(net, Z):
    """(B, K, C, n, n) -> (B, K) values."""
    return net.heads(Z.flatten(0, 1))[1].reshape(Z.shape[:2])


def difference_losses(net, pred, target, M):
    """Errors in the differences between the M lines of a position, for the features and for the value.

    Both are divided by the size of the real differences: 1 = no better than "all moves are the same"."""
    dz, dz_hat = between(target, M), between(pred, M)
    with torch.no_grad():
        dv = between(line_values(net, target), M)
    dv_hat = between(line_values(net, pred), M)
    return (((dz_hat - dz) ** 2).mean() / (dz ** 2).mean().clamp_min(1e-6),
            ((dv_hat - dv) ** 2).mean() / (dv ** 2).mean().clamp_min(1e-9))


def training_loss(net, predictor, X, A, M, coef, online=None):
    """All losses of the world model on one batch. ``net``: frozen network or ``EarlyLatent``; ``M``: lines
    per position (0 = no difference losses). -> (total, {name: value})

    ``online``: a trainable ``EarlyLatent``. The start latent then comes from its encoder *with* gradient, so
    the loss also trains the layers before the latent; ``net`` still gives all targets."""
    Z = encode_all(net, X)
    z0 = Z[:, 0] if online is None else online.encode(torch.from_numpy(X[:, 0].astype(np.float32)))
    pred, target = unroll(predictor, z0, torch.from_numpy(A)), Z[:, 1:]
    zero = torch.zeros(())
    total = latent = latent_loss(pred, target)
    if isinstance(net, EarlyLatent):  # from here on everything is measured after the rest of the frozen trunk
        shp = pred.shape[:2] + (-1,) + pred.shape[3:]
        with torch.no_grad():
            target = net.features(target.flatten(0, 1)).reshape(shp)
        pred = net.features(pred.flatten(0, 1)).reshape(shp)
        total = total + coef["feature"] * latent_loss(pred, target)
        net = net.net
    kl, vl = head_loss(net, pred, target, X[:, 1:]) if coef["policy"] or coef["value"] else (zero, zero)
    dz, dv = difference_losses(net, pred, target, M) if M else (zero, zero)
    total = (total + coef["policy"] * kl + coef["value"] * vl
             + coef["latent_diff"] * dz + coef["value_diff"] * dv)
    return total, dict(loss=latent.item(), kl=kl.item(), vl=vl.item(), dz=dz.item(), dv=dv.item())


@torch.no_grad()
def evaluate_branches(net, predictor, X, A, M):
    """Per number of imagined moves: correlation between the imagined and real value differences of the M
    lines, size of the differences (std), and how often the best-valued line is the same."""
    Z = encode_all(net, X)
    w = line_values(net, unroll(predictor, Z[:, 0], torch.from_numpy(A)))
    v = line_values(net, Z[:, 1:])
    out = {k: [] for k in ("corr", "std_real", "std_imagined", "same_best")}
    for k in range(A.shape[1]):
        a, b = between(w[:, k], M), between(v[:, k], M)
        out["corr"].append(((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-9)).item())
        out["std_real"].append(b.pow(2).mean().sqrt().item())
        out["std_imagined"].append(a.pow(2).mean().sqrt().item())
        s = -1 if k % 2 == 0 else 1  # after an odd number of moves the value is the opponent's
        out["same_best"].append(((s * a).argmax(1) == (s * b).argmax(1)).float().mean().item())
    return out


@torch.no_grad()
def evaluate(net, predictor, X, A, rng):
    """Per number of imagined moves k = 1..K, on held-out games. Each value is a list of length K.

    error             normalised error; error_capture: where the k-th move captured
    error_wrong       same, but the k-th move is replaced by another legal one (must be clearly worse)
    policy_kl, top1   heads on the imagined vs the real position (legal moves only)
    value_diff        |value(imagined) - value(real)|; value_spread: the same for always guessing the mean"""
    N2, K = X.shape[-1] ** 2, A.shape[1]
    Z, acts = encode_all(net, X), torch.from_numpy(A)
    var = target_variance(Z[:, 1:].flatten(0, 1))
    pred = unroll(predictor, Z[:, 0], acts)
    out = {k: [] for k in ("error", "error_capture", "n_capture", "error_wrong", "policy_kl", "top1",
                           "value_diff", "value_spread")}
    for k in range(K):
        x, xn, tgt = X[:, k], X[:, k + 1], Z[:, k + 1]
        wrong = A[:, k].copy()
        for i in range(len(wrong)):
            legal = np.append(np.flatnonzero(x[i, 3]), N2)
            legal = legal[legal != wrong[i]]
            if len(legal):
                wrong[i] = rng.choice(legal)
        prev = Z[:, 0] if k == 0 else pred[:, k - 1]
        e = ((pred[:, k] - tgt) ** 2).mean((1, 2, 3)) / var
        ew = ((predictor(prev, torch.from_numpy(wrong)) - tgt) ** 2).mean((1, 2, 3)) / var
        cap = torch.from_numpy(xn[:, 0].sum((1, 2), dtype=int) < x[:, 1].sum((1, 2), dtype=int))
        illegal = torch.from_numpy(np.pad(xn[:, 3].reshape(len(xn), -1) == 0, ((0, 0), (0, 1))))
        (lp, v), (lq, w) = net.heads(tgt), net.heads(pred[:, k])
        lp, lq = (torch.log_softmax(q.masked_fill(illegal, -1e9), 1) for q in (lp, lq))
        out["error"].append(e.mean().item())
        out["n_capture"].append(int(cap.sum()))
        out["error_capture"].append(e[cap].mean().item() if cap.any() else None)
        out["error_wrong"].append(ew.mean().item())
        out["policy_kl"].append((lp.exp() * (lp - lq)).sum(1).mean().item())
        out["top1"].append((lp.argmax(1) == lq.argmax(1)).float().mean().item())
        out["value_diff"].append((v - w).abs().mean().item())
        out["value_spread"].append((v - v.mean()).abs().mean().item())
    return out


SHAPE = ("blocks", "inner", "latent", "width", "norm")  # what defines the predictor, saved with it
OLD = {"inner": 1, "latent": "last", "width": 32, "norm": True}  # files from before these existed


def latent_level(latent):
    """"first" -> 0 (after the first conv), "block2" -> 2 (after the second residual block)."""
    return 0 if latent == "first" else int(latent.removeprefix("block"))


def build(net_path, d):
    """(frozen network, new predictor) for the predictor settings in ``d``."""
    d = {**OLD, **d}
    net = load_full(net_path).requires_grad_(False)
    if d["latent"] == "last":
        return net, Predictor(net.cfg, d["blocks"], d["inner"])
    return EarlyLatent(net, latent_level(d["latent"])), EarlyPredictor(net.cfg, d["blocks"], d["inner"], d["width"], d["norm"])


def load_worldmodel(path: str):
    """Load ``wm.pt``: (frozen policy + value network it belongs to, predictor), both in eval mode.

    With the early latent the network is wrapped in ``EarlyLatent`` (same outputs, other latent)."""
    d = torch.load(path, weights_only=False)
    net, pred = build(d["net"], d)
    pred.load_state_dict(d["predictor"])
    return net, pred.eval()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="work/p12_wm_s0")
    ap.add_argument("--net", default="runs/p9_s0/full.pt", help="frozen policy + value network")
    ap.add_argument("--hours", type=float, default=2.0)
    ap.add_argument("--max-iters", type=int, default=0, help="stop after this many iterations (0 = no limit)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default="", help="start a new run from the predictor in this wm.pt")
    ap.add_argument("--policy-coef", type=float, default=0.0,
                    help="weight of the policy-head KL between imagined and real positions")
    ap.add_argument("--value-coef", type=float, default=0.0,
                    help="weight of the squared value-head difference between imagined and real positions")
    ap.add_argument("--unroll", type=int, default=4, help="imagined moves in a row during training")
    ap.add_argument("--blocks", type=int, default=2, help="residual blocks of the predictor")
    ap.add_argument("--inner", type=int, default=1, help="rounds through the predictor's blocks per move")
    ap.add_argument("--latent", choices=["last", "first"] + [f"block{k}" for k in range(1, 7)], default="last",
                    help="what is predicted: the features the heads read, or the output of the first conv / block k")
    ap.add_argument("--width", type=int, default=32, help="with an early --latent: channels of the predictor")
    ap.add_argument("--no-norm", dest="norm", action="store_false", help="with an early --latent: no normalisation")
    ap.add_argument("--feature-coef", type=float, default=0.3,
                    help="with an early --latent: weight of the error in the last-layer features")
    ap.add_argument("--candidates", type=int, default=0,
                    help="train on real lines for this many candidate moves per position (0 = the played moves)")
    ap.add_argument("--branch-share", type=float, default=0.25, help="share of positions with candidate lines")
    ap.add_argument("--branch-buffer", type=int, default=8000, help="positions kept in memory")
    ap.add_argument("--latent-diff-coef", type=float, default=0.3, help="with --candidates: feature differences")
    ap.add_argument("--value-diff-coef", type=float, default=0.3, help="with --candidates: value differences")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-final", type=float, default=None,
                    help="learning rate falls linearly from --lr to this over --hours (default: constant)")
    ap.add_argument("--batch", type=int, default=128, help="sequences per step")
    ap.add_argument("--steps", type=int, default=50, help="training steps per iteration")
    ap.add_argument("--games", type=int, default=16, help="new games per iteration")
    ap.add_argument("--buffer", type=int, default=256, help="games kept in memory")
    ap.add_argument("--max-grad", type=float, default=1.0)
    ap.add_argument("--max-moves", type=int, default=None, help="game length cap (default: as in training)")
    ap.add_argument("--eval-every", type=int, default=10, help="iterations between evaluations")
    ap.add_argument("--eval-games", type=int, default=16, help="held-out games")
    ap.add_argument("--eval-seqs", type=int, default=512)
    ap.add_argument("--eval-unroll", type=int, default=8, help="imagined moves in a row in the evaluation")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(argv)

    os.makedirs(a.out, exist_ok=True)
    shape = {k: getattr(a, k) for k in SHAPE}
    gc = replace(CHINESE, forbid_own_eye_fill=True, max_moves=a.max_moves).resolved()  # P9 rules
    torch.manual_seed(a.seed)
    net, predictor = build(a.net, shape)
    coef = {k: getattr(a, k + "_coef") for k in ("feature", "policy", "value", "latent_diff", "value_diff")}
    opt = torch.optim.Adam(predictor.parameters(), lr=a.lr)
    rng = np.random.default_rng(a.seed)
    it, elapsed, state_path, hist_path = 0, 0.0, f"{a.out}/state.pt", f"{a.out}/history.jsonl"
    if a.resume and os.path.exists(state_path):
        st = torch.load(state_path, weights_only=False)
        assert {**OLD, **{k: v for k, v in st.items() if k in SHAPE}} == shape and st["net"] == a.net, \
            "--net or the predictor settings differ from the saved run"
        predictor.load_state_dict(st["predictor"])
        opt.load_state_dict(st["opt"])
        opt.param_groups[0]["lr"] = a.lr
        it, elapsed = st["it"], st["elapsed"]
        rng.bit_generator.state = st["rng"]
        with open(hist_path) as f:
            rows = [r for r in f if json.loads(r)["it"] <= it]
        with open(hist_path, "w") as f:
            f.writelines(rows)
        print(f"resumed at iteration {it}, {elapsed / 3600:.2f} h used", flush=True)
    else:
        if a.init:
            d = torch.load(a.init, weights_only=False)
            assert d["net"] == a.net, "--net differs from --init"
            predictor.load_state_dict(d["predictor"])
        with open(f"{a.out}/config.json", "w") as f:
            json.dump({"args": vars(a)}, f, indent=1)
        open(hist_path, "w").close()

    pool = mp.get_context("fork").Pool(a.workers, initializer=_worker_init)
    torch.set_num_threads(a.workers)
    print(f"world model: {sum(p.numel() for p in predictor.parameters())} params, frozen {a.net}, "
          f"unroll {a.unroll}, budget {a.hours} h", flush=True)

    # held-out games: seeds from their own range, never used for training
    val = play_games(pool, net, gc, 2 ** 31 + np.arange(a.eval_games))
    Xv, Av = sample_sequences(val, a.eval_seqs, a.eval_unroll, np.random.default_rng(1), sym=False)
    new_games = lambda n: play_games(pool, net, gc, rng.integers(2 ** 31, size=n))
    M = a.candidates
    if M:
        Xb, Ab = sample_branches(branch_positions(pool, net, gc, 2 ** 31 + 1000 + np.arange(a.eval_games), M,
                                                  a.unroll, a.branch_share / 2), 200, np.random.default_rng(1), sym=False)
    buf = []

    def save():
        d = {"net": a.net, **shape, "predictor": predictor.state_dict(), "it": it, "elapsed": elapsed}
        torch.save(d, f"{a.out}/wm.pt")
        torch.save({**d, "opt": opt.state_dict(), "rng": rng.bit_generator.state}, state_path + ".tmp")
        os.replace(state_path + ".tmp", state_path)

    while elapsed < a.hours * 3600 and (a.max_iters <= 0 or it < a.max_iters):
        t0 = time.time()
        if a.lr_final is not None:
            done = min(elapsed / (a.hours * 3600), 1.0)
            opt.param_groups[0]["lr"] = a.lr + (a.lr_final - a.lr) * done
        if M:
            n = a.games if buf else 4 * a.games
            buf = (buf + branch_positions(pool, net, gc, rng.integers(2 ** 31, size=n), M, a.unroll,
                                          a.branch_share))[-a.branch_buffer:]
        else:
            buf = (buf + new_games(a.games if buf else max(a.games, a.buffer // 4)))[-a.buffer:]
        t1 = time.time()
        losses = []
        for _ in range(a.steps):
            X, A = sample_branches(buf, a.batch // M, rng) if M else sample_sequences(buf, a.batch, a.unroll, rng)
            loss, parts = training_loss(net, predictor, X, A, M, coef)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(predictor.parameters(), a.max_grad)
            opt.step()
            losses.append(list(parts.values()))
        it += 1
        elapsed += time.time() - t0
        rec = dict(it=it, hours=round(elapsed / 3600, 4), **dict(zip(("loss", "kl", "vl", "dz", "dv"), np.mean(losses, 0).tolist())),
                   t_play=round(t1 - t0, 1), t_train=round(time.time() - t1, 1))
        msg = f"[wm] it {it:4d} {elapsed / 3600:5.2f}h loss={rec['loss']:.3f} kl={rec['kl']:.3f} vl={rec['vl']:.4f} dz={rec['dz']:.3f} dv={rec['dv']:.3f} ({rec['t_play']}+{rec['t_train']}s)"
        if it == 1 or it % a.eval_every == 0:
            rec["eval"] = ev = evaluate(net, predictor, Xv, Av, np.random.default_rng(2))
            for key in ("error", "error_wrong", "top1"):
                msg += f" {key}=" + "/".join(f"{v:.2f}" for v in ev[key])
            if M:
                rec["branches"] = br = evaluate_branches(net, predictor, Xb, Ab, M)
                for key in ("corr", "same_best"):
                    msg += f" {key}=" + "/".join(f"{v:.2f}" for v in br[key])
        print(msg, flush=True)
        with open(hist_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        save()
    pool.close()
    pool.join()
    print(f"done: {it} iterations, {elapsed / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
