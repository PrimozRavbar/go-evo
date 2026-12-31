"""Phase 12: train the recurrent latent world model alone, with the policy network frozen.

    z_t = encoder(s_t),   zhat_t+1 = P(z_t, a_t),   zhat_t+2 = P(zhat_t+1, a_t+1), ...

The predictor (``goevo.jepa.Predictor``) is unrolled for ``--unroll`` real moves on its own output;
every step is compared with the frozen encoder's features of the real position. The policy network
(``--net``) plays the games and is never changed, so there is no PPO, no EMA and no collapse.

States are seen by the player to move, so the view swaps at every step, and ``net.heads(zhat)`` gives
the policy and value of the player to move in the imagined position.

    python -m goevo.worldmodel --out work/p12_wm_s0 --hours 2 --resume
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from dataclasses import replace

import numpy as np
import torch
import torch.nn as nn

from .jepa import Predictor, target_variance
from .match import CHINESE
from .ppo import _rollout, _sym, _worker_init, load_full, sym_perm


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


def load_worldmodel(path: str):
    """Load ``wm.pt``: (frozen policy + value network it belongs to, predictor), both in eval mode."""
    d = torch.load(path, weights_only=False)
    net = load_full(d["net"]).requires_grad_(False)
    pred = Predictor(net.cfg, d["blocks"])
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
    ap.add_argument("--lr", type=float, default=1e-3)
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
    net = load_full(a.net).requires_grad_(False)
    gc = replace(CHINESE, forbid_own_eye_fill=True, max_moves=a.max_moves).resolved()  # P9 rules
    torch.manual_seed(a.seed)
    predictor = Predictor(net.cfg, a.blocks)
    opt = torch.optim.Adam(predictor.parameters(), lr=a.lr)
    rng = np.random.default_rng(a.seed)
    it, elapsed, state_path, hist_path = 0, 0.0, f"{a.out}/state.pt", f"{a.out}/history.jsonl"
    if a.resume and os.path.exists(state_path):
        st = torch.load(state_path, weights_only=False)
        assert (st["net"], st["blocks"]) == (a.net, a.blocks), "--net / --blocks differ from the saved run"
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
            assert (d["net"], d["blocks"]) == (a.net, a.blocks), "--net / --blocks differ from --init"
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
    buf = []

    def save():
        d = {"net": a.net, "blocks": a.blocks, "predictor": predictor.state_dict(), "it": it, "elapsed": elapsed}
        torch.save(d, f"{a.out}/wm.pt")
        torch.save({**d, "opt": opt.state_dict(), "rng": rng.bit_generator.state}, state_path + ".tmp")
        os.replace(state_path + ".tmp", state_path)

    while elapsed < a.hours * 3600 and (a.max_iters <= 0 or it < a.max_iters):
        t0 = time.time()
        buf = (buf + new_games(a.games if buf else max(a.games, a.buffer // 4)))[-a.buffer:]
        t1 = time.time()
        losses = []
        for _ in range(a.steps):
            X, A = sample_sequences(buf, a.batch, a.unroll, rng)
            Z = encode_all(net, X)
            pred = unroll(predictor, Z[:, 0], torch.from_numpy(A))
            latent = latent_loss(pred, Z[:, 1:])
            kl, vl = head_loss(net, pred, Z[:, 1:], X[:, 1:]) if a.policy_coef or a.value_coef else (torch.zeros(()),) * 2
            loss = latent + a.policy_coef * kl + a.value_coef * vl
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(predictor.parameters(), a.max_grad)
            opt.step()
            losses.append((latent.item(), kl.item(), vl.item()))
        it += 1
        elapsed += time.time() - t0
        rec = dict(it=it, hours=round(elapsed / 3600, 4), **dict(zip(("loss", "kl", "vl"), np.mean(losses, 0).tolist())),
                   t_play=round(t1 - t0, 1), t_train=round(time.time() - t1, 1))
        msg = f"[wm] it {it:4d} {elapsed / 3600:5.2f}h loss={rec['loss']:.3f} kl={rec['kl']:.3f} vl={rec['vl']:.4f} ({rec['t_play']}+{rec['t_train']}s)"
        if it == 1 or it % a.eval_every == 0:
            rec["eval"] = ev = evaluate(net, predictor, Xv, Av, np.random.default_rng(2))
            for key in ("error", "error_wrong", "top1"):
                msg += f" {key}=" + "/".join(f"{v:.2f}" for v in ev[key])
        print(msg, flush=True)
        with open(hist_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        save()
    pool.close()
    pool.join()
    print(f"done: {it} iterations, {elapsed / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
