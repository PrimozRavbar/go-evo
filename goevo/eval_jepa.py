"""Phase 12 evaluation of the latent predictor on fresh self-play games (no training).

    python -m goevo.eval_jepa --run work/p12_s0 --games 16

Error is the training loss (normalised squared error against the target network; 1 = no better than
the mean features), split by what the move did. "wrong move" feeds the predictor another legal move:
it must be clearly worse, otherwise the predictor ignores the action. "changed points" are the points
whose stones changed. The last lines apply the policy / value heads to the predicted latent and
compare with the same heads on the real next position. Playing strength is measured as for the other
phases (``eval_phase5``)."""
import argparse
import multiprocessing as mp
from dataclasses import replace

import numpy as np
import torch

from .jepa import load_jepa, target_variance
from .match import CHINESE
from .ppo import _rollout, _worker_init, load_full


def evaluate(model, jepa, X, A, XN, rng, batch=512):
    """X, A, XN: planes, moves, successor planes (all with a real successor). Returns {name: value}."""
    N2 = X.shape[-1] ** 2
    wrong = A.copy()
    for i in range(len(A)):
        legal = np.append(np.flatnonzero(X[i, 3]), N2)
        legal = legal[legal != A[i]]
        if len(legal):
            wrong[i] = rng.choice(legal)
    # mover's view -> opponent's view: own / opponent planes swap
    changed = (X[:, 0] != XN[:, 1]) | (X[:, 1] != XN[:, 0])
    cap = XN[:, 0].sum((1, 2), dtype=int) < X[:, 1].sum((1, 2), dtype=int)
    err, err_w, tgts, kl, dv = [], [], [], [], []
    with torch.no_grad():
        for s in range(0, len(A), batch):
            x, xn = (torch.from_numpy(q[s:s + batch].astype(np.float32)) for q in (X, XN))
            z, tgt = model.encode(x), jepa.target.encode(xn)
            pred = jepa.predictor(z, torch.from_numpy(A[s:s + batch]))
            err.append(((pred - tgt) ** 2).mean(1))
            err_w.append(((jepa.predictor(z, torch.from_numpy(wrong[s:s + batch])) - tgt) ** 2).mean(1))
            tgts.append(tgt)
            illegal = torch.cat([xn[:, 3].flatten(1) == 0, torch.zeros(len(x), 1, dtype=torch.bool)], 1)
            (lp, v), (lq, w) = model.heads(model.encode(xn)), model.heads(pred)
            lp, lq = (torch.log_softmax(q.masked_fill(illegal, -1e9), 1) for q in (lp, lq))
            kl.append((lp.exp() * (lp - lq)).sum(1))
            dv.append((v - w).abs())
        var = target_variance(torch.cat(tgts)).item()
    err, err_w = torch.cat(err).numpy() / var, torch.cat(err_w).numpy() / var
    is_pass = A == N2
    out = {"target variance": var}
    for name, m in (("all moves", np.ones(len(A), bool)), ("no capture", ~is_pass & ~cap),
                    ("capture", cap), ("pass", is_pass)):
        out[f"n {name}"] = int(m.sum())
        if m.any():
            out[f"error {name}"] = float(err[m].mean())
            out[f"error {name}, wrong move"] = float(err_w[m].mean())
    if changed.any():
        out["error changed points"] = float(err[changed].mean())
        out["error changed points, wrong move"] = float(err_w[changed].mean())
    out["policy KL(real || predicted)"] = float(torch.cat(kl).mean())
    out["value |real - predicted|"] = float(torch.cat(dv).mean())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="folder with full.pt and jepa.pt")
    ap.add_argument("--games", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=12345)
    a = ap.parse_args(argv)
    model = load_full(f"{a.run}/full.pt")
    jepa = load_jepa(f"{a.run}/jepa.pt", model)
    gc = replace(CHINESE.resolved(), forbid_own_eye_fill=True)  # P9 rules
    jobs = [(model.genome(), model.value_head(), None, 1, a.seed + k, model.cfg, gc, True, True)
            for k in range(a.games)]
    with mp.get_context("fork").Pool(a.workers, initializer=_worker_init) as pool:
        trajs = [t for r in pool.map(_rollout, jobs, chunksize=1) for t in r[0]]
    ok = np.concatenate([t["next_valid"] for t in trajs])
    X, A, XN = (np.concatenate([t[k] for t in trajs])[ok] for k in ("planes", "actions", "next_planes"))
    for name, v in evaluate(model, jepa, X, A, XN, np.random.default_rng(a.seed)).items():
        print(f"{name:<36} {v:.4f}" if isinstance(v, float) else f"{name:<36} {v}")


if __name__ == "__main__":
    main()
