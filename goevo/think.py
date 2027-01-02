"""Phase 12, step 3: P9 thinks in latent space before it moves (no training).

For each of P9's ``moves`` best moves a: imagine a line that starts with a and goes on with P9's own
best move at every imagined position, ``depth`` moves in total. The value head rates the end:

    zhat_1 = P(z_0, a),  zhat_k+1 = P(zhat_k, argmax policy(zhat_k)),   Q(a) = +-value(zhat_depth)
    play argmax_a  log policy(a | z_0) + beta * Q(a)

beta = 0 is exactly P9. ``--dynamics real`` follows the same lines on real boards instead of imagined
ones: what a perfect world model would give, so it separates errors of the predictor from errors of
the value head.

    python -m goevo.think --wm runs/p12_wm_s0/wm.pt --games 64

Inside an imagined line only occupied points are ruled out (stones on the real board plus the
imagined moves): the exact rules (ko, captures freeing points) are not available there.
"""
from __future__ import annotations

import argparse
import copy
import multiprocessing as mp
from dataclasses import replace

import numpy as np
import torch

from .engine import EMPTY, make_game
from .match import CHINESE
from .player import Player, encode_planes
from .ppo import _sample, _worker_init, allowed_moves
from .worldmodel import load_worldmodel


def imagine(net, predictor, z0, first, occupied, depth):
    """Q of each first move, seen by the player to move at the root. ``occupied``: (n * n,) bool."""
    M, N2 = len(first), len(occupied)
    z, a = z0.expand(M, -1, -1, -1), torch.as_tensor(first)
    occ = torch.zeros(M, N2 + 1, dtype=torch.bool)
    occ[:, :-1] = torch.as_tensor(occupied)
    rows, q, done, sign = torch.arange(M), torch.zeros(M), torch.zeros(M, dtype=torch.bool), 1.0
    for _ in range(depth):
        z = predictor(z, a)
        sign = -sign  # the view swaps with every move
        logits, v = net.heads(z)
        q = torch.where(done, q, sign * v)
        occ[rows, a] = a != N2
        nxt = logits.masked_fill(occ, -1e9).argmax(1)
        done |= (a == N2) & (nxt == N2)  # two passes: the line ends here
        a = nxt
    return q.numpy()


def look_ahead(net, game, first, depth, gc):
    """The same lines and values on real boards (perfect world model)."""
    me, q = game.to_play, []
    for a in first:
        g = copy.deepcopy(game)
        for k in range(depth):
            g.play(int(a))
            if g.is_over():
                break
            legal = g.legal_mask()
            logits, v = net(torch.from_numpy(encode_planes(g, legal, net.cfg.extra_planes))[None])
            a = np.where(allowed_moves(g, legal, gc), logits[0].numpy(), -np.inf).argmax()
        q.append(float(g.winner() * me) if g.is_over() else float(v[0]) * (1 if g.to_play == me else -1))
    return np.array(q)


@torch.no_grad()
def choose(net, predictor, game, gc, moves=5, depth=4, beta=10.0, dynamics="latent"):
    """-> (move with thinking, P9's own move)."""
    legal = game.legal_mask()
    allowed = allowed_moves(game, legal, gc)
    z0 = net.encode(torch.from_numpy(encode_planes(game, legal, net.cfg.extra_planes))[None])
    logits = net.heads(z0)[0][0].masked_fill(~torch.from_numpy(allowed), -torch.inf)
    logp = torch.log_softmax(logits, 0).numpy()
    first = np.argsort(-logp, kind="stable")[:min(moves, int(allowed.sum()))]
    if beta == 0 or len(first) < 2:
        return int(first[0]), int(first[0])
    if dynamics == "real":
        q = look_ahead(net, game, first, depth, gc)
    else:
        q = imagine(net, predictor, z0, first, game.board.ravel() != EMPTY, depth)
        if game._passes > 0:  # passing now ends the game: the result is known, nothing to imagine
            q[first == len(allowed) - 1] = game.winner() * game.to_play
    return int(first[np.argmax(logp[first] + beta * q)]), int(first[0])


class ThinkingPlayer(Player):
    """Network + predictor as an ordinary player, for ``play_game`` and the notebooks.

        PLAYERS["PPO 9 + P"] = ThinkingPlayer("runs/p12_wmf_s0/wm.pt")     # P12a

    (The notebooks choose the rules by the start of that label: "PPO 9" gives P9's rules.)

    Its ``logits`` (the policy shown next to the board) are the network's own, before thinking; the move it
    plays is the one after thinking. Always plays its best move (``temperature`` is ignored), by P9's rules."""

    def __init__(self, wm, moves=5, depth=6, beta=30.0, name="P12a"):
        self.view, self.predictor = load_worldmodel(wm)
        super().__init__(self.view.genome(), self.view.cfg, name=name)
        self.kw = dict(moves=moves, depth=depth, beta=beta)
        self.gc = replace(CHINESE, forbid_own_eye_fill=True).resolved()

    def select_move(self, game, allowed, legal, max_moves, temperature=0.0, rng=None):
        # the batches are tiny: several threads only get in each other's way (up to 25x slower on a busy machine)
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            return choose(self.view, self.predictor, game, self.gc, **self.kw)[0]
        finally:
            torch.set_num_threads(threads)


def _match(job):
    """One game after a sampled opening. -> (thinker won, its moves, moves changed).

    The opponent is the network of ``wm`` without thinking, or ``opp`` (another wm.pt; thinks with the same
    settings but its own ``opp_beta``, 0 = no thinking)."""
    wm, seed, colour, opening, gc, kw, opp, opp_beta = job
    net, predictor = load_worldmodel(wm)
    onet, opred = load_worldmodel(opp) if opp else (net, predictor)
    rng = np.random.default_rng(seed)
    game = make_game(gc.board_size, gc.komi, gc.backend)
    n_moves = changed = 0
    with torch.no_grad():
        while not game.is_over() and game.move_number < gc.max_moves:
            if game.move_number < opening:
                legal = game.legal_mask()
                z, _ = onet(torch.from_numpy(encode_planes(game, legal, net.cfg.extra_planes))[None])
                a, _ = _sample(z[0].numpy(), allowed_moves(game, legal, gc), rng)
            elif game.to_play == colour:
                a, own = choose(net, predictor, game, gc, **kw)
                n_moves, changed = n_moves + 1, changed + (a != own)
            else:
                a, _ = choose(onet, opred, game, gc, **{**kw, "beta": opp_beta})
            game.play(a)
    return game.winner() == colour, n_moves, changed


def match(wm, games, workers=4, opening=12, seed=0, max_moves=None, opp=None, opp_beta=0.0, **kw):
    """Win rate of the thinker against plain P9 (or ``opp``, see ``_match``). Each sampled opening is played with both colours."""
    gc = replace(CHINESE, forbid_own_eye_fill=True, max_moves=max_moves).resolved()  # P9 rules
    jobs = [(wm, seed + k // 2, 1 if k % 2 == 0 else -1, opening, gc, kw, opp, opp_beta) for k in range(games)]
    with mp.get_context("fork").Pool(workers, initializer=_worker_init) as pool:
        res = np.array(pool.map(_match, jobs, chunksize=1), float)
    return res[:, 0].mean(), res[:, 2].sum() / max(res[:, 1].sum(), 1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--wm", required=True)
    ap.add_argument("--games", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0,
                    help="openings are seed, seed+1, ... (games/2 of them): matches to be pooled need seeds at least that far apart")
    ap.add_argument("--opening", type=int, default=12, help="sampled P9 moves before the match starts")
    ap.add_argument("--moves", type=int, default=5, help="candidate moves")
    ap.add_argument("--depth", type=int, default=4, help="imagined moves per line")
    ap.add_argument("--beta", type=float, default=10.0, help="weight of the imagined value")
    ap.add_argument("--dynamics", choices=["latent", "real"], default="latent")
    ap.add_argument("--max-moves", type=int, default=None)
    ap.add_argument("--opp", default=None, help="opponent's wm.pt (default: the same network)")
    ap.add_argument("--opp-beta", type=float, default=0.0, help="opponent's beta (0 = plays without thinking)")
    a = ap.parse_args(argv)
    wr, ch = match(a.wm, a.games, a.workers, a.opening, a.seed, a.max_moves, a.opp, a.opp_beta,
                   moves=a.moves, depth=a.depth, beta=a.beta, dynamics=a.dynamics)
    print(f"{a.dynamics} moves={a.moves} depth={a.depth} beta={a.beta}: win rate vs {(a.opp or 'itself') + (f' beta={a.opp_beta}' if a.opp_beta else ' without thinking')} {wr:.3f} "
          f"± {(wr * (1 - wr) / a.games) ** 0.5:.3f} (n={a.games}), {ch:.1%} of moves changed", flush=True)


if __name__ == "__main__":
    main()
