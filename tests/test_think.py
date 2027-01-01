"""Phase 12, step 3: latent look-ahead (goevo.think)."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from goevo.engine import make_game
from goevo.match import CHINESE
from goevo.player import Player, encode_planes
from goevo.think import ThinkingPlayer, choose, imagine, look_ahead, match
from goevo.worldmodel import load_worldmodel

WM = "runs/p12_wm_s0/wm.pt"
GC = replace(CHINESE, forbid_own_eye_fill=True).resolved()


@pytest.fixture(scope="module")
def wm():
    return load_worldmodel(WM)


def position(moves, seed=0):
    g, rng = make_game(19, 7.5, "auto"), np.random.default_rng(seed)
    for _ in range(moves):
        g.play(int(rng.choice(np.flatnonzero(g.legal_mask()[:-1]))))
    return g


def test_beta_zero_is_plain_p9(wm):
    net, pred = wm
    p9 = Player(net.genome(), net.cfg)
    for seed, n in enumerate((0, 31, 80)):
        g = position(n, seed)
        legal = g.legal_mask()
        eyes = np.append(g.own_eye_mask(), False)
        want = p9.select_move(g, legal & ~eyes, legal, 1083)
        assert choose(net, pred, g, GC, beta=0) == (want, want)
        a, own = choose(net, pred, g, GC, beta=1e6)
        assert own == want and legal[a]


def test_perfect_predictor_gives_the_real_look_ahead(wm):
    """imagine() with a predictor that returns the real features = look_ahead(): checks signs and replies."""
    net, _ = wm
    g = position(40)
    first = np.flatnonzero(g.legal_mask()[:-1])[[3, 50, 200]]
    for depth in (1, 2, 3):
        got = []
        for a in first:
            cur = make_game(19, 7.5, "auto")
            for m in g.history:
                cur.play(m)

            def real(z, act):
                cur.play(int(act[0]))
                return net.encode(torch.from_numpy(encode_planes(cur, cur.legal_mask(), 2))[None])
            with torch.no_grad():
                got.append(imagine(net, real, torch.zeros(1, 32, 19, 19), np.array([a]), g.board.ravel() != 0, depth)[0])
        with torch.no_grad():
            np.testing.assert_allclose(got, look_ahead(net, g, first, depth, GC), atol=1e-6)


def test_thinking_does_not_touch_the_game(wm):
    g = position(30)
    before, hist = g.board.copy(), list(g.history)
    for dyn in ("latent", "real"):
        choose(*wm, g, GC, dynamics=dyn, depth=2)
        np.testing.assert_array_equal(g.board, before)
        assert list(g.history) == hist


def test_match_runs():
    wr, changed = match(WM, 2, workers=2, opening=4, max_moves=16, depth=2)
    assert 0 <= wr <= 1 and 0 <= changed <= 1


def test_thinking_player_in_notebook_functions(wm):
    from goevo.match import play_game
    from goevo.policyview import play_game_with_policy
    p = ThinkingPlayer(WM, depth=2)
    p9 = Player(wm[0].genome(), wm[0].cfg, name="PPO 9")
    gc = replace(CHINESE, forbid_own_eye_fill=True, max_moves=8)
    a, b = play_game(p, p9, gc), play_game_with_policy(p, p9, gc, np.random.default_rng(0))
    assert a.moves == b.moves and len(a.moves) == 8 and a.black == "PPO 9 + P"
