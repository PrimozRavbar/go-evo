"""Browser-drawn game viewer (goevo.webview)."""
import json
import re
from dataclasses import replace

import numpy as np

from goevo.match import CHINESE
from goevo.player import RandomPlayer
from goevo.think import ThinkingPlayer
from goevo.webview import game_html, watch_game


def test_live_and_finished_viewer_carry_the_same_game(monkeypatch):
    import IPython.display as D
    shown = []
    monkeypatch.setattr(D, "display", lambda h: shown.append(h.data))
    black = ThinkingPlayer("runs/p12_wmf_s0/wm.pt", depth=1)
    rec = watch_game(black, RandomPlayer("rm</script>"), replace(CHINESE, max_moves=12), np.random.default_rng(0))
    assert len(shown) == 1 + 12 + 1                     # viewer, one piece per move, result
    vid = re.search(r'id="(goevo\w+)"', shown[0]).group(1)
    assert all(vid in s for s in shown) and "META" not in shown[0] and 'rm</script>"' not in shown[0]
    moves = [json.loads(re.search(r"add\((.*)\)</script>", s).group(1))[0] for s in shown[1:-1]]
    assert [m["a"] for m in moves] == rec.moves
    for i, m in enumerate(moves):
        assert m["b"] == "".join(".XO"[int(v)] for v in rec.boards[i + 1].ravel())
        assert ("p" in m) == (i % 2 == 0) and m["c"] == "XO"[i % 2]
    full = json.loads(re.search(r"\.add\((.*?)\)</script>", game_html(rec)).group(1))
    assert full == moves
