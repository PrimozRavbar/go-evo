"""Watch a game with the network's output next to the board, drawn by the browser.

    from goevo.webview import watch_game, show_game
    rec = watch_game(black, white, cfg, rng)    # every move appears as soon as it is played
    show_game(rec)                              # the same viewer for a finished game

Only the game data goes to the browser, which draws the one position that is shown, so there is nothing to
render in advance. Left: the mover's move probabilities before the move (ring: the move it played). Right:
the board after the move. Keys: left / right arrow, space = play / pause.
"""
from __future__ import annotations

import json
import uuid

import numpy as np

from .engine import area_score
from .match import GameConfig, GameRecord
from .policyview import play_game_with_policy

_PAGE = """
<div id="ID" tabindex="0" style="font:14px sans-serif;color:#222;background:#fff;padding:8px;max-width:980px;outline:none">
 <div data-k="title" style="font-weight:bold;margin-bottom:4px"></div>
 <div style="display:flex;flex-wrap:wrap;gap:12px">
  <div><div data-k="left" style="height:20px"></div><canvas data-k="c0" width="900" height="900" style="width:450px;height:450px"></canvas></div>
  <div><div data-k="right" style="height:20px"></div><canvas data-k="c1" width="900" height="900" style="width:450px;height:450px"></canvas></div>
 </div>
 <div style="margin-top:6px;display:flex;flex-wrap:wrap;gap:6px;align-items:center">
  <button data-k="first">&#124;&lt;</button><button data-k="prev">&lt;</button><button data-k="play">play</button>
  <button data-k="next">&gt;</button><button data-k="last">latest</button>
  <input data-k="pos" type="range" min="0" max="0" value="0" style="width:340px" aria-label="move">
  <label>speed <select data-k="speed"><option value="800">slow</option><option value="300" selected>normal</option><option value="80">fast</option></select></label>
  <label>show <select data-k="mode"><option>prob</option><option>log prob</option><option>logit</option></select></label>
 </div>
</div>
<script>(function(){
const root=document.getElementById("ID"), el=k=>root.querySelector('[data-k="'+k+'"]');
const G=META, M=[], n=G.n, S=900, cell=S/(n+1), at=i=>cell*(i+1), L="ABCDEFGHJKLMNOPQRST";
let cur=-1, follow=true, timer=null;
const name=a=>a==n*n?"pass":L[a%n]+(n-Math.floor(a/n));
function grid(x){x.fillStyle="#dcb35c";x.fillRect(0,0,S,S);x.strokeStyle="#333";x.lineWidth=1.5;
 for(let i=0;i<n;i++){x.beginPath();x.moveTo(at(0),at(i));x.lineTo(at(n-1),at(i));x.moveTo(at(i),at(0));x.lineTo(at(i),at(n-1));x.stroke();}
 x.fillStyle="#333";x.font="20px sans-serif";x.textAlign="center";x.textBaseline="middle";
 for(let i=0;i<n;i++){x.fillText(L[i],at(i),14);x.fillText(n-i,14,at(i));}
 if(n==19)for(const r of[3,9,15])for(const c of[3,9,15]){x.beginPath();x.arc(at(c),at(r),5,0,7);x.fill();}}
function stones(x,b){for(let i=0;i<n*n;i++)if(b[i]!="."){x.beginPath();x.arc(at(i%n),at(Math.floor(i/n)),cell*.47,0,7);
 x.fillStyle=b[i]=="X"?"#111":"#fafafa";x.fill();x.strokeStyle="#111";x.lineWidth=1.5;x.stroke();}}
function mark(x,a,col,r){if(a<n*n){x.beginPath();x.arc(at(a%n),at(Math.floor(a/n)),cell*r,0,7);x.strokeStyle=col;x.lineWidth=5;x.stroke();}}
function draw(){const m=M[cur],before=cur?M[cur-1].b:".".repeat(n*n),x=el("c0").getContext("2d"),y=el("c1").getContext("2d");
 if(!m)return; const who=m.c=="X"?G.black:G.white, side=m.c=="X"?"Black":"White", mode=el("mode").value;
 grid(x);
 if(m.p){const p=m.p.map(v=>v/1e4), raw=mode=="logit"?m.z:mode=="log prob"?p.map(v=>Math.log10(Math.max(v,1e-4))):p;
  const lo=mode=="prob"?0:mode=="logit"?Math.min(...raw):-4, hi=mode=="log prob"?0:Math.max(...raw), span=(hi-lo)||1;
  for(let i=0;i<n*n;i++)if(before[i]=="."){const t=Math.max(0,(raw[i]-lo)/span);if(t<.02)continue;
   x.beginPath();x.arc(at(i%n),at(Math.floor(i/n)),cell*.46,0,7);x.fillStyle="rgba(200,30,20,"+(.12+.83*t)+")";x.fill();}
  stones(x,before);
  const val=i=>mode=="logit"?m.z[i].toFixed(1):(p[i]>=.095?Math.round(100*p[i]):(100*p[i]).toFixed(1));
  x.fillStyle="#000";x.font="bold 19px sans-serif";
  [...Array(n*n).keys()].filter(i=>before[i]=="."&&(mode=="logit"||p[i]>=.005)).sort((a,b)=>raw[b]-raw[a]).slice(0,6)
   .forEach(i=>x.fillText(val(i),at(i%n),at(Math.floor(i/n))));
  const best=p.indexOf(Math.max(...p));
  el("left").textContent=side+"'s move scores: best "+name(best)+" "+(100*p[best]).toFixed(0)+"%, pass "+(100*p[n*n]).toFixed(1)+"%";
 }else{stones(x,before);el("left").textContent=side+": no network";}
 mark(x,m.a,"#1560d4",.49);
 grid(y);stones(y,m.b);mark(y,m.a,"#d22",.22);
 el("right").textContent="Move "+(cur+1)+": "+side+" "+name(m.a)+"   score "+(m.s>0?"B+"+m.s:"W+"+(-m.s));
 el("title").textContent=G.black+" (Black) vs "+G.white+" (White)"+(G.result?":  "+G.result:"   playing, move "+M.length);
 el("pos").max=M.length-1;el("pos").value=cur;}
function go(i,f){cur=Math.max(0,Math.min(M.length-1,i));follow=!!f||(cur==M.length-1&&!G.result);draw();}
function stop(){clearInterval(timer);timer=null;el("play").textContent="play";}
function play(){if(timer)return stop();if(cur>=M.length-1)cur=-1;el("play").textContent="pause";follow=false;
 timer=setInterval(()=>{if(cur<M.length-1){cur++;draw();}else if(G.result)stop();},+el("speed").value);}
el("first").onclick=()=>{stop();go(0);};el("prev").onclick=()=>{stop();go(cur-1);};el("next").onclick=()=>{stop();go(cur+1);};
el("last").onclick=()=>{stop();go(M.length-1,true);};el("play").onclick=play;
el("pos").oninput=e=>{stop();go(+e.target.value);};el("mode").onchange=draw;
el("speed").onchange=()=>{if(timer){stop();play();}};
root.onkeydown=e=>{if(["SELECT","INPUT","BUTTON"].includes(e.target.tagName))return;
 const f={ArrowLeft:"prev",ArrowRight:"next"," ":"play"}[e.key];if(f){e.preventDefault();el(f).click();}};
window["ID"]={add(ms){const empty=!M.length;M.push(...ms);if(empty)cur=0;if(follow&&!timer)cur=M.length-1;draw();},
 end(r){G.result=r;draw();}};
})();</script>
"""


def _move(board, a, pol, colour, komi):
    """One move as plain data. ``board``: after the move."""
    d = {"b": "".join(".XO"[int(v)] for v in board.ravel()), "a": int(a), "c": "X" if colour == 1 else "O",
         "s": float(area_score(board, komi))}
    if pol is not None:
        d["p"] = np.round(pol["probs"] * 1e4).astype(int).tolist()
        d["z"] = np.round(pol["logits"], 2).tolist()
    return d


def _js(obj):
    return json.dumps(obj, separators=(",", ":")).replace("</", "<\\/")


def viewer_html(black: str, white: str, n: int) -> tuple[str, str]:
    """(empty viewer, its id). Moves are added with ``add_html`` / ``end_html``."""
    vid = "goevo" + uuid.uuid4().hex[:12]
    return _PAGE.replace("ID", vid).replace("META", _js({"n": n, "black": black, "white": white})), vid


def add_html(vid, moves):
    return f'<script>window["{vid}"].add({_js(moves)})</script>'


def end_html(vid, result):
    return f'<script>window["{vid}"].end({_js(result)})</script>'


def game_html(rec: GameRecord) -> str:
    """Viewer with a whole game (``rec.policy`` is used if present)."""
    page, vid = viewer_html(rec.black, rec.white, rec.board_size)
    pols = getattr(rec, "policy", None) or [None] * len(rec.moves)
    moves = [_move(rec.boards[i + 1], a, pols[i], 1 if i % 2 == 0 else -1, rec.komi) for i, a in enumerate(rec.moves)]
    return page + add_html(vid, moves) + end_html(vid, rec.result_string)


def show_game(rec: GameRecord):
    from IPython.display import HTML, display
    display(HTML(game_html(rec)))


def watch_game(black, white, cfg: GameConfig = GameConfig(), rng: np.random.Generator | None = None) -> GameRecord:
    """Play a new game and show every move as soon as it is played. You can step back while it goes on."""
    from IPython.display import HTML, display
    page, vid = viewer_html(black.name, white.name, cfg.board_size)
    display(HTML(page))

    def on_move(game, a, rec, pol):
        display(HTML(add_html(vid, [_move(game.board, a, pol, -game.to_play, rec.komi)])))

    rec = play_game_with_policy(black, white, cfg, rng, on_move=on_move)
    display(HTML(end_html(vid, rec.result_string)))
    return rec
