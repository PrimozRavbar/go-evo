"""Phase 12: small JEPA-style latent world model on top of the P9 network (training only).

    z_t      = encoder(s_t)                 online: ``PPONet.encode``, the (C, N, N) features both heads read
    zhat_t+1 = Predictor(z_t, a_t)          new
    z*_t+1   = stopgrad(target(s_t+1))      target: EMA copy of the online network

Loss: mean |zhat - z*|^2, divided by the (constant) variance of z* in the minibatch. That is
the plain L2 objective times a number, so it is scale-free: 0 = perfect, 1 = no better than
always predicting the mean features, and shrinking the features does not lower it.

Perspective: states are encoded for the player to move, so z*_t+1 is seen by the *opponent* of
the player who made move a_t. The predictor has to learn the swap; in return zhat has exactly the
form the policy / value heads expect for the next position.

The policy network and its file formats are unchanged; everything here lives in ``jepa.pt``.
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn

from .player import _ACT, NetConfig, ResBlock


def action_planes(actions: torch.Tensor, n: int) -> torch.Tensor:
    """(B,) moves -> (B, 2, n, n): one-hot board point (all zero for a pass), plane of ones for a pass."""
    B = len(actions)
    onehot = torch.zeros(B, n * n + 1)
    onehot[torch.arange(B), actions] = 1.0
    return torch.stack([onehot[:, :-1].reshape(B, n, n), onehot[:, -1:, None].expand(B, n, n)], 1)


class Predictor(nn.Module):
    """(z_t, a_t) -> zhat_t+1: conv, ``blocks`` residual blocks, then norm + activation like the encoder's end.

    ``inner`` > 1 runs the blocks that many times per move with the same weights, so the effect of a
    move can travel further over the board (4 points per block and round)."""

    def __init__(self, cfg: NetConfig, blocks: int = 2, inner: int = 1):
        super().__init__()
        self.inner = inner
        C, act = cfg.channels, _ACT[cfg.activation]()
        self.stem = nn.Conv2d(C + 2, C, 3, padding=1)
        self.blocks = nn.ModuleList([ResBlock(C, act) for _ in range(blocks)])
        self.norm = nn.GroupNorm(1, C)
        self.act = act

    def forward(self, z, actions):
        h = self.stem(torch.cat([z, action_planes(actions, z.shape[-1])], 1))
        for _ in range(self.inner):
            for b in self.blocks:
                h = b(h)
        return self.act(self.norm(h))


def target_variance(target: torch.Tensor) -> torch.Tensor:
    """Per-channel variance over positions and points, averaged over channels."""
    return target.var((0, 2, 3), unbiased=False).mean().clamp_min(1e-6)


class JEPA:
    """Predictor, EMA target network and predictor optimizer. ``model`` is a ``ppo.PPONet``."""

    def __init__(self, model, coef=0.1, blocks=2, lr=3e-4, ema=0.99, detach=False, max_grad=0.5, seed=0):
        self.coef, self.nblocks, self.ema, self.detach, self.max_grad = coef, blocks, ema, detach, max_grad
        with torch.random.fork_rng(devices=[]):  # leave the global random stream alone
            torch.manual_seed(seed)
            self.predictor = Predictor(model.cfg, blocks)
        self.target = copy.deepcopy(model).requires_grad_(False)
        self.opt = torch.optim.Adam(self.predictor.parameters(), lr=lr)

    def loss(self, z, actions, next_planes, valid):
        """Normalised prediction error over the rows that have a successor, and the target variance."""
        if not valid.any():
            return z.sum() * 0.0, float("nan")
        z = z[valid]
        with torch.no_grad():
            tgt = self.target.encode(next_planes[valid])
            var = target_variance(tgt)
        pred = self.predictor(z.detach() if self.detach else z, actions[valid])
        return ((pred - tgt) ** 2).mean() / var, var.item()

    def step(self, model):
        """Predictor update, then target <- ema * target + (1 - ema) * online. Call after the PPO step.

        The predictor's gradient is clipped on its own, so it cannot shrink the PPO update."""
        nn.utils.clip_grad_norm_(self.predictor.parameters(), self.max_grad)
        self.opt.step()
        with torch.no_grad():
            for t, p in zip(self.target.parameters(), model.parameters()):
                t.lerp_(p, 1.0 - self.ema)

    def state_dict(self):
        return {"blocks": self.nblocks, "predictor": self.predictor.state_dict(),
                "target": self.target.state_dict(), "opt": self.opt.state_dict()}

    def load_state_dict(self, d):
        assert d["blocks"] == self.nblocks, f"saved predictor has {d['blocks']} blocks, not {self.nblocks}"
        lr = self.opt.param_groups[0]["lr"]
        self.predictor.load_state_dict(d["predictor"])
        self.target.load_state_dict(d["target"])
        self.opt.load_state_dict(d["opt"])
        self.opt.param_groups[0]["lr"] = lr  # the command line wins, as for the PPO optimizer


def load_jepa(path: str, model) -> JEPA:
    """Load ``jepa.pt`` next to its policy network (``ppo.load_full``)."""
    d = torch.load(path, weights_only=False)
    j = JEPA(model, blocks=d["blocks"])
    j.load_state_dict(d)
    return j
