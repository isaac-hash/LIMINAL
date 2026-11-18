"""Stage 7D baselines: established architectures over the fact stream (no graph processor, no store).

All read the same facts and query as the paged models (facts as pairs of random unit entity keys)
and answer with the same option-symmetric scorer: score_i = MLP([context, query root, option i, ...]).

* ``EntNet``       Recurrent Entity Network (Henaff et al., 2017): m key-addressed memory cells updated by a
                   gated write for every fact; read by attention with the query.
* ``FactGRU``      a GRU over the fact tokens, final state + query.
* ``FactTransformer`` tied pre-LN transformer over [fact tokens, root, option 0, option 1]; the whole
                   episode is in view; the number of layer applications T can change at inference.
Sizes are chosen to match the paged model's ~76k parameters (see ``count`` in the tests).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from src.data.prosqa_paged_batch import KEY_DIM
from src.data.prosqa_stream import VOCAB


ENT_DIM = 64      # width of the learned name embeddings (16-dim names were too noisy to match)


class _Score(nn.Module):
    """Option-symmetric scorer: logits [B, 2] from a context vector and the query encodings."""

    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4 * d, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, ctx: Tensor, qr: Tensor, qo: Tensor) -> Tensor:          # ctx/qr [B,d], qo [B,2,d]
        c, r = ctx.unsqueeze(1).expand_as(qo), qr.unsqueeze(1).expand_as(qo)
        return self.net(torch.cat([c, r, qo, r - qo], -1)).squeeze(-1)


class _Ents(nn.Module):
    """Entity encoding for the baselines: ``ids`` = a learned embedding of a random per-episode name drawn from a
    fixed vocabulary (how a language model sees made-up concept names); ``keys`` = the paged models' random unit keys."""

    def _setup(self, ids: bool) -> None:
        self.use_ids = ids
        self.kd = ENT_DIM if ids else KEY_DIM
        if ids:
            self.ent = nn.Embedding(VOCAB, ENT_DIM)

    def ents(self, b: dict):
        if not self.use_ids:
            return b["fs"], b["fd"], b["root"], b["opts"]
        return self.ent(b["fs_id"]), self.ent(b["fd_id"]), self.ent(b["root_id"]), self.ent(b["opt_id"])


class EntNet(_Ents):
    def __init__(self, d: int = 100, cells: int = 16, hidden: int = 96, ids: bool = True):
        super().__init__()
        self._setup(ids)
        self.d, self.m = d, cells
        self.fact = nn.Sequential(nn.Linear(2 * self.kd, d), nn.Tanh())
        self.q_enc = nn.Linear(self.kd, d)
        self.w = nn.Parameter(torch.randn(cells, d) * 0.1)             # cell keys
        self.U = nn.Linear(d, d, bias=False)
        self.V = nn.Linear(d, d, bias=False)
        self.W = nn.Linear(d, d, bias=False)
        self.act = nn.PReLU()
        self.score = _Score(d, hidden)
        self.probe = nn.Sequential(nn.Linear(2 * d, 48), nn.ReLU(), nn.Linear(48, 2))

    def forward(self, b: dict, steps: int | None = None, aux: bool = False):
        B, L = b["fm"].shape
        fs, fd, root, opts = self.ents(b)
        s = self.fact(torch.cat([fs, fd], -1))                           # [B, L, d]
        h = self.w.unsqueeze(0).expand(B, -1, -1)
        w = self.w.unsqueeze(0).expand(B, -1, -1)
        for t in range(L):
            st = s[:, t].unsqueeze(1)
            g = torch.sigmoid((st * h).sum(-1) + (st * w).sum(-1)).unsqueeze(-1)
            cand = self.act(self.U(h) + self.V(w) + self.W(st))
            new = F.normalize(h + g * cand, dim=-1)
            h = torch.where(b["fm"][:, t].view(B, 1, 1), new, h)
        qr, qo = self.q_enc(root), self.q_enc(opts)
        p = torch.softmax((h * qr.unsqueeze(1)).sum(-1), -1)
        u = (p.unsqueeze(-1) * h).sum(1)
        lg = self.score(u, qr, qo)
        return (lg, self.probe(torch.cat([u.unsqueeze(1).expand(-1, L, -1), s], -1))) if aux else lg


class FactGRU(_Ents):
    def __init__(self, d: int = 84, hidden: int = 84, ids: bool = True):
        super().__init__()
        self._setup(ids)
        self.inp = nn.Sequential(nn.Linear(2 * self.kd, d), nn.ReLU())
        self.gru = nn.GRU(d, d, batch_first=True)
        self.q_enc = nn.Linear(self.kd, d)
        self.score = _Score(d, hidden)
        self.probe = nn.Sequential(nn.Linear(2 * d, 48), nn.ReLU(), nn.Linear(48, 2))

    def forward(self, b: dict, steps: int | None = None, aux: bool = False):
        fs, fd, root, opts = self.ents(b)
        x = self.inp(torch.cat([fs, fd], -1))
        lens = b["fm"].sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(x, lens, batch_first=True, enforce_sorted=False)
        _, hn = self.gru(packed)
        lg = self.score(hn[0], self.q_enc(root), self.q_enc(opts))
        return (lg, self.probe(torch.cat([hn[0].unsqueeze(1).expand(-1, x.shape[1], -1), x], -1))) if aux else lg


class FactTransformer(_Ents):
    def __init__(self, d: int = 72, heads: int = 4, ff: int = 176, hidden: int = 72, steps: int = 12, ids: bool = True,
                 edge_mask: bool = False):
        super().__init__()
        self._setup(ids)
        self.steps, self.edge_mask, self.heads = steps, edge_mask, heads
        self.probe = nn.Linear(d, 2)
        self.fact = nn.Sequential(nn.Linear(2 * self.kd, d), nn.ReLU(), nn.Linear(d, d))
        self.q_enc = nn.Linear(self.kd, d)
        self.role = nn.Embedding(4, d)                                    # fact / root / option
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.ReLU(), nn.Linear(ff, d))
        self.score = _Score(d, hidden)

    def _share_mask(self, b: dict) -> Tensor:
        """[B*heads, S, S] bool, True = blocked. Tokens (facts, root, options) may attend only to tokens that share
        an entity with them (the line graph of the facts), never to padding; every token may attend to itself."""
        B, L = b["fm"].shape
        S = L + 3
        ent = torch.cat([torch.stack([b["fs_id"], b["fd_id"]], -1), b["root_id"].view(B, 1, 1).expand(B, 1, 2),
                         b["opt_id"].unsqueeze(-1).expand(B, 2, 2)], 1)                  # [B, S, 2]
        share = (ent[:, :, None, :, None] == ent[:, None, :, None, :]).any(-1).any(-1)   # [B, S, S]
        valid = torch.cat([b["fm"], torch.ones(B, 3, dtype=torch.bool)], 1)
        allowed = (share & valid[:, None, :]) | torch.eye(S, dtype=torch.bool).unsqueeze(0)
        return (~allowed).repeat_interleave(self.heads, 0)

    def forward(self, b: dict, steps: int | None = None, aux: bool = False):
        B, L = b["fm"].shape
        fs, fd, root, opts = self.ents(b)
        x = torch.cat([self.fact(torch.cat([fs, fd], -1)) + self.role.weight[0],
                       (self.q_enc(root) + self.role.weight[1]).unsqueeze(1),
                       self.q_enc(opts) + self.role.weight[2]], 1)         # [B, L+3, d]
        pad = torch.cat([~b["fm"], torch.zeros(B, 3, dtype=torch.bool)], 1)
        kw = {"attn_mask": self._share_mask(b)} if self.edge_mask else {"key_padding_mask": pad}
        for _ in range(steps or self.steps):
            y = self.ln1(x)
            x = x + self.attn(y, y, y, need_weights=False, **kw)[0]
            x = x + self.ff(self.ln2(x))
        lg = self.score(x[:, L], x[:, L], x[:, L + 1:])                   # context = root token state
        return (lg, self.probe(x[:, :L])) if aux else lg


ARCHS = {"entnet": EntNet, "gru": FactGRU, "transformer": FactTransformer}


def build(arch: str, seed: int, ids: bool = True, edge_mask: bool = False) -> nn.Module:
    torch.manual_seed(seed)
    return ARCHS[arch](ids=ids, **({"edge_mask": True} if edge_mask else {}))


def count(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
