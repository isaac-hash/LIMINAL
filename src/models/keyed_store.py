"""Stage 7: key-addressed external store (the workspace used by the paged model).

A record is ``(key, payload)``. Keys are the entities' given key vectors, so addressing is
an exact lookup (scripted, in the same sense that ``relation_edges`` hands the model its
adjacency). What is stored (the payload) and how a record changes a slot when it is read
back are learned, in ``src/models/paged_model.py``.

This is a new container rather than a flag on ``ExternalWorkspaceState``/``ReadController``:
the old read makes one query from the pooled latent state and adds the same vector to
every slot, so it cannot return an entity's own record. Earlier stages are untouched.

All methods are functional (they return a new store). The ``corrupt_*``/test helpers at
the bottom are the Stage 7 workspace tests.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from torch import Tensor

MATCH_COS = 1.0 - 1e-4   # keys are unit vectors; equal keys have cosine 1


@dataclass
class KeyedStore:
    keys: Tensor      # [B, R, dk]
    payload: Tensor   # [B, R, dr]
    mask: Tensor      # [B, R] bool, True = occupied
    turn: Tensor      # [B, R] long, turn of the last write (-1 = empty)

    @classmethod
    def empty(cls, batch: int, key_dim: int, record_dim: int) -> "KeyedStore":
        return cls(torch.zeros(batch, 0, key_dim), torch.zeros(batch, 0, record_dim),
                   torch.zeros(batch, 0, dtype=torch.bool), torch.zeros(batch, 0, dtype=torch.long))

    @property
    def size(self) -> int:
        return self.keys.shape[1]

    def count(self) -> Tensor:
        return self.mask.sum(1)

    def match(self, q_keys: Tensor, active: Tensor) -> Tensor:
        """[B, N, R] bool: slot i's key equals record r's key (record occupied, slot real)."""
        cos = torch.einsum("bnk,brk->bnr", q_keys, self.keys)
        return (cos > MATCH_COS) & self.mask.unsqueeze(1) & (active > 0).unsqueeze(-1)

    def read(self, q_keys: Tensor, active: Tensor) -> tuple[Tensor, Tensor]:
        """Each slot's own record: payload [B, N, dr] (zeros when there is none), hit [B, N]."""
        if self.size == 0:
            B, N = active.shape
            return self.payload.new_zeros(B, N, self.payload.shape[-1]), torch.zeros(B, N, dtype=torch.bool)
        m = self.match(q_keys, active)
        return torch.einsum("bnr,brd->bnd", m.to(self.payload.dtype), self.payload), m.any(-1)

    def write(self, keys: Tensor, payload: Tensor, select: Tensor, turn: int, cap: int | None = None,
              score: Tensor | None = None) -> "KeyedStore":
        """Write the selected slots: an entity that already has a record updates it, any
        other gets a new record. ``cap=None``: the store grows (7A). ``cap=R``: at most R
        records survive, the least recently written go first (ties: lower ``score``)."""
        select = select > 0
        B, N = select.shape
        new_mask = select
        old_payload, old_turn = self.payload, self.turn
        if self.size:
            m = self.match(keys, select)                       # [B, N, R]
            hit = m.any(-1)
            bi, ni = hit.nonzero(as_tuple=True)
            ri = m[bi, ni].float().argmax(-1)
            old_payload = self.payload.clone()
            old_payload[bi, ri] = payload[bi, ni]
            old_turn = self.turn.clone()
            old_turn[bi, ri] = turn
            new_mask = select & ~hit
        out = KeyedStore(torch.cat([self.keys, keys], 1), torch.cat([old_payload, payload], 1),
                         torch.cat([self.mask, new_mask], 1),
                         torch.cat([old_turn, torch.where(new_mask, turn, -1)], 1))
        if cap is None:
            return out
        tie = torch.zeros(B, N) if score is None else torch.sigmoid(score.detach())
        tie_all = torch.cat([torch.zeros(B, self.size), tie], 1)
        prio = out.turn.float() * 4.0 + tie_all                # ties inside one turn: score in (0, 1)
        prio = prio.masked_fill(~out.mask, -1e9)
        k = min(cap, prio.shape[1])
        idx = prio.topk(k, dim=1).indices
        g = lambda x: torch.gather(x, 1, idx.view(B, k, *([1] * (x.dim() - 2))).expand(B, k, *x.shape[2:]))  # noqa: E731
        return KeyedStore(g(out.keys), g(out.payload), g(out.mask), g(out.turn))

    def detached(self) -> "KeyedStore":
        return replace(self, payload=self.payload.detach())

    # ---- workspace tests (never used in training) ----------------------------------------
    def emptied(self) -> "KeyedStore":
        return replace(self, mask=torch.zeros_like(self.mask))

    def shuffled(self, gen: torch.Generator) -> "KeyedStore":
        """Record order permuted (the same records; reads must not change)."""
        if self.size == 0:
            return self
        perm = torch.stack([torch.randperm(self.size, generator=gen) for _ in range(self.keys.shape[0])])
        g = lambda x: torch.gather(x, 1, perm.view(*perm.shape, *([1] * (x.dim() - 2))).expand_as(x))  # noqa: E731
        return KeyedStore(g(self.keys), g(self.payload), g(self.mask), g(self.turn))

    def other_episode(self) -> "KeyedStore":
        """The whole store of the next episode in the batch (keys and payloads)."""
        r = lambda x: x.roll(1, 0)  # noqa: E731
        return KeyedStore(r(self.keys), r(self.payload), r(self.mask), r(self.turn))

    def payload_from_other_episode(self) -> "KeyedStore":
        """Right addresses, wrong content: every record keeps its key but gets the payload
        of a record of the next episode in the batch (occupied records to occupied ones)."""
        B, R = self.mask.shape
        if R == 0 or B < 2:
            return self
        src = self.payload.roll(1, 0)
        src_mask = self.mask.roll(1, 0)
        out = self.payload.clone()
        for b in range(B):
            mine = self.mask[b].nonzero().squeeze(-1)
            theirs = src_mask[b].nonzero().squeeze(-1)
            if len(mine) and len(theirs):
                out[b, mine] = src[b, theirs[torch.arange(len(mine)) % len(theirs)]]
        return replace(self, payload=out)

    def swap_keys(self, key_a: Tensor, key_b: Tensor, rows: Tensor) -> "KeyedStore":
        """For the batch rows in ``rows``: the record filed under ``key_a`` is re-filed under
        ``key_b`` and the other way round (either may be absent). Used to move "the root
        reaches this portal" from the portal the answer depends on to the other region's source."""
        keys = self.keys.clone()
        ma = (torch.einsum("bk,brk->br", key_a, self.keys) > MATCH_COS) & self.mask & rows.unsqueeze(-1)
        mb = (torch.einsum("bk,brk->br", key_b, self.keys) > MATCH_COS) & self.mask & rows.unsqueeze(-1)
        keys = torch.where(ma.unsqueeze(-1), key_b.unsqueeze(1), keys)
        keys = torch.where(mb.unsqueeze(-1), key_a.unsqueeze(1), keys)
        return replace(self, keys=keys)
