"""Stage 6.0 timing smoke: cost of a text encoder of the planned size, on this CPU.

Not a model: a stand-in with the planned shape (hashed char-trigram embeddings,
2 transformer layers, d = 64) timed on rendered T2 text, to re-estimate the
6A-6C compute (PROPOSAL.md section 7). Writes timing_smoke.json next to this file.

Usage: python results/official/stage6_learn_graph/timing_smoke.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from src.data import prosqa_text as pt  # noqa: E402
from src.data.prosqa_synth import generate_split  # noqa: E402

D, BUCKETS, BATCH = 64, 4096, 32


def trigram_ids(tok: str) -> list[int]:
    t = f"#{tok.lower()}#"
    return [hash(t[i:i + 3]) % BUCKETS for i in range(len(t) - 2)] or [0]


class Stand(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.EmbeddingBag(BUCKETS, D, mode="mean")
        layer = nn.TransformerEncoderLayer(D, 4, 128, dropout=0.0, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, 2)
        self.out = nn.Linear(D, 1)

    def forward(self, ids, offsets, B, L, mask):
        x = self.emb(ids, offsets).view(B, L, D)
        return self.out(self.enc(x, mask=mask)).mean()


def batch(recs, local: bool):
    toks = [pt.tokenize(r["text"]) for r in recs]
    L = max(map(len, toks))
    ids, offsets = [], []
    for ts in toks:
        ts = ts + ["<pad>"] * (L - len(ts))
        for t in ts:
            offsets.append(len(ids))
            ids += trigram_ids(t)
    mask = None
    if local:  # sentence-local attention for the first sequence's layout (cost proxy)
        sid, k = [], 0
        for t in toks[0] + ["<pad>"] * (L - len(toks[0])):
            sid.append(k)
            k += t in ".?"
        sid = torch.tensor(sid)
        mask = sid[:, None] != sid[None, :]
    return torch.tensor(ids), torch.tensor(offsets), len(recs), L, mask


def time_it(model, recs, local, backward, reps=3):
    args = batch(recs, local)
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        loss = model(*args)
        if backward:
            loss.backward()
        ts.append(time.perf_counter() - t)
    return min(ts), args[3]


def main() -> int:
    torch.manual_seed(0)
    m = Stand()
    train = json.loads((REPO / "DATA/PROSQA/prosqa_train.json").read_text())[:BATCH]
    res = {"params": sum(p.numel() for p in m.parameters()), "batch": BATCH, "threads": torch.get_num_threads()}
    for level in ("T0", "T2"):
        recs = pt.render_split(train, level, "train")
        for local in (False, True):
            s, L = time_it(m, recs, local, backward=True)
            res[f"train_{level}_{'local' if local else 'full'}"] = {"sec_per_batch": s, "len": L,
                                                                   "min_per_epoch": s * 17886 / BATCH / 60}
    for h, n in ((24, 64), (48, 128)):
        recs = pt.render_split(generate_split(h, n, BATCH, seed=1234), "T2", "synth")
        with torch.no_grad():
            s, L = time_it(m, recs, False, backward=False)
        res[f"eval_h{h}_n{n}_full"] = {"sec_per_batch": s, "len": L, "sec_per_300": s * 300 / BATCH}
    out = Path(__file__).with_name("timing_smoke.json")
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
