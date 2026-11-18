"""Stage 6B: token-level batching, learned entity slots, label-side helpers and guards."""
import json
import random
from pathlib import Path

import pytest
import torch

from src.data import prosqa_text as pt
from src.data.prosqa_text_batch import encode_record
from src.data.prosqa_text_batch6b import collate_6b
from src.models.text_model import TextReasoner
from src.models.text_model_6b import EntityTextReasoner

REPO = Path(__file__).resolve().parents[1]
VALID = REPO / "DATA/PROSQA/prosqa_valid.json"
pytestmark = pytest.mark.skipif(not VALID.exists(), reason="official data missing")


@pytest.fixture(scope="module")
def valid():
    return json.loads(VALID.read_text())[:12]


def _cfg():
    from scripts.train_text import model_config
    return model_config()


def _recs(valid, level="T2", n=None):
    return [encode_record(r) for r in pt.render_split(valid[:n] if n else valid, level, "valid")]


def _model(proc="liminal", **kw):
    torch.manual_seed(0)
    m = TextReasoner  # noqa: F841 (import kept for reach_targets)
    return EntityTextReasoner(_cfg(), proc, **kw).eval()


@pytest.mark.parametrize("level", ["T0", "T2", "T3"])
def test_token_pairs_and_labels(level, valid):
    recs = _recs(valid, level)
    b = collate_6b(recs)
    n_pairs = sum(len(ts) * (len(ts) - 1) for ex in recs for ts in ex["toks"][:-1])
    assert len(b["tp_a"]) == n_pairs
    assert int((b["tp_lab"] == 1).sum()) == sum(len(ex["edges"]) for ex in recs)   # one per gold edge
    # pairs never cross sentences, never involve the question
    tok_sent = b["tok_sent"]
    assert torch.equal(tok_sent[b["tp_a"]], tok_sent[b["tp_b"]])
    assert not b["tok_isq"][b["tp_a"]].any()
    # gold mention tokens are the names' surface forms (labels only)
    flat = [w for ex in recs for ts in ex["toks"] for w in ts]
    assert len(flat) == len(b["tok_ex"])
    if level != "T3":
        for t, e, k in zip(b["g_tok"].tolist(), b["g_ex"].tolist(), b["g_ent"].tolist()):
            r = pt.render_split(valid, level, "valid")[e]
            assert flat[t].lower() in (r["names"][k].lower(), pt.plural(r["names"][k]).lower())


def test_identity_vector_ignores_case_and_context(valid):
    m = _model()
    b = collate_6b(_recs(valid, "T3", 4))
    z = torch.nn.functional.normalize(m.ident(m.emb(b["tri"], b["tri_off"])), dim=-1)
    ty = b["tok_type"]
    for t in range(0, len(ty), 37):
        same = (ty == ty[t]).nonzero().flatten()
        assert torch.allclose(z[same], z[t].expand(len(same), -1))


def test_forward_shapes_masks_and_gradients(valid):
    m = _model().train()
    recs = _recs(valid, "T2", 6)
    b = collate_6b(recs)
    m.set_steps(5)
    logits, info = m(b)
    assert logits.shape == (6, 2) and torch.isfinite(logits).all()
    A, E = info["A"], info["E_learned"]
    K = A.shape[-1]
    assert (A >= 0).all() and (A.sum(-1) <= 1 + 1e-5).all()
    assert torch.all(E.diagonal(dim1=1, dim2=2) == 0)
    inactive = info["active"] == 0
    assert torch.all(E[inactive.unsqueeze(1).expand(-1, K, -1)] == 0)
    loss = (torch.nn.functional.cross_entropy(logits, b["label"]) + m.reach_loss(info, b)
            + m.edge_loss(info, b))
    loss.backward()
    for name in ("ident", "rel", "qrole", "slot_in", "workspace", "reach_head"):
        g = [p.grad for p in getattr(m, name).parameters() if p.grad is not None]
        assert g and any(x.abs().sum() > 0 for x in g), name


@pytest.mark.parametrize("proc", ["liminal", "gin_soft"])
def test_sentence_order_invariance(proc, valid):
    m = _model(proc)
    r = pt.render_split(valid[:3], "T2", "valid")
    ex = [encode_record(x) for x in r]
    shuf = []
    for x in r:
        y = dict(x)
        order = list(range(len(x["sentences"])))
        random.Random(1).shuffle(order)
        y["sentences"] = [x["sentences"][i] for i in order]
        shuf.append(encode_record(y))
    m.set_steps(6)
    with torch.no_grad():
        a, _ = m(collate_6b(ex))
        c, _ = m(collate_6b(shuf))
    assert torch.allclose(a, c, atol=1e-4)


def test_gold_edge_source_on_slots(valid):
    m = _model()
    b = collate_6b(_recs(valid, "T1", 4))
    m.edge_source = "gold"
    with torch.no_grad():
        _, info = m(b)
    slot_of = info["slot_of"]
    for e in range(4):
        so = slot_of[e]
        n = int(b["n_ent"][e])
        if (so[:n] >= 0).all() and len(set(so[:n].tolist())) == n:      # cleanly bound example
            Ee = EntityTextReasoner._entity_view(info["E"], slot_of)[e, :n, :n]
            assert torch.equal(Ee, b["gold_adj"][e, :n, :n])
    m.edge_source = "none"
    with torch.no_grad():
        _, info = m(b)
    assert torch.all(info["E"] == 0)


def test_swap_options_flag_swaps_pointers(valid):
    m = _model()
    recs = _recs(valid, "T2", 3)
    with torch.no_grad():
        _, i0 = m(collate_6b(recs))
        _, i1 = m(collate_6b(recs, swap_options=True))
    assert torch.allclose(i0["ptr"][:, 1], i1["ptr"][:, 2]) and torch.allclose(i0["ptr"][:, 2], i1["ptr"][:, 1])


def test_slot_count_grows_with_cap():
    from src.data.prosqa_synth import generate_split
    recs = [encode_record(r) for r in pt.render_split(generate_split(14, 32, 2, seed=3), "T2", "synth")]
    b = collate_6b(recs)
    small, big = _model(max_slots=16), _model(max_slots=256)
    with torch.no_grad():
        _, i_s = small(b)
        _, i_b = big(b)
    assert i_s["A"].shape[-1] == 16 and i_b["A"].shape[-1] > 32


def test_trainer_builds_and_reloads_6b(tmp_path):
    from scripts.train_text import build, load_text_model, save
    m = build("liminal", 0, "learned", theta=0.6, tau=0.1, max_slots=40, mentions="none")
    meta = {"args": {"processor": "liminal", "entities": "learned", "theta": 0.6, "tau": 0.1, "max_slots": 40, "mentions": "none"}}
    save(tmp_path / "x.pt", m, meta)
    m2, _ = load_text_model(tmp_path / "x.pt")
    assert isinstance(m2, EntityTextReasoner) and m2.max_slots == 40
    assert all(torch.equal(p, q) for p, q in zip(m.state_dict().values(), m2.state_dict().values()))
