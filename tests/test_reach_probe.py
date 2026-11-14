"""Stage 4e: reachability probe — labels match BFS on real ProsQA records."""
from pathlib import Path

import pytest
import torch

from scripts.train_official import build_model, make_loader, resolve_config, reverse_relation_facts, run_epoch
from src.data.prosqa_official import build_official_vocab, load_prosqa_official

REPO = Path(__file__).resolve().parents[1]
VALID = REPO / "DATA/PROSQA/prosqa_valid.json"
pytestmark = pytest.mark.skipif(not VALID.exists(), reason="official data missing")


def _model(**over):
    model_over = {"aggregation": "max", "reach_probe": True, **over}
    cfg, _, _ = resolve_config(REPO / "configs/experiments/official_n32.yaml", {"model": model_over})
    vocab = build_official_vocab([], num_slots=32)
    torch.manual_seed(0)
    return build_model(cfg, vocab), vocab


def _batch(n=40):
    recs = reverse_relation_facts(load_prosqa_official(VALID, num_slots=32, seed=0,
                                                       bidirectional=False, max_samples=n))
    _, vocab = _model()
    return recs, next(iter(make_loader(recs, vocab, n, False)))


def test_reach_labels_find_answer_at_exactly_hop_count():
    model, _ = _model()
    recs, b = _batch()
    _, info = model(b["facts"], b["fact_mask"])
    root, o0, o1 = model._query_slots(b["facts"], b["fact_mask"])
    T = 12
    tgt, node = model.reach_targets(info["E_0"], root, T)
    rows = torch.arange(len(recs))
    pos = torch.where(b["label"] == 0, o0, o1)
    neg = torch.where(b["label"] == 0, o1, o0)
    for i, r in enumerate(recs):
        h = r["difficulty"]["num_hops"]
        assert tgt[h - 1, i, pos[i]] == 1, "positive option reached at step = hops"
        if h >= 2:
            assert tgt[h - 2, i, pos[i]] == 0, "not reached one step early"
        assert tgt[T - 1, i, neg[i]] == 0, "negative option is never reachable"
    assert bool(node[rows, root].all())
    # monotone in t
    assert bool((tgt[1:] >= tgt[:-1]).all())


def test_reach_loss_is_finite_and_has_gradient():
    model, _ = _model()
    _, b = _batch(8)
    _, info = model(b["facts"], b["fact_mask"])
    loss = model.reach_loss(info, b["facts"], b["fact_mask"])
    assert torch.isfinite(loss)
    loss.backward()
    assert model.reach_head.weight.grad is not None
    assert model.workspace.msg_layers[0].msg_mlp[0].weight.grad.abs().sum() > 0


def test_run_epoch_with_reach_weight_and_guard():
    model, vocab = _model()
    recs, _ = _batch(16)
    loader = make_loader(recs, vocab, 8, True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    out = run_epoch(model, loader, opt, None, 1.0, reach_weight=1.0)
    assert out["reach_loss"] is not None and out["reach_loss"] > 0
    plain, _ = _model(reach_probe=False)
    with pytest.raises(ValueError):
        run_epoch(plain, loader, opt, None, 1.0, reach_weight=1.0)


def test_valid_reach_loss_matches_batch_loss():
    from scripts.train_official import valid_reach_loss
    model, vocab = _model()
    recs, b = _batch(16)
    model.eval()
    with torch.no_grad():
        _, info = model(b["facts"], b["fact_mask"])
        direct = float(model.reach_loss(info, b["facts"], b["fact_mask"]))
    assert abs(valid_reach_loss(model, recs, vocab, 16) - direct) < 1e-5
