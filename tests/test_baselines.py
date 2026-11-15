"""Stage 5 baseline processors: interface, fairness and structural guarantees."""
from pathlib import Path

import pytest
import torch

from scripts.train_official import (build_model, make_loader, resolve_config, reverse_relation_facts,
                                    run_epoch, save_best, set_reasoning_steps)
from src.data.prosqa_official import build_official_vocab, load_prosqa_official
from src.models.baselines import BaselineProcessor, auto_width

REPO = Path(__file__).resolve().parents[1]
CFG = REPO / "configs/experiments/official_n32.yaml"
VALID = REPO / "DATA/PROSQA/prosqa_valid.json"

SPECS = {  # id: (processor, tied, layers, aggregation, width)  -- widths from auto_width
    "B1": ("gin", False, 8, "sum", 36),
    "B2": ("gin", False, 8, "max", 36),
    "B3": ("gat", False, 8, "max", 36),
    "B4": ("gin", True, 8, "max", 296),
    "B7": ("slot_transformer", False, 4, "max", 24),
    "B8": ("slot_transformer", True, 4, "max", 100),
}
LIMINAL_PROCESSOR_PARAMS = 38466


def _cfg(spec, reach=False, steps=8):
    kind, tied, layers, agg, width = spec
    over = {"model": {"processor": kind, "processor_tied": tied, "processor_layers": layers,
                      "aggregation": agg, "processor_width": width, "reach_probe": reach,
                      "reasoning_steps": steps, "max_reasoning_steps": 64}}
    return resolve_config(CFG, over)


def _model(spec, **kw):
    cfg, _, resolved = _cfg(spec, **kw)
    torch.manual_seed(0)
    return build_model(cfg, build_official_vocab([], num_slots=32)), resolved


@pytest.mark.parametrize("sid", SPECS)
def test_param_budget_and_width(sid):
    kind, tied, layers, agg, width = SPECS[sid]
    assert auto_width(kind, 64, tied, layers, LIMINAL_PROCESSOR_PARAMS, agg) == width
    m, _ = _model(SPECS[sid])
    assert isinstance(m.workspace, BaselineProcessor)
    n = sum(p.numel() for p in m.workspace.parameters())
    assert abs(n - LIMINAL_PROCESSOR_PARAMS) / LIMINAL_PROCESSOR_PARAMS < 0.05


def _probe(x):
    """Random linear read-out. (A plain .sum() of a LayerNorm output is constant, so its gradient is 0.)"""
    w = torch.randn(x.shape[-1], generator=torch.Generator().manual_seed(7))
    return (x * w).sum()


def _rand_graph(B=3, N=10, d=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    V = torch.randn(B, N, d, generator=g)
    E = (torch.rand(B, N, N, 1, generator=g) < 0.2).float()
    A = torch.ones(B, N)
    A[:, -2:] = 0.0  # two empty slots
    E[:, -2:] = 0
    E[:, :, -2:] = 0
    return V, E, A


@pytest.mark.parametrize("sid", SPECS)
def test_permutation_equivariance(sid):
    m, _ = _model(SPECS[sid])
    proc = m.workspace.eval()
    V, E, A = _rand_graph()
    perm = torch.randperm(V.shape[1], generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        out = proc(V, E, A)[1]["V_final"]
        out_p = proc(V[:, perm], E[:, perm][:, :, perm], A[:, perm])[1]["V_final"]
    assert torch.allclose(out[:, perm], out_p, atol=1e-5)


@pytest.mark.parametrize("sid", ["B1", "B2", "B3", "B4"])
def test_graph_processors_only_use_edges(sid):
    """With no edges, each slot's output depends only on its own input."""
    m, _ = _model(SPECS[sid])
    proc = m.workspace.eval()
    V, E, A = _rand_graph(B=1, N=6)
    E.zero_()
    V.requires_grad_(True)
    out = proc(V, E, A)[1]["V_final"]
    _probe(out[0, 0]).backward()
    g = V.grad[0].abs().sum(-1)
    assert g[0] > 0 and torch.all(g[1:] == 0)


@pytest.mark.parametrize("sid", ["B1", "B2", "B3", "B4"])
def test_message_direction_matches_liminal(sid):
    """Receiver i hears sender j only if E[i, j] > 0 (LIMINAL's convention)."""
    m, _ = _model(SPECS[sid])
    proc = m.workspace.eval()
    V, E, A = _rand_graph(B=1, N=4)
    E.zero_()
    E[0, 0, 1, 0] = 1.0                          # 0 receives from 1, not the reverse
    V.requires_grad_(True)
    out = proc(V, E, A)[1]["V_final"]
    _probe(out[0, 0]).backward()
    assert V.grad[0, 1].abs().sum() > 0
    V.grad = None
    out = proc(V, E, A)[1]["V_final"]
    _probe(out[0, 1]).backward()
    assert V.grad[0, 0].abs().sum() == 0


def test_transformer_ignores_edges():
    m, _ = _model(SPECS["B7"])
    proc = m.workspace.eval()
    V, E, A = _rand_graph()
    with torch.no_grad():
        a = proc(V, E, A)[1]["V_final"]
        b = proc(V, torch.zeros_like(E), A)[1]["V_final"]
    assert torch.equal(a, b)


def test_tied_steps_follow_config_untied_fixed():
    tied, _ = _model(SPECS["B4"])
    untied, _ = _model(SPECS["B2"])
    V, E, A = _rand_graph()
    set_reasoning_steps(tied, 13)
    set_reasoning_steps(untied, 13)
    assert len(tied.workspace(V, E, A)[1]["V_steps"]) == 13
    assert len(untied.workspace(V, E, A)[1]["V_steps"]) == 8


@pytest.mark.skipif(not VALID.exists(), reason="official data missing")
@pytest.mark.parametrize("sid", ["B2", "B4", "B8"])
def test_end_to_end_with_reach_probe(sid, tmp_path):
    from src.evaluation.ood import load_for_ood
    m, resolved = _model(SPECS[sid], reach=True)
    vocab = build_official_vocab([], num_slots=32)
    recs = reverse_relation_facts(load_prosqa_official(VALID, num_slots=32, seed=0,
                                                       bidirectional=False, max_samples=16))
    loader = make_loader(recs, vocab, 8, True)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    out = run_epoch(m, loader, opt, None, 1.0, reach_weight=1.0)
    assert out["reach_loss"] is not None and torch.isfinite(torch.tensor(out["loss"]))
    # checkpoint round trip, including growing the slot count at inference
    ck = tmp_path / "best.pt"
    save_best(ck, m, resolved, 0, {}, 0)
    small, v0 = load_for_ood(ck, vocab)
    big, v1 = load_for_ood(ck, vocab, num_slots=64)
    b0 = next(iter(make_loader(recs, v0, 16, False)))
    b1 = next(iter(make_loader(recs, v1, 16, False)))
    with torch.no_grad():
        l0, l1 = small(b0["facts"], b0["fact_mask"])[0], big(b1["facts"], b1["fact_mask"])[0]
    assert torch.allclose(l0, l1, atol=1e-4)


def test_liminal_default_unchanged():
    cfg, _, _ = resolve_config(CFG, {"model": {"aggregation": "max"}})
    assert cfg.model.processor == "liminal"
    m = build_model(cfg, build_official_vocab([], num_slots=32))
    assert not isinstance(m.workspace, BaselineProcessor)
