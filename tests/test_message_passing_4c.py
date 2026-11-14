"""Stage 4c message-passing options: max aggregation and input injection."""
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.models.message_passing import MessagePassingLayer  # noqa: E402


def _chain_E(n, edges):
    E = torch.zeros(1, n, n, 1)
    for i, j in edges:  # receiver i aggregates from sender j
        E[0, i, j, 0] = 1.0
    return E


def test_max_requires_edge_gating_and_valid_name():
    with pytest.raises(ValueError):
        MessagePassingLayer(8, aggregation="max", edge_gating=False)
    with pytest.raises(ValueError):
        MessagePassingLayer(8, aggregation="mean", edge_gating=True)


def test_max_nodes_without_neighbours_get_zero_message():
    torch.manual_seed(0)
    layer = MessagePassingLayer(8, edge_gating=True, aggregation="max")
    V = torch.randn(1, 4, 8)
    E = _chain_E(4, [(1, 0)])  # only slot 1 receives (from 0)
    # reference: GRU update with zero message for isolated slots
    out = layer(V, E)
    ref = layer.update(torch.zeros(1, 8), V[0, 2:3])
    assert torch.allclose(out[0, 2], ref[0], atol=1e-6)


def test_max_ignores_non_neighbour_senders():
    torch.manual_seed(0)
    layer = MessagePassingLayer(8, edge_gating=True, aggregation="max")
    V = torch.randn(1, 4, 8)
    E = _chain_E(4, [(1, 0)])
    out1 = layer(V, E)
    V2 = V.clone()
    V2[0, 3] = 100.0  # slot 3 is not a neighbour of slot 1
    out2 = layer(V2, E)
    assert torch.allclose(out1[0, 1], out2[0, 1], atol=1e-6)


def test_max_is_permutation_equivariant():
    torch.manual_seed(0)
    layer = MessagePassingLayer(8, edge_gating=True, aggregation="max", input_injection=True)
    V = torch.randn(1, 5, 8)
    E = _chain_E(5, [(1, 0), (2, 1), (2, 0), (4, 3)])
    p = torch.tensor([3, 0, 4, 1, 2])
    out = layer(V, E, V0=V)
    out_p = layer(V[:, p], E[:, p][:, :, p], V0=V[:, p])
    assert torch.allclose(out[:, p], out_p, atol=1e-5)


def test_injection_requires_v0_and_changes_output():
    torch.manual_seed(0)
    layer = MessagePassingLayer(8, edge_gating=True, input_injection=True)
    V = torch.randn(1, 3, 8)
    E = _chain_E(3, [(1, 0)])
    with pytest.raises(ValueError):
        layer(V, E)
    assert not torch.allclose(layer(V, E, V0=V), layer(V, E, V0=torch.zeros_like(V)))


def test_default_layer_unchanged_by_v0_argument():
    torch.manual_seed(0)
    layer = MessagePassingLayer(8, edge_gating=True)
    V = torch.randn(2, 4, 8)
    E = _chain_E(4, [(1, 0), (2, 1)]).expand(2, -1, -1, -1)
    assert torch.equal(layer(V, E), layer(V, E, V0=torch.randn_like(V)))


def test_stage3_checkpoint_still_loads_strict():
    run = REPO / "results/official/stage3_full_runs/full_seed0_20261113T161658Z"
    if not (run / "best.pt").exists():
        pytest.skip("Stage 3 checkpoint not present")
    from scripts.train_official import load_model_from_checkpoint
    vocab = torch.load(run / "vocab.pt", weights_only=False)
    load_model_from_checkpoint(run / "best.pt", vocab)  # strict=True inside


def test_confidence_halting_matches_fixed_steps_when_threshold_unreachable():
    """conf > 1 never triggers, so halting must equal a plain t_max-step evaluation."""
    run = REPO / "results/official/stage3_full_runs/full_seed0_20261113T161658Z"
    if not (run / "best.pt").exists():
        pytest.skip("Stage 3 checkpoint not present")
    from scripts.train_official import reverse_relation_facts
    from src.data.prosqa_official import load_prosqa_official
    from src.evaluation.official_eval import evaluate_official
    from src.evaluation.ood import evaluate_confidence_halting, load_for_ood
    vocab = torch.load(run / "vocab.pt", weights_only=False)
    recs = reverse_relation_facts(load_prosqa_official(
        REPO / "DATA/PROSQA/prosqa_valid.json", num_slots=32, seed=0, max_samples=64, bidirectional=False))
    m, v = load_for_ood(run / "best.pt", vocab, reasoning_steps=8)
    fixed = evaluate_official(m, recs, v, split_name="valid")["accuracy"]
    h = evaluate_confidence_halting(m, recs, v, t_max=8, conf=1.01)
    assert h["accuracy"] == fixed and h["frac_never_confident"] == 1.0 and h["mean_halt_step"] == 8
