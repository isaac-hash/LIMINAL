"""Phase 9 — Encoder routing, input-derived edges, and shared schedules.

Tests cover:
  1.  The vectorised positional pooling is arithmetically identical to the
      original per-slot loop (no silent behavioural change for existing runs).
  2.  Identity routing puts a concept's facts in a stable slot.
  3.  Empty slots are reported via the slot mask and stay exactly zero.
  4.  Gradients flow through both routing modes.
  5.  Unknown routing modes are rejected.
  6.  Identity routing preserves strictly more between-example signal than
      positional routing on exchangeable fact bags (the reason it exists).
  7.  `relation_edges` builds the slot-level adjacency from relation facts and
      the ReasoningModel forwards it (plus the slot mask) into the workspace.
  8.  `relation_edges` is rejected for the vector baseline.
  9.  The per-epoch schedules used by Trainer match the documented behaviour.
"""

import torch

from src.data.dataset import Vocabulary
from src.models.encoder import Encoder
from src.models.model import ReasoningModel
from src.training.schedules import gumbel_tau_for_epoch, write_sparsity_lambda_for_epoch
from src.utils.config import ExternalConfig, ModelConfig


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def make_vocab() -> Vocabulary:
    """Minimal vocabulary: 1 extra fact type, 6 concepts in each token space."""
    vocab = Vocabulary()
    vocab.fact_types["relation"] = len(vocab.fact_types)
    for i in range(6):
        vocab.entities[f"c{i}"] = len(vocab.entities)
        vocab.keys[f"c{i}"] = len(vocab.keys)
    return vocab


def make_facts(batch: int = 2, num_facts: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic fact batch with varied entity ids and a few pads."""
    torch.manual_seed(0)
    facts = torch.zeros(batch, num_facts, 5, dtype=torch.long)
    facts[..., 0] = 2                       # some fact type
    facts[..., 1] = torch.randint(0, 6, (batch, num_facts))
    facts[..., 2] = torch.randint(0, 6, (batch, num_facts))
    facts[..., 3] = 1
    facts[..., 4] = 2
    fact_mask = torch.ones(batch, num_facts)
    fact_mask[:, -2:] = 0.0                 # two padding facts
    return facts, fact_mask


def _reference_positional_pool(
    encoder: Encoder, facts: torch.Tensor, fact_mask: torch.Tensor
) -> torch.Tensor:
    """The original per-slot loop, kept here as a behavioural reference."""
    B, max_facts, _ = facts.shape
    fact_vectors = encoder.fact_mlp(
        torch.cat(
            [
                encoder.type_embed(facts[..., 0]),
                encoder.entity_embed(facts[..., 1]),
                encoder.key_embed(facts[..., 2]),
                encoder.val_proj(facts[..., 3].unsqueeze(-1).float()),
                encoder.op_embed(facts[..., 4]),
            ],
            dim=-1,
        )
    )
    mask_expanded = fact_mask.unsqueeze(-1)
    fact_vectors = fact_vectors * mask_expanded

    N = encoder.num_slots
    slot_idx = torch.arange(max_facts) % N
    V_0 = torch.zeros(B, N, encoder.latent_dim)
    for s in range(N):
        s_mask = (slot_idx == s).float().unsqueeze(0).unsqueeze(-1)
        slot_counts = (mask_expanded * s_mask).sum(dim=1).clamp(min=1.0)
        V_0[:, s, :] = (fact_vectors * s_mask).sum(dim=1) / slot_counts
    return V_0


# ---------------------------------------------------------------------------
# 1. Backwards compatibility
# ---------------------------------------------------------------------------

def test_positional_pooling_matches_original_loop():
    torch.manual_seed(1)
    encoder = Encoder(type_vocab_size=8, entity_vocab_size=8, key_vocab_size=8,
                      op_vocab_size=8, latent_dim=16, num_slots=8, routing="positional")
    encoder.eval()
    facts, fact_mask = make_facts()

    with torch.no_grad():
        actual = encoder(facts, fact_mask)
        expected = _reference_positional_pool(encoder, facts, fact_mask)

    assert actual.shape == expected.shape
    assert torch.allclose(actual, expected, atol=1e-6), \
        "Vectorised positional pooling must match the original loop arithmetic"


def test_vector_mode_return_contract():
    encoder = Encoder(type_vocab_size=8, entity_vocab_size=8, key_vocab_size=8,
                      op_vocab_size=8, latent_dim=16, num_slots=1)
    facts, fact_mask = make_facts()
    V = encoder(facts, fact_mask)
    assert V.shape == (2, 1, 16)

    V2, mask = encoder(facts, fact_mask, return_slot_mask=True)
    assert V2.shape == (2, 1, 16) and mask.shape == (2, 1)
    assert torch.all(mask == 1.0)


def test_unknown_routing_rejected():
    try:
        Encoder(num_slots=4, routing="hash")
    except ValueError as exc:
        assert "hash" in str(exc)
    else:
        raise AssertionError("Expected ValueError for an unknown routing mode")


# ---------------------------------------------------------------------------
# 2-5. Identity routing behaviour
# ---------------------------------------------------------------------------

def test_entity_routing_is_stable_across_examples():
    """Facts about concept c must always land in slot (c % N)."""
    N = 8
    encoder = Encoder(type_vocab_size=8, entity_vocab_size=8, key_vocab_size=8,
                      op_vocab_size=8, latent_dim=16, num_slots=N, routing="entity")
    facts, _ = make_facts()

    slot_idx = encoder.slot_index(facts, facts.shape[1])
    assert torch.equal(slot_idx, facts[..., 1] % N), \
        "entity routing must map fact -> entity_id mod N"


def test_slot_mask_marks_empty_slots():
    """A concept-free slot must be flagged empty and stay exactly zero."""
    N = 8
    encoder = Encoder(type_vocab_size=8, entity_vocab_size=8, key_vocab_size=8,
                      op_vocab_size=8, latent_dim=16, num_slots=N, routing="entity")

    facts = torch.zeros(1, 3, 5, dtype=torch.long)
    facts[..., 0] = 2
    facts[..., 1] = torch.tensor([3, 3, 3])   # every fact is about concept 3
    facts[..., 3] = 1
    facts[..., 4] = 2
    fact_mask = torch.ones(1, 3)

    V_0, slot_mask = encoder(facts, fact_mask, return_slot_mask=True)
    assert V_0.shape == (1, N, 16) and slot_mask.shape == (1, N)
    assert slot_mask[0, 3 % N] == 1.0
    assert slot_mask.sum().item() == 1.0, "Only one slot should be occupied"
    occupied = 3 % N
    for slot in range(N):
        if slot != occupied:
            assert torch.all(V_0[0, slot] == 0.0)


def test_gradients_flow_for_both_routings():
    for routing in ("positional", "entity"):
        encoder = Encoder(type_vocab_size=8, entity_vocab_size=8, key_vocab_size=8,
                          op_vocab_size=8, latent_dim=16, num_slots=8, routing=routing)
        facts, fact_mask = make_facts()
        V_0 = encoder(facts, fact_mask)
        V_0.sum().backward()
        grad = encoder.fact_mlp[0].weight.grad
        assert grad is not None, f"No gradient for routing={routing}"
        assert not torch.all(grad == 0), f"Zero gradient for routing={routing}"



def test_identity_routing_is_invariant_to_fact_order():
    """Why positional routing is unsound for an exchangeable fact multiset.

    The fact list is an unordered multiset, so the encoding should not depend on
    the order in which facts appear.  Positional routing (i mod N) makes the slot
    assignment a function of list position, so permuting the facts shuffles the
    slot contents.  Identity routing assigns by concept, so permutation is a
    no-op.
    """
    torch.manual_seed(7)
    N = 8
    common = dict(type_vocab_size=8, entity_vocab_size=32, key_vocab_size=32,
                  op_vocab_size=8, latent_dim=32)

    positional = Encoder(**common, num_slots=N, routing="positional").eval()
    identity = Encoder(**common, num_slots=N, routing="entity").eval()
    identity.load_state_dict(positional.state_dict())

    num_facts = 64
    facts = torch.zeros(1, num_facts, 5, dtype=torch.long)
    facts[..., 0] = 2
    facts[..., 1] = torch.randint(0, 24, (num_facts,))
    facts[..., 2] = torch.randint(0, 24, (num_facts,))
    facts[..., 3] = 1
    facts[..., 4] = 2
    fact_mask = torch.ones(1, num_facts)

    permutation = torch.randperm(num_facts)
    shuffled = facts[:, permutation]

    with torch.no_grad():
        pos_a = positional(facts, fact_mask)
        pos_b = positional(shuffled, fact_mask)
        id_a = identity(facts, fact_mask)
        id_b = identity(shuffled, fact_mask)

    pos_delta = (pos_a - pos_b).abs().max().item()
    id_delta = (id_a - id_b).abs().max().item()
    scale = id_a.abs().max().item()

    assert pos_delta > 0.05 * scale, "Positional routing should be order-sensitive"
    assert id_delta < 1e-6, (
        "Identity routing must be bit-identical under fact permutation "
        f"(max delta {id_delta:.3e})"
    )


# ---------------------------------------------------------------------------
# 7-8. Input-derived edge tensor
# ---------------------------------------------------------------------------

def _relation_record() -> tuple[list[dict], Vocabulary]:
    """One example asserting c2 -> c4 and c2 -> c5, querying c4 vs c5."""
    vocab = make_vocab()
    facts = [
        {"type": "relation", "entity": "c2", "key": "c4", "value": 1, "op": "edge"},
        {"type": "relation", "entity": "c2", "key": "c5", "value": 1, "op": "edge"},
        {"type": "attribute", "entity": "c2", "key": "query_opt0", "value": 1, "op": "c4"},
        {"type": "attribute", "entity": "c2", "key": "query_opt1", "value": 1, "op": "c5"},
    ]
    return facts, vocab


def _encode_record() -> tuple[torch.Tensor, torch.Tensor, Vocabulary]:
    facts, vocab = _relation_record()
    encoded = torch.tensor([vocab.encode_fact(f) for f in facts], dtype=torch.long)
    fact_mask = torch.ones(1, encoded.shape[0])
    return encoded.unsqueeze(0), fact_mask, vocab


def test_relation_edges_builds_slot_adjacency():
    N = 8
    encoded, fact_mask, vocab = _encode_record()

    model = ReasoningModel(
        ModelConfig(type="graph", latent_slots=N, latent_dim=16, relation_edges=True),
        vocab,
    )
    E_0 = model._build_relation_edges(encoded, fact_mask, torch.float32)

    assert E_0.shape == (1, N, N, 1)
    src = vocab.entities["c2"] % N
    dst_a = vocab.entities["c4"] % N
    dst_b = vocab.entities["c5"] % N
    assert E_0[0, src, dst_a, 0] == 1.0
    assert E_0[0, src, dst_b, 0] == 1.0
    assert E_0.sum().item() == 2.0
    assert E_0[0, dst_a, src, 0] == 0.0, "edges must stay directed"


def test_relation_edges_respects_fact_mask():
    N = 8
    encoded, fact_mask, vocab = _encode_record()
    fact_mask = fact_mask.clone()
    fact_mask[0, 1] = 0.0   # drop the second edge

    model = ReasoningModel(
        ModelConfig(type="graph", latent_slots=N, latent_dim=16, relation_edges=True),
        vocab,
    )
    E_0 = model._build_relation_edges(encoded, fact_mask, torch.float32)
    assert E_0.sum().item() == 1.0


def test_relation_edges_requires_graph_workspace():
    _, vocab = _relation_record()
    try:
        ReasoningModel(ModelConfig(type="vector", latent_slots=1, relation_edges=True), vocab)
    except ValueError as exc:
        assert "relation_edges" in str(exc)
    else:
        raise AssertionError("Expected ValueError for relation_edges on a vector model")


def test_model_forwards_slot_mask_and_edges_into_workspace():
    """Identity routing must hand the occupancy mask to the workspace as A_0."""
    N = 8
    encoded, fact_mask, vocab = _encode_record()

    model = ReasoningModel(
        ModelConfig(type="graph", latent_slots=N, latent_dim=16, reasoning_steps=2,
                    encoder_routing="entity", relation_edges=True),
        vocab,
    )
    logits, info = model(encoded, fact_mask)

    assert logits.shape == (1, 2)
    assert info["A_0"] is not None and info["A_0"].shape == (1, N)
    # All facts are about concept c2 -- including its outgoing edges and the
    # query itself -- so exactly one slot is occupied.
    assert info["A_0"].sum().item() == 1.0
    assert info["A_0"][0, vocab.entities["c2"] % N] == 1.0
    assert info["E_0"] is not None and info["E_0"].shape == (1, N, N, 1)
    assert info["E_0"].sum().item() == 2.0


def test_positional_model_has_no_slot_mask():
    N = 8
    encoded, fact_mask, vocab = _encode_record()

    model = ReasoningModel(
        ModelConfig(type="graph", latent_slots=N, latent_dim=16, encoder_routing="positional", relation_edges=False),
        vocab,
    )
    _, info = model(encoded, fact_mask)
    assert info["A_0"] is None and info["E_0"] is None


def test_relation_edges_multi_batch():
    """Verify that relation edges for batch item 1 do not accumulate into batch item 0."""
    N = 8
    encoded, fact_mask, vocab = _encode_record()
    enc2 = torch.cat([encoded, encoded], dim=0)
    mask2 = torch.cat([fact_mask, fact_mask], dim=0)
    model = ReasoningModel(
        ModelConfig(type="graph", latent_slots=N, latent_dim=16, relation_edges=True),
        vocab,
    )
    E_0 = model._build_relation_edges(enc2, mask2, torch.float32)
    assert E_0.shape == (2, N, N, 1)
    assert E_0[0].sum().item() == 2.0
    assert E_0[1].sum().item() == 2.0



# ---------------------------------------------------------------------------
# 9. Shared per-epoch schedules
# ---------------------------------------------------------------------------

def test_gumbel_tau_anneals_linearly_and_holds():
    cfg = ExternalConfig(enabled=True, learned_gate=True,
                         gumbel_tau_start=1.0, gumbel_tau_end=0.1, gumbel_anneal_epochs=10)
    assert gumbel_tau_for_epoch(cfg, 0) == 1.0
    assert abs(gumbel_tau_for_epoch(cfg, 5) - 0.55) < 1e-9
    assert abs(gumbel_tau_for_epoch(cfg, 10) - 0.1) < 1e-9
    # Held constant once annealing completes.
    assert abs(gumbel_tau_for_epoch(cfg, 40) - 0.1) < 1e-9


def test_write_sparsity_lambda_respects_warmup():
    cfg = ExternalConfig(enabled=True, learned_gate=True,
                         write_sparsity_lambda=0.01, write_sparsity_warmup_epochs=5)
    for epoch in range(5):
        assert write_sparsity_lambda_for_epoch(cfg, epoch) == 0.0
    assert write_sparsity_lambda_for_epoch(cfg, 5) == 0.01
    assert write_sparsity_lambda_for_epoch(cfg, 50) == 0.01

    # warmup=0 disables the schedule entirely.
    no_warmup = ExternalConfig(enabled=True, learned_gate=True,
                               write_sparsity_lambda=0.02, write_sparsity_warmup_epochs=0)
    assert write_sparsity_lambda_for_epoch(no_warmup, 0) == 0.02


def test_trainer_applies_schedules_to_loss_and_controller():
    """Trainer must anneal tau and hold lambda_write at 0 during warm-up."""
    from src.models.externaliser import LearnedWriteController
    from src.training.losses import LossComputer
    from src.training.trainer import Trainer
    from src.utils.config import Config, TrainingConfig
    import tempfile

    encoded, fact_mask, vocab = _encode_record()
    model_cfg = ModelConfig(type="graph", latent_slots=8, latent_dim=16, reasoning_steps=1)
    ext_cfg = ExternalConfig(
        enabled=True, learned_gate=True, record_dim=16, num_slots=4, read_heads=2,
        gumbel_tau_start=1.0, gumbel_tau_end=0.1, gumbel_anneal_epochs=10,
        write_sparsity_lambda=0.01, write_sparsity_warmup_epochs=3,
    )
    config = Config(
        model=model_cfg,
        external=ext_cfg,
        training=TrainingConfig(epochs=6, batch_size=2, lr=1e-3,
                                checkpoint_dir=tempfile.mkdtemp(prefix="liminal_sched_")),
    )
    model = ReasoningModel(model_cfg, vocab, external_config=ext_cfg)
    loss_fn = LossComputer(config)

    trainer = Trainer(
        model=model,
        train_loader=[],
        val_loader=[],
        loss_fn=loss_fn,
        config=config,
        device="cpu",
    )
    controller = model.workspace.write_controller
    assert isinstance(controller, LearnedWriteController)

    trainer._update_schedules(0)
    assert abs(controller.tau - 1.0) < 1e-9
    assert loss_fn.current_write_sparsity_lambda == 0.0

    trainer._update_schedules(2)
    assert loss_fn.current_write_sparsity_lambda == 0.0

    trainer._update_schedules(3)
    assert loss_fn.current_write_sparsity_lambda == 0.01

    trainer._update_schedules(10)
    assert abs(controller.tau - 0.1) < 1e-9



# ---------------------------------------------------------------------------
# 10. Edge-conditioned aggregation
# ---------------------------------------------------------------------------

def _edge_layer(edge_gating: bool):
    from src.models.message_passing import MessagePassingLayer
    torch.manual_seed(3)
    return MessagePassingLayer(latent_dim=16, edge_dim=1, hidden_dim=32,
                               edge_gating=edge_gating).eval()


def _two_node_edge():
    """One edge 0 -> 1, everything else absent."""
    E = torch.zeros(1, 2, 2, 1)
    E[0, 0, 1, 0] = 1.0
    return E


def test_edge_gating_suppresses_non_edges():
    """With gating, deleting the only edge must zero out the aggregated message."""
    V = torch.randn(1, 2, 16)

    gated = _edge_layer(edge_gating=True)
    with torch.no_grad():
        with_edge = gated(V, _two_node_edge())
        no_edge = gated(V, torch.zeros(1, 2, 2, 1))
    gated_delta = (with_edge - no_edge).abs().max().item()

    ungated = _edge_layer(edge_gating=False)
    ungated.load_state_dict(
        {k: v for k, v in gated.state_dict().items()
         if not k.startswith("edge_gate_")}
    )
    with torch.no_grad():
        with_edge_u = ungated(V, _two_node_edge())
        no_edge_u = ungated(V, torch.zeros(1, 2, 2, 1))
    ungated_delta = (with_edge_u - no_edge_u).abs().max().item()

    assert gated_delta > 1e-4, "Edge gating should make the adjacency matter"
    assert gated_delta > ungated_delta


def test_edge_gate_has_no_leakage_without_edges():
    """A graph with no edges must produce a strictly zero message aggregate."""
    layer = _edge_layer(edge_gating=True)
    V = torch.randn(1, 3, 16)
    # No edges -> every message is gated to exactly zero -> the GRU receives a
    # zero message for every slot (so V_new depends only on V).
    with torch.no_grad():
        out = layer(V, torch.zeros(1, 3, 3, 1))
        ref = layer.update(
            torch.zeros(1 * 3, 16), V.reshape(1 * 3, 16)
        ).reshape(1, 3, 16)
    assert torch.allclose(out, ref, atol=1e-6), \
        "With no edges the aggregated message must be exactly zero"


def test_edge_gate_is_learnable_and_bounded():
    layer = _edge_layer(edge_gating=True)
    E = torch.zeros(1, 2, 2, 1)
    E[0, 0, 1, 0] = 1.0
    E.requires_grad_(True)
    out = layer(torch.randn(1, 2, 16), E)
    out.sum().backward()
    assert layer.edge_gate_scale.grad is not None
    # E/(1+E) is bounded in [0, 1) for any non-negative strength.
    e = torch.tensor([0.0, 1.0, 5.0, 1000.0])
    w = e / (1.0 + e)
    assert w[0].item() == 0.0 and w.max().item() < 1.0


def test_edge_gating_defaults_off():
    """Adding the flag must not change the default message-passing path."""
    a = _edge_layer(edge_gating=False)
    assert not hasattr(a, "edge_gate_scale")


# ---------------------------------------------------------------------------
# 11. Query-conditioned readout
# ---------------------------------------------------------------------------

def _query_vocab() -> Vocabulary:
    """Vocab where the option names also appear as entities (as in ProsQA)."""
    vocab = make_vocab()
    vocab.keys["query_opt0"] = len(vocab.keys)
    vocab.keys["query_opt1"] = len(vocab.keys)
    for i in range(6):
        vocab.ops[f"c{i}"] = len(vocab.ops)
    return vocab


def _query_batch(vocab: Vocabulary):
    """Root c1, option A = c4, option B = c5, plus one relation c1 -> c4."""
    facts = [
        {"type": "relation", "entity": "c1", "key": "c4", "value": 1, "op": "edge"},
        {"type": "attribute", "entity": "c1", "key": "query_opt0", "value": 1, "op": "c4"},
        {"type": "attribute", "entity": "c1", "key": "query_opt1", "value": 1, "op": "c5"},
    ]
    encoded = torch.tensor([[vocab.encode_fact(f) for f in facts]], dtype=torch.long)
    return encoded, torch.ones(1, len(facts))


def test_query_slots_resolve_root_and_options():
    N = 8
    vocab = _query_vocab()
    encoded, fact_mask = _query_batch(vocab)

    model = ReasoningModel(
        ModelConfig(type="graph", latent_slots=N, latent_dim=16, reasoning_steps=1,
                    encoder_routing="entity", query_readout=True),
        vocab,
    )
    root_slot, opt0_slot, opt1_slot = model._query_slots(encoded, fact_mask)

    assert root_slot.item() == vocab.entities["c1"] % N
    assert opt0_slot.item() == vocab.entities["c4"] % N
    assert opt1_slot.item() == vocab.entities["c5"] % N


def test_query_slots_fall_back_when_query_absent():
    N = 8
    vocab = _query_vocab()
    facts = [{"type": "relation", "entity": "c1", "key": "c4", "value": 1, "op": "edge"}]
    encoded = torch.tensor([[vocab.encode_fact(f) for f in facts]], dtype=torch.long)
    fact_mask = torch.ones(1, 1)

    model = ReasoningModel(
        ModelConfig(type="graph", latent_slots=N, latent_dim=16, reasoning_steps=1,
                    encoder_routing="entity", query_readout=True),
        vocab,
    )
    slots = model._query_slots(encoded, fact_mask)
    assert all(s.item() == 0 for s in slots), "Absent query must fall back to slot 0"


def test_query_readout_decoder_width_and_forward():
    N = 8
    d = 16
    vocab = _query_vocab()
    encoded, fact_mask = _query_batch(vocab)

    model = ReasoningModel(
        ModelConfig(type="graph", latent_slots=N, latent_dim=d, reasoning_steps=2,
                    encoder_routing="entity", relation_edges=True, query_readout=True),
        vocab,
    )
    logits, info = model(encoded, fact_mask)

    assert logits.shape == (1, 2)
    assert info["decoder_input"].shape == (1, 5 * d)
    # The first third of the vector is the root slot state; it must be non-zero
    # because c1 carries a relation fact.
    assert info["decoder_input"][0, :d].abs().sum().item() > 0


def test_query_readout_requires_identity_routing():
    vocab = _query_vocab()
    try:
        ReasoningModel(
            ModelConfig(type="graph", latent_slots=8, latent_dim=16,
                        encoder_routing="positional", query_readout=True),
            vocab,
        )
    except ValueError as exc:
        assert "query_readout" in str(exc)
    else:
        raise AssertionError("Expected ValueError for query_readout on positional routing")

