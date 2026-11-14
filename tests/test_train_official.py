"""Tests for scripts/train_official.py and src/utils/slot_guard.py.

Uses a tiny synthetic graph-record generator (same record format as the
official ProsQA loader) so these tests do not depend on
src/data/prosqa_official.py or src/evaluation/official_eval.py.
"""

from __future__ import annotations

import importlib.util
import random
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.data.dataset import ReasoningDataset, Vocabulary, collate_reasoning_batch  # noqa: E402
from src.training.losses import LossComputer  # noqa: E402
from src.utils.config import Config, ExternalConfig, ModelConfig, TrainingConfig, load_config  # noqa: E402
from src.utils.slot_guard import (  # noqa: E402
    SlotGuardError,
    assert_no_slot_collisions,
    assert_query_slots,
    assert_slot_bijection,
)

_spec = importlib.util.spec_from_file_location("train_official", REPO / "scripts" / "train_official.py")
train_official = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(train_official)

N_SLOTS = 8


# ---------------------------------------------------------------------------
# Synthetic data
# ---------------------------------------------------------------------------

def make_graph_record(rng: random.Random, idx: int, num_slots: int = N_SLOTS,
                      bidirectional: bool = True) -> dict:
    """Two disconnected components: root ->...-> target, and a component holding neg.

    Local names e0..e{num_slots-1}; label = index of the reachable option.
    """
    names = [f"e{i}" for i in range(num_slots)]
    rng.shuffle(names)
    hops = rng.randint(1, 3)
    path = names[: hops + 1]                 # root ... target
    other = names[hops + 1: num_slots]       # component without root
    root, target = path[0], path[-1]
    neg = other[-1]
    edges = list(zip(path[:-1], path[1:]))
    edges += list(zip(other[:-1], other[1:]))
    facts = []
    for n in path + other:
        facts.append({"type": "entity", "entity": n, "key": "concept", "value": 1, "op": "none"})
    for s, d in edges:
        facts.append({"type": "relation", "entity": s, "key": d, "value": 1, "op": "none"})
        if bidirectional:
            facts.append({"type": "relation", "entity": d, "key": s, "value": 1, "op": "none"})
    opts = [target, neg]
    rng.shuffle(opts)
    facts.append({"type": "attribute", "entity": root, "key": "query_opt0", "value": 1, "op": opts[0]})
    facts.append({"type": "attribute", "entity": root, "key": "query_opt1", "value": 1, "op": opts[1]})
    return {
        "id": f"syn_{idx}",
        "task_family": "synthetic_prosqa",
        "input_facts": facts,
        "ground_truth": 0 if opts[0] == target else 1,
        "difficulty": {"num_hops": hops, "dataset": "synthetic"},
        "proof_trace": [],
    }


def make_records(n: int, seed: int = 0, num_slots: int = N_SLOTS) -> list[dict]:
    rng = random.Random(seed)
    return [make_graph_record(rng, i, num_slots) for i in range(n)]


def make_vocab(records, num_slots: int = N_SLOTS) -> Vocabulary:
    """Mimics the build_official_vocab contract: pre-seed e0..e{N-1}."""
    v = Vocabulary()
    for i in range(num_slots):
        name = f"e{i}"
        for table, inv in ((v.entities, v.idx2entity), (v.keys, v.idx2key), (v.ops, v.idx2op)):
            table[name] = len(table)
            inv[table[name]] = name
    v.build_from_records(records)
    return v


def small_cfg(reasoning_steps: int = 3, external: bool = False) -> Config:
    return Config(
        model=ModelConfig(type="graph", latent_slots=N_SLOTS, latent_dim=16, msg_hidden_dim=32,
                          update_hidden_dim=32, decoder_hidden_dim=32, num_classes=2,
                          reasoning_steps=reasoning_steps, encoder_routing="entity",
                          relation_edges=True, edge_gating=True, query_readout=True),
        external=ExternalConfig(enabled=external),
        training=TrainingConfig(lr=5e-3, weight_decay=0.0, grad_clip=1.0, batch_size=16),
        seed=0,
    )


@pytest.fixture(scope="module")
def data():
    recs = make_records(64, seed=1)
    return recs, make_vocab(recs)


def _full_batch(recs, vocab):
    ds = ReasoningDataset(recs, vocab)
    return collate_reasoning_batch([ds[i] for i in range(len(ds))])


# ---------------------------------------------------------------------------
# Config file
# ---------------------------------------------------------------------------

def test_official_config_resolves():
    cfg, official, resolved = train_official.resolve_config(train_official.DEFAULT_CONFIG, {})
    m = cfg.model
    assert (m.latent_slots, m.latent_dim, m.reasoning_steps) == (32, 64, 8)
    assert m.reasoning_steps <= m.max_reasoning_steps
    assert m.encoder_routing == "entity" and m.relation_edges and m.edge_gating and m.query_readout
    assert cfg.external.enabled is False
    assert official["patience"] > 0 and "official" not in resolved
    assert official["bidirectional"] is False and official["relation_direction"] == "reversed"
    cfg2, _, _ = train_official.resolve_config(
        train_official.DEFAULT_CONFIG,
        train_official.parse_overrides(["model.reasoning_steps=6", "official.patience=3"]))
    assert cfg2.model.reasoning_steps == 6


def test_external_off_builds_no_external_modules_and_loss_is_ce(data):
    recs, vocab = data
    cfg = small_cfg()
    model = train_official.build_model(cfg, vocab)
    ws = model.workspace
    assert ws.write_controller is None and ws.read_controller is None and ws.edge_adapter is None
    batch = _full_batch(recs[:8], vocab)
    logits, info = model(batch["facts"], batch["fact_mask"])
    assert info["workspace"] is None and info["write_gate"] is None
    lc_loss, breakdown = LossComputer(cfg)(logits, batch["label"], info)
    ce = F.cross_entropy(logits, batch["label"])
    assert torch.allclose(lc_loss, ce)
    assert set(breakdown) == {"loss_total", "loss_answer"}


# ---------------------------------------------------------------------------
# Training behaviour
# ---------------------------------------------------------------------------

def test_overfit_single_batch(data):
    recs, vocab = data
    train_official.seed_everything(0)
    model = train_official.build_model(small_cfg(), vocab)
    batch = _full_batch(recs[:16], vocab)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=0.0)
    acc = 0.0
    for _ in range(400):
        logits, _ = model(batch["facts"], batch["fact_mask"])
        loss = F.cross_entropy(logits, batch["label"])
        opt.zero_grad()
        loss.backward()
        opt.step()
        acc = (logits.argmax(-1) == batch["label"]).float().mean().item()
        if acc == 1.0 and loss.item() < 0.05:
            break
    model.eval()
    with torch.no_grad():
        logits, _ = model(batch["facts"], batch["fact_mask"])
    assert (logits.argmax(-1) == batch["label"]).float().mean().item() == 1.0


def _first_losses(recs, vocab, seed, steps=3):
    gen = train_official.seed_everything(seed)
    cfg = small_cfg()
    model = train_official.build_model(cfg, vocab)
    loader = train_official.make_loader(recs, vocab, 8, shuffle=True, generator=gen)
    opt, sched = train_official.build_optimizer(model, cfg, len(loader), 2, 0.5, 0.05)
    out = train_official.run_epoch(model, loader, opt, sched, 1.0, max_steps=steps)
    return out["step_losses"]


def test_same_seed_identical_first_steps(data):
    recs, vocab = data
    a = _first_losses(recs, vocab, seed=123)
    b = _first_losses(recs, vocab, seed=123)
    c = _first_losses(recs, vocab, seed=7)
    assert len(a) == 3 and a == b
    assert a != c


def test_nonfinite_loss_aborts(data):
    recs, vocab = data
    model = train_official.build_model(small_cfg(), vocab)
    with torch.no_grad():
        model.decoder.parameters().__next__().fill_(float("nan"))
    loader = train_official.make_loader(recs[:8], vocab, 8, shuffle=False)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    with pytest.raises(train_official.NonFiniteLossError):
        train_official.run_epoch(model, loader, opt, None, 1.0)


def test_lr_schedule_warmup_then_cosine():
    f = train_official.lr_multiplier
    assert f(0, 10, 100, 0.05) == pytest.approx(0.1)
    assert f(9, 10, 100, 0.05) == pytest.approx(1.0)
    assert f(10, 10, 100, 0.05) == pytest.approx(1.0)
    assert f(100, 10, 100, 0.05) == pytest.approx(0.05)
    assert f(55, 10, 100, 0.05) < f(30, 10, 100, 0.05)


# ---------------------------------------------------------------------------
# Slot guards
# ---------------------------------------------------------------------------

def test_slot_guards_pass_on_clean_data(data):
    recs, vocab = data
    assert assert_slot_bijection(vocab, N_SLOTS)["is_bijection"]
    assert assert_no_slot_collisions(recs, vocab, N_SLOTS)["num_records"] == len(recs)
    model = train_official.build_model(small_cfg(), vocab)
    assert assert_query_slots(model, _full_batch(recs[:10], vocab), recs[:10], vocab)["num_checked"] == 10


def test_slot_guards_catch_colliding_vocab(data):
    recs, _ = data
    # Filler entities between e3 and e4 shift ids so e4..e7 land in the same
    # slots as e0..e3 (the id % N aliasing the old 16-slot setup suffered from).
    order = ["e0", "e1", "e2", "e3", "f0", "f1", "f2", "f3", "e4", "e5", "e6", "e7"]
    bad = Vocabulary()
    bad.build_from_records([{"input_facts": [{"type": "entity", "entity": n} for n in order]}] + recs)
    assert bad.entities["e0"] % N_SLOTS == bad.entities["e4"] % N_SLOTS
    with pytest.raises(SlotGuardError):
        assert_slot_bijection(bad, N_SLOTS)
    with pytest.raises(SlotGuardError, match="collide"):
        assert_no_slot_collisions(recs, bad, N_SLOTS)
    # With fewer slots than entities per example, collisions are unavoidable.
    good = make_vocab(recs)
    with pytest.raises(SlotGuardError):
        assert_slot_bijection(good, N_SLOTS // 2)
    with pytest.raises(SlotGuardError):
        assert_no_slot_collisions(recs, good, N_SLOTS // 2)


def test_slot_guard_catches_unknown_entity(data):
    recs, vocab = data
    rec = dict(recs[0])
    rec["input_facts"] = recs[0]["input_facts"] + [
        {"type": "relation", "entity": "e0", "key": "zzz", "value": 1, "op": "none"}]
    with pytest.raises(SlotGuardError):
        assert_no_slot_collisions([rec], vocab, N_SLOTS)
    # Entity known but missing from vocab.keys: edge would be silently dropped.
    v2 = make_vocab(recs)
    del v2.keys["e0"]
    rec2 = dict(recs[0])
    rec2["input_facts"] = recs[0]["input_facts"] + [
        {"type": "relation", "entity": "e1", "key": "e0", "value": 1, "op": "none"}]
    with pytest.raises(SlotGuardError, match="vocab.keys"):
        assert_no_slot_collisions([rec2], v2, N_SLOTS)


def test_query_slot_guard_catches_mismatch(data):
    recs, vocab = data
    model = train_official.build_model(small_cfg(), vocab)
    batch = _full_batch(recs[:1], vocab)
    # Records list disagrees with the batch: options swapped.
    swapped = dict(recs[0])
    q0, q1 = recs[0]["input_facts"][-2], recs[0]["input_facts"][-1]
    swapped["input_facts"] = recs[0]["input_facts"][:-2] + [
        {**q0, "op": q1["op"]}, {**q1, "op": q0["op"]}]
    with pytest.raises(SlotGuardError):
        assert_query_slots(model, batch, [swapped], vocab)
    no_query = dict(recs[0])
    no_query["input_facts"] = [f for f in recs[0]["input_facts"] if not f["key"].startswith("query")]
    b2 = _full_batch([no_query], vocab)
    with pytest.raises(SlotGuardError):
        assert_query_slots(model, b2, [no_query], vocab)


# ---------------------------------------------------------------------------
# Checkpointing and reasoning steps
# ---------------------------------------------------------------------------

def test_checkpoint_roundtrip_identical_logits(data, tmp_path):
    recs, vocab = data
    cfg = small_cfg()
    train_official.seed_everything(0)
    model = train_official.build_model(cfg, vocab)
    loader = train_official.make_loader(recs, vocab, 16, shuffle=False)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    train_official.run_epoch(model, loader, opt, None, 1.0, max_steps=2)
    model.eval()
    batch = _full_batch(recs[:16], vocab)
    with torch.no_grad():
        ref, _ = model(batch["facts"], batch["fact_mask"])
    from dataclasses import asdict
    resolved ={"seed": 0, "model": asdict(cfg.model), "external": asdict(cfg.external),
                "training": asdict(cfg.training), "official": {"x": 1}}
    path = tmp_path / "best.pt"
    train_official.save_best(path, model, resolved, 0, {"accuracy": 0.5}, 0)
    loaded = train_official.load_model_from_checkpoint(path, vocab)
    with torch.no_grad():
        out, _ = loaded(batch["facts"], batch["fact_mask"])
    assert torch.equal(ref, out)


def test_reasoning_steps_controls_message_passing(data):
    recs, vocab = data
    batch = _full_batch(recs[:4], vocab)
    counts, outputs = {}, {}
    for T in (2, 5):
        torch.manual_seed(0)
        model = train_official.build_model(small_cfg(reasoning_steps=T), vocab)
        calls = []
        model.workspace.msg_layers[0].register_forward_hook(lambda *a: calls.append(1))
        with torch.no_grad():
            logits, info = model(batch["facts"], batch["fact_mask"])
        counts[T] = len(calls)
        assert len(info["trajectory"]) == T + 1
        outputs[T] = logits
    assert counts == {2: 2, 5: 5}
    assert not torch.allclose(outputs[2], outputs[5])


def test_reasoning_steps_cannot_exceed_max(data):
    _, vocab = data
    cfg = small_cfg()
    cfg = replace(cfg, model=replace(cfg.model, reasoning_steps=20, max_reasoning_steps=16))
    with pytest.raises(ValueError):
        train_official.build_model(cfg, vocab)


def _chain_influence(records, vocab):
    """|d V_final[target] / d V_0[root]| and the reverse, for record 0."""
    model = train_official.build_model(small_cfg(reasoning_steps=4), vocab)
    b = _full_batch(records[:1], vocab)
    V0, mask = model.encoder(b["facts"], b["fact_mask"], return_slot_mask=True)
    E = model._build_relation_edges(b["facts"], b["fact_mask"], V0.dtype)
    V0 = V0.detach().requires_grad_(True)
    _, info = model.workspace(V0, E_0=E, A_0=mask)
    root_s, o0_s, o1_s = (int(x) for x in model._query_slots(b["facts"], b["fact_mask"]))
    tgt_s = o0_s if records[0]["ground_truth"] == 0 else o1_s
    g_fwd, = torch.autograd.grad(info["V_final"][0, tgt_s].sum(), V0, retain_graph=True)
    g_bwd, = torch.autograd.grad(info["V_final"][0, root_s].sum(), V0)
    return float(g_fwd[0, root_s].norm()), float(g_bwd[0, tgt_s].norm())


def test_message_direction_forward_vs_reversed():
    # Forward-only chain root -> ... -> target (2-3 hops, within 4 steps).
    rng = random.Random(3)
    recs = [r for r in (make_graph_record(rng, i, bidirectional=False) for i in range(50))
            if r["difficulty"]["num_hops"] >= 2][:1]
    vocab = make_vocab(recs)
    root_to_tgt, tgt_to_root = _chain_influence(recs, vocab)
    assert root_to_tgt == 0.0 and tgt_to_root > 0.0   # messages travel dst -> src
    rev = train_official.reverse_relation_facts(recs)
    root_to_tgt, tgt_to_root = _chain_influence(rev, vocab)
    assert root_to_tgt > 0.0 and tgt_to_root == 0.0


def test_indegree_tie_flags():
    def rec(rid, edges, o0, o1, y):
        facts = [{"type": "relation", "entity": s, "key": d, "value": 1, "op": "none"} for s, d in edges]
        facts += [{"type": "attribute", "entity": "e0", "key": "query_opt0", "value": 1, "op": o0},
                  {"type": "attribute", "entity": "e0", "key": "query_opt1", "value": 1, "op": o1}]
        return {"id": rid, "input_facts": facts, "ground_truth": y, "meta": {"bidirectional": False}}
    recs = [rec("a", [("e0", "e1"), ("e2", "e3")], "e1", "e3", 0),            # tied 1-1
            rec("b", [("e0", "e1"), ("e2", "e3"), ("e4", "e3")], "e1", "e3", 0)]  # 1 vs 2
    info = train_official.indegree_info(recs)
    assert info["a"]["tied"] and not info["b"]["tied"] and info["b"]["shortcut_pred"] == 0
    m = train_official.indegree_subset_metrics(["a", "b"], [1, 0], [0, 0], info)
    assert m == {"n_tied": 1, "acc_tied": 0.0, "n_untied": 1, "acc_untied": 1.0}
    with pytest.raises(ValueError):
        train_official.indegree_info([{**recs[0], "meta": {"bidirectional": True}}])


# ---------------------------------------------------------------------------
# Test-split guard and run dir
# ---------------------------------------------------------------------------

def test_test_split_refused_without_flag(data, tmp_path):
    recs, vocab = data
    with pytest.raises(train_official.TestSplitAccessError):
        train_official.require_test_access(False, "test")
    train_official.require_test_access(False, "valid")
    train_official.require_test_access(True, "test")

    called = []

    def fake_eval(model, records, vocab, **kw):
        called.append(kw)
        return {"accuracy": 1.0}

    cfg = small_cfg()
    from dataclasses import asdict
    model = train_official.build_model(cfg, vocab)
    path = tmp_path / "best.pt"
    train_official.save_best(path, model, {"seed": 0, "model": asdict(cfg.model),
                                           "external": asdict(cfg.external)}, 0, {}, 0)
    with pytest.raises(train_official.TestSplitAccessError):
        train_official.final_test_eval(False, path, vocab, recs, fake_eval)
    assert called == []
    train_official.final_test_eval(True, path, vocab, recs, fake_eval)
    assert called and called[0]["allow_test"] is True and called[0]["split_name"] == "test"


def test_smoke_and_final_test_are_exclusive():
    with pytest.raises(SystemExit):
        train_official.main(["--smoke", "--final-test"])


def test_run_dir_never_reused(tmp_path):
    d = train_official.make_run_dir(tmp_path, "r")
    assert d.exists()
    with pytest.raises(FileExistsError):
        d.mkdir(parents=True, exist_ok=False)


def test_set_reasoning_steps_roundtrip():
    import scripts.train_official as tro
    from src.data.prosqa_official import build_official_vocab
    cfg, _, _ = tro.resolve_config(tro.DEFAULT_CONFIG, {})
    model = tro.build_model(cfg, build_official_vocab([], num_slots=cfg.model.latent_slots))
    base = model.config.reasoning_steps
    tro.set_reasoning_steps(model, 3)
    assert model.config.reasoning_steps == 3 and model.workspace.config.reasoning_steps == 3
    tro.set_reasoning_steps(model, base)
    assert model.workspace.config.reasoning_steps == base
