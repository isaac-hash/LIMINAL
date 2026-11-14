"""Out-of-distribution evaluation helpers for official-track checkpoints (Stage 4).

Two knobs can be changed at inference without retraining, because the latent
workspace re-uses the same message-passing weights at every step and is
equivariant in the number of slots:

* ``reasoning_steps`` -- run more (or fewer) message-passing steps;
* ``num_slots``       -- give the model more slots than it was trained with.

Growing the slot count needs embeddings for the new local names
``e{32}..e{N-1}``.  They are copied from ``e{k mod N_train}``: names are
assigned by a random permutation per example, so name embeddings carry no task
information, but two nodes of a large graph can then share an initial name
embedding.  This is reported as a limitation; the control
:func:`expanded_equivalence_check` measures the effect on in-distribution data.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import torch

from src.data.prosqa_official import build_official_vocab, local_name


def _table_pairs(new_vocab, old_vocab, attr: str, n_old: int) -> list[tuple[int, int]]:
    """(new_id, old_id) for every token of table ``attr``; new e-names map to e{k % n_old}."""
    new_t, old_t = getattr(new_vocab, attr), getattr(old_vocab, attr)
    pairs = []
    for tok, new_id in new_t.items():
        if tok in old_t:
            pairs.append((new_id, old_t[tok]))
        elif tok.startswith("e") and tok[1:].isdigit():
            pairs.append((new_id, old_t[local_name(int(tok[1:]) % n_old)]))
        else:
            raise KeyError(f"{attr}: token {tok!r} has no source embedding")
    return pairs


def load_for_ood(ckpt_path: str | Path, old_vocab, num_slots: int | None = None,
                 reasoning_steps: int | None = None):
    """Load a checkpoint, optionally with more slots and/or a different step count.

    Returns ``(model, vocab)``; ``vocab`` is the one to encode records with.
    """
    from scripts.train_official import build_model, config_from_dict

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_dict = copy.deepcopy(ckpt["config"])
    n_old = int(cfg_dict["model"]["latent_slots"])
    n_new = int(num_slots or n_old)
    if n_new < n_old:
        raise ValueError("num_slots can only grow")
    cfg_dict["model"]["latent_slots"] = n_new
    if reasoning_steps is not None:
        cfg_dict["model"]["reasoning_steps"] = int(reasoning_steps)
        cfg_dict["model"]["max_reasoning_steps"] = max(
            int(reasoning_steps), int(cfg_dict["model"].get("max_reasoning_steps", 0)))
    cfg = config_from_dict(cfg_dict)

    vocab = old_vocab if n_new == n_old else build_official_vocab([], num_slots=n_new)
    model = build_model(cfg, vocab)
    sd = dict(ckpt["model_state_dict"])

    if n_new != n_old:
        for attr, name in (("entities", "encoder.entity_embed.weight"),
                           ("keys", "encoder.key_embed.weight"),
                           ("ops", "encoder.op_embed.weight")):
            old_w = sd[name]
            new_w = model.state_dict()[name].clone()
            for new_id, old_id in _table_pairs(vocab, old_vocab, attr, n_old):
                new_w[new_id] = old_w[old_id]
            # the +2 padding rows beyond the vocab keep their old values where present
            extra = min(old_w.shape[0], new_w.shape[0]) - len(getattr(old_vocab, attr))
            if extra > 0:
                new_w[len(getattr(vocab, attr)):len(getattr(vocab, attr)) + extra] = \
                    old_w[len(getattr(old_vocab, attr)):len(getattr(old_vocab, attr)) + extra]
            sd[name] = new_w
        prior = "workspace.edge_prior"
        if prior in sd:  # unused when relation_edges=True (E_0 comes from the facts)
            sd[prior] = torch.zeros_like(model.state_dict()[prior])

    model.load_state_dict(sd, strict=True)
    model.eval()
    return model, vocab


@torch.no_grad()
def expanded_equivalence_check(ckpt_path, old_vocab, records_fn, num_slots: int,
                               atol: float = 1e-4) -> dict[str, Any]:
    """Slot-count equivariance control.

    ``records_fn(num_slots)`` must return records whose local names are drawn
    from ``e0..e{num_slots-1}``.  Compares predictions of the original model on
    N_train-slot records with the expanded model on the *same records* (names
    < N_train, so no shared embeddings).  Identical predictions show that adding
    empty slots changes nothing.
    """
    from scripts.train_official import make_loader

    base, v0 = load_for_ood(ckpt_path, old_vocab)
    big, v1 = load_for_ood(ckpt_path, old_vocab, num_slots=num_slots)
    recs = records_fn(None)
    l0 = torch.cat([base(b["facts"], b["fact_mask"])[0] for b in make_loader(recs, v0, 64, False)])
    l1 = torch.cat([big(b["facts"], b["fact_mask"])[0] for b in make_loader(recs, v1, 64, False)])
    return {
        "n": len(recs),
        "max_abs_logit_diff": float((l0 - l1).abs().max()),
        "pred_agreement": float((l0.argmax(1) == l1.argmax(1)).float().mean()),
        "within_atol": bool(torch.allclose(l0, l1, atol=atol)),
    }


@torch.no_grad()
def evaluate_confidence_halting(model, records, vocab, t_max: int, conf: float = 0.99,
                                batch_size: int = 64) -> dict[str, Any]:
    """Hop-agnostic inference: stop at the first step whose prediction is confident.

    Runs ``t_max`` steps once, decodes the query readout after *every* step, and
    for each example uses the prediction at the first step ``t`` where
    ``max softmax >= conf`` (or step ``t_max`` if none is). Uses no labels and
    no knowledge of the proof length. Requires ``query_readout=True``.

    Returns accuracy, mean / max halting step, and the fraction that never
    reached the confidence threshold.
    """
    from scripts.train_official import make_loader, set_reasoning_steps

    if not getattr(model, "query_readout", False):
        raise ValueError("confidence halting needs a query_readout model")
    set_reasoning_steps(model, t_max)
    model.eval()
    correct, halts, unconfident, n = 0, [], 0, 0
    for b in make_loader(records, vocab, batch_size, False):
        _, info = model(b["facts"], b["fact_mask"])
        probs = torch.stack([
            torch.softmax(model.decoder(model._query_readout_vector(V, b["facts"], b["fact_mask"])), -1)
            for V in info["V_at_step"]], dim=1)                       # [B, T, C]
        confident = probs.max(-1).values >= conf                     # [B, T]
        any_conf = confident.any(1)
        first = torch.where(any_conf, confident.float().argmax(1),
                            torch.full_like(any_conf, t_max - 1, dtype=torch.long))
        pred = probs[torch.arange(len(first)), first].argmax(-1)
        correct += int((pred == b["label"]).sum())
        halts += (first + 1).tolist()
        unconfident += int((~any_conf).sum())
        n += len(first)
    return {"n": n, "accuracy": correct / max(1, n), "mean_halt_step": sum(halts) / max(1, n),
            "max_halt_step": max(halts) if halts else None, "frac_never_confident": unconfident / max(1, n),
            "t_max": t_max, "conf": conf}
