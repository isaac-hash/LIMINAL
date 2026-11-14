"""Frozen LIMINAL checkpoints: fixed reference models that are never trained again.

A frozen model lives in ``models/frozen/<name>/`` with a ``MANIFEST.json`` that
records the SHA-256 of every file. :func:`load_frozen`

* refuses to load if any file is missing or its hash differs;
* returns the model in eval mode with ``requires_grad=False`` on every parameter;
* makes ``model.train()`` raise, so the model cannot be put back into training.

Slot count and step count can still be changed at load time (the message
passing is weight-tied and slot-equivariant; see ``src/evaluation/ood.py``),
because that changes nothing in the stored weights.
"""
from __future__ import annotations

import hashlib
import json
import types
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
FROZEN_ROOT = REPO / "models" / "frozen"


class FrozenModelError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen(name: str, root: Path = FROZEN_ROOT) -> dict:
    """Check every file listed in the manifest; return the manifest."""
    d = Path(root) / name
    man_path = d / "MANIFEST.json"
    if not man_path.exists():
        raise FrozenModelError(f"{man_path} not found")
    man = json.loads(man_path.read_text(encoding="utf-8"))
    for fname, expected in man["files"].items():
        p = d / fname
        if not p.exists():
            raise FrozenModelError(f"frozen file missing: {p}")
        got = sha256_file(p)
        if got != expected:
            raise FrozenModelError(f"hash mismatch for {p}: {got} != {expected}")
    return man


def _no_train(self, mode: bool = True):
    if mode:
        raise FrozenModelError("this is a frozen model; train() is disabled")
    return torch.nn.Module.train(self, False)


def load_frozen(name: str, num_slots: int | None = None, reasoning_steps: int | None = None,
                root: Path = FROZEN_ROOT):
    """Load a verified frozen model. Returns ``(model, vocab, manifest)``."""
    from src.evaluation.ood import load_for_ood

    man = verify_frozen(name, root)
    d = Path(root) / name
    vocab = torch.load(d / "vocab.pt", weights_only=False)
    model, vocab = load_for_ood(d / "model.pt", vocab, num_slots=num_slots,
                                reasoning_steps=reasoning_steps)
    model.requires_grad_(False)
    model.eval()
    model.train = types.MethodType(_no_train, model)
    model.frozen_name = name
    return model, vocab, man
