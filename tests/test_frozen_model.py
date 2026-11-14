"""Frozen reference model: integrity, immutability, and equivalence to its source run."""
import shutil
from pathlib import Path

import pytest
import torch

from src.models.frozen import FROZEN_ROOT, FrozenModelError, load_frozen, verify_frozen

NAME = "liminal-4e-reach-s1"
REPO = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (FROZEN_ROOT / NAME / "MANIFEST.json").exists(),
                                reason="frozen model not present")


def test_hashes_verify():
    man = verify_frozen(NAME)
    assert man["status"].startswith("FROZEN")
    assert set(man["files"]) >= {"model.pt", "vocab.pt", "config_resolved.yaml"}


def test_parameters_frozen_and_train_disabled():
    model, _, _ = load_frozen(NAME)
    assert not model.training
    assert all(not p.requires_grad for p in model.parameters())
    with pytest.raises(FrozenModelError):
        model.train()
    model.eval()  # still allowed


def test_tampered_copy_is_rejected(tmp_path):
    dst = tmp_path / NAME
    shutil.copytree(FROZEN_ROOT / NAME, dst)
    p = dst / "model.pt"
    p.chmod(0o644)
    p.write_bytes(p.read_bytes() + b"\0")
    with pytest.raises(FrozenModelError, match="hash mismatch"):
        load_frozen(NAME, root=tmp_path)


def test_matches_source_checkpoint_on_valid():
    from scripts.train_official import load_model_from_checkpoint, make_loader, reverse_relation_facts
    from src.data.prosqa_official import load_prosqa_official
    from src.models.frozen import sha256_file
    model, vocab, man = load_frozen(NAME)
    src = REPO / man["source_run"] / "best.pt"
    if not src.exists():
        pytest.skip("source run not present")
    assert sha256_file(src) == man["source_checkpoint_sha256"]
    ref = load_model_from_checkpoint(src, vocab).eval()
    recs = reverse_relation_facts(load_prosqa_official(REPO / "DATA/PROSQA/prosqa_valid.json",
                                                      num_slots=32, seed=1, bidirectional=False))
    with torch.no_grad():
        for b in make_loader(recs, vocab, 100, False):
            a = model(b["facts"], b["fact_mask"])[0]
            r = ref(b["facts"], b["fact_mask"])[0]
            assert torch.equal(a, r)
            assert bool((a.argmax(1) == b["label"]).all())
