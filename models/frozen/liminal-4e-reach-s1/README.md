# liminal-4e-reach-s1 (FROZEN)

Stage 4e LIMINAL model (max aggregation + per-step reachability probe), seed 1. Fixed reference model for knowledge-graph testing. **Do not train, fine-tune or overwrite it.** Text-encoder work uses the twin copy in `models/dev/liminal-text-encoder/`.

- Official ProsQA test: 500/500. Harder graphs: 1.000 whenever T ≥ hops (to 48 hops / 128 nodes).
- File hashes are in `MANIFEST.json`. The files are marked read-only on disk.

Load it only through the frozen loader, which checks every hash, sets `requires_grad=False` and disables `train()`:

```python
from src.models.frozen import load_frozen
model, vocab, manifest = load_frozen("liminal-4e-reach-s1", num_slots=64, reasoning_steps=64)
```

Inputs must follow `manifest["input_contract"]`: parsed relation facts with local names `e0..eN-1`, relation direction reversed, a query root and two options. Use T ≥ number of nodes when the proof length is unknown.
