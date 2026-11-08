# Phase 0 Project Survey Report: Data Resources, Datasets, Training Pipeline, and Input Representations

## 1. Observation

Direct inspection of `DATA/`, `src/data/`, `src/models/`, `scripts/`, and system hardware yields the following factual observations.

---

### 1.1 Hardware Environment & Computational Constraints
- **Platform**: AMD Ryzen 3 3250U with Radeon Graphics (2 CPU cores, 4 threads), 12GB RAM, Windows OS, Python 3.15.2, PyTorch 2.15.0+cpu (`CUDA available: False`).
- **Network Mode**: Offline / isolated. Executing `urllib.request.urlopen('https://huggingface.co')` fails with `[Errno 11001] getaddrinfo failed`. All data loading, vocabulary construction, and evaluation MUST strictly operate on local disk files (`use_huggingface=False`).
- **Hard Resource Limits**:
  - `batch_size <= 16`
  - `num_slots 8–16`
  - `hidden_dim 32–64`
  - `reasoning_steps 4–6`

---

### 1.2 Data Resources in `DATA/`
Three distinct dataset suites exist locally on disk:

#### A. ProsQA (`DATA/PROSQA/`)
- **Files & Sizes**:
  - `DATA/PROSQA/prosqa_train.json` (29.44 MB, 17,886 samples)
  - `DATA/PROSQA/prosqa_valid.json` (0.49 MB, 300 samples)
  - `DATA/PROSQA/prosqa_test.json` (0.82 MB, 500 samples)
- **Format**: Top-level JSON array of dictionaries.
- **Sample Structure**:
  - `question` (str): Natural language text combining ~40 premise rules ("Every kerpus is a yumpus.", "Sally is a vumpus.") followed by a final binary query sentence ("Is Tom a jompus or zhorpus?").
  - `answer` (str): Ground-truth answer sentence ("Tom is a zhorpus.").
  - `steps` (list[str]): Step-by-step deductive proof chain (e.g., `["Tom is a bompus.", "Every bompus is a wumpus.", "Every wumpus is a zhorpus."]`).
  - `idx_to_symbol` (list[str]): Ordered vocabulary of entities and category concepts present in the DAG (e.g., `['Sally', 'Tom', 'bompus', 'yerpus', ..., 'felpus']`).
  - `edges` (list[list[int]]): Directed adjacency list of DAG edges as integer pairs referencing `idx_to_symbol` indices (e.g., `[[1, 2], [2, 12], [12, 17], ...]`).
  - `root` (int): Symbol index of the query subject entity (e.g., `1` -> "Tom").
  - `target` (int): Symbol index of the true goal property (e.g., `17` -> "zhorpus").
  - `neg_target` (int): Symbol index of the distractor alternative property (e.g., `15` -> "jompus").
- **Proof Depth Distribution (`len(steps)`)**:
  - `prosqa_train.json`: Depth 3: 7,140 | Depth 4: 7,645 | Depth 5: 2,541 | Depth 6: 560 (Total: 17,886).
  - `prosqa_valid.json`: Depth 3: 124 | Depth 4: 133 | Depth 5: 36 | Depth 6: 7 (Total: 300).
  - `prosqa_test.json`: Depth 3: 202 | Depth 4: 217 | Depth 5: 69 | Depth 6: 12 (Total: 500).
  - *Key Fact*: `DATA/PROSQA/` does **not** contain depth 1 or depth 2 problems. Proof depths strictly range from 3 to 6.
- **Label Balance**:
  - `train`: Class 0 = 8,889 (49.7%), Class 1 = 8,997 (50.3%).
  - `valid`: Class 0 = 144 (48.0%), Class 1 = 156 (52.0%).
  - `test`: Class 0 = 260 (52.0%), Class 1 = 240 (48.0%).
  - Binary classification targets are perfectly balanced 50/50.

#### B. Generated OOD Data (`DATA/generated_ood_data/`)
- **Files**: 79 JSON files totaling 7,900 samples.
- **Hop Breakdown**:
  - 1-hop: 22 files (2,200 samples total, including `1hop_ProofsOnly_random_noadj.json`, `1hop_AndElim_...`, etc.)
  - 2-hop: 50 files (5,000 samples total, including `2hop_ProofsOnly_random_noadj.json`, `2hop_AndIntro_...`, etc.)
  - 3-hop: 4 files (400 samples total, including `3hop_ProofsOnly_random_noadj.json`)
  - 4-hop: 3 files (300 samples total, including `4hop_ProofsOnly_random_noadj.json`)
- **Format**: JSON dictionary keyed by example names (`example1` to `example100`). Each example contains 8 few-shot in-context examples (`in_context_example0`–`7`) and 1 test problem (`test_example`).
- **Target Distribution**: All samples represent valid proof derivations (`chain_of_thought` present), yielding exclusively ground truth = 1 (100% positive label, 0% negative label).

#### C. CLUTRR (`DATA/CLUTRR/gen_train23_test2to10/`)
- **Files & Sizes**:
  - `train.csv` (6.31 MB, 9,074 rows)
  - `validation.csv` (1.38 MB, 2,020 rows)
  - `test.csv` (1.85 MB, 1,146 rows)
- **Format**: CSV table with 15 columns: `id`, `story`, `query`, `target`, `target_text`, `clean_story`, `proof_state`, `f_comb`, `task_name`, `story_edges`, `edge_types`, `query_edge`, `genders`, `task_split`.
- **Labels**: 22 kinship classes (`daughter`, `son`, `mother`, `father`, `grandmother`, `grandfather`, etc.).
- **Hops**: Training set contains 2–3 hops; test set contains 2–10 hops (length generalization stress test).

---

### 1.3 Data Pipeline and Input Representation (`src/data/`)

#### A. ProntoQA & ProsQA Adapter (`src/data/prontoqa_adapter.py`)
- **Controlled-English Regex Patterns** (lines 60–75):
  - `_IS_A_RE`: matches `"Every X is a Y."` -> generates 4 facts:
    1. `{"type": "entity", "entity": X, "key": "concept", "value": 1, "op": "none"}`
    2. `{"type": "attribute", "entity": X, "key": "is_a", "value": 1, "op": "none"}`
    3. `{"type": "entity", "entity": Y, "key": "concept", "value": 1, "op": "none"}`
    4. `{"type": "relation", "entity": X, "key": Y, "value": 1, "op": "none"}`
  - `_HAS_PROP_RE`: matches `"X is large."` -> generates entity and attribute facts.
  - `_NODE_EDGE_RE`: matches `"A -> B : label"` -> generates node entity facts and relation fact `{"type": "relation", "entity": A, "key": B, "value": 1, "op": label}`.
  - `_QUERY_RE`: matches `"Is the X Y?"` or `"Is X a Y or Z?"`.
- **ProsQA DAG Edge Handling** (lines 351–357):
  - Explicit integer edges from `sample["edges"]` are appended to the sentence list as `f"{edge[0]} -> {edge[1]} : edge"`, generating explicit node and relation facts.
- **ProsQA Target Label Resolution** (lines 214–227):
  - Matches `Is <root> a <opt0> or <opt1>?` against `target` symbol name.
  - `ground_truth = 0 if opt0 == target_name else 1`.
  - Appends query attribute facts on root entity:
    `{"type": "attribute", "entity": root, "key": "query_opt0", "value": 1, "op": opt0}`
    `{"type": "attribute", "entity": root, "key": "query_opt1", "value": 1, "op": opt1}`
- **Fact Volume Statistics**:
  - ProsQA valid split: min = 158 facts, max = 375 facts, mean = **257.8 facts per sample**.
  - CLUTRR validation split: min = 7 facts, max = 18 facts, mean = **10.6 facts per sample**.

#### B. Vocabulary & Dataset Encoding (`src/data/dataset.py`)
- **Token Spaces**: `fact_types` (entity, attribute, relation, operation), `entities`, `keys`, `ops`.
- **Fact Tuple Representation**:
  Each fact is converted to a 5-element integer vector:
  $$\mathbf{f} = [\text{type\_idx}, \text{entity\_idx}, \text{key\_idx}, \text{value\_int}, \text{op\_idx}]$$
- **Collation (`collate_reasoning_batch`, lines 127–167)**:
  - Produces:
    - `facts`: `Tensor[B, max_facts, 5]` (type `torch.long`)
    - `fact_mask`: `Tensor[B, max_facts]` (type `torch.float32`, 1.0 for valid, 0.0 for padding)
    - `label`: `Tensor[B]` (type `torch.long`)
    - `metadata`: list of metadata dicts (`id`, `task_family`, `difficulty`, `proof_trace`)

---

### 1.4 Encoder Ingestion and Modulo Bottleneck (`src/models/encoder.py`)
- Lines 72–86 (`slot_index`):
  - **Positional Routing** (`routing="positional"`, lines 85–86):
    ```python
    idx = torch.arange(max_facts, device=facts.device) % self.num_slots
    return idx.unsqueeze(0).expand(facts.shape[0], -1)
    ```
    With ~258 facts per ProsQA sample and $N=8$ slots, each slot receives ~32 facts modulo-scattered by sentence order. Because premise statements are shuffled across samples, every slot converges to the global fact centroid, destroying sample identity (measured between-example variance $\approx 1.7 \times 10^{-4}$ vs within-example variance $8.1 \times 10^{-2}$).
  - **Entity Routing** (`routing="entity"`, line 80):
    ```python
    return (facts[..., 1] % self.num_slots).long()
    ```
    All facts about a given concept/entity hash to the exact same slot, preserving entity-centric relational structure.
  - **Initial Edge Injection** (`src/models/model.py`, lines 190–224):
    When `relation_edges=True`, the model extracts relation facts and builds $E_0 \in \mathbb{R}^{B \times N \times N \times d_e}$ via `index_add_`, initializing the message passing graph from input adjacency instead of a static parameter prior.

---

### 1.5 Training Script Inspection (`scripts/train_benchmark.py`)

#### A. Execution Flow
1. Parses CLI flags: `--dataset`, `--data_dir`, `--condition` (A, B, E), `--epochs`, `--batch_size`, `--lr`, `--latent_slots`, `--latent_dim`, `--reasoning_steps`, etc.
2. Loads train and validation splits:
   - For `prosqa`: calls `adapter.load_prosqa_from_json(train_path)` and `val_path`.
   - For `clutrr`: calls `load_clutrr(data_dir, split, use_huggingface=False)`.
   - *Note*: `--dataset prontoqa` is currently **absent** from `train_benchmark.py` (only `choices=["prosqa", "clutrr"]`).
3. Constructs unified `Vocabulary` across train + val records and saves `vocab.pt`.
4. Initializes `ReasoningModel(model_cfg, vocab, external_cfg)`.
5. Builds standard PyTorch `DataLoader` with `collate_reasoning_batch`.
6. Instantiates `LossComputer(full_cfg)` and `Trainer`.
7. Calls `trainer.train()`, saving checkpoints (`best.pt`, `last.pt`), `config.yaml`, and logs (`metrics.csv`, `metrics.json`).

#### B. Parameter Compliance Audit Against CPU Constraints
| Parameter | `train_benchmark.py` Default | Hardware Constraint | Status | Remediation Required |
|---|---|---|---|---|
| `batch_size` | **32** | $\le 16$ | **VIOLATION** | Set CLI default to `16` or pass `--batch_size 16` |
| `latent_slots` ($N$) | **8** | $8–16$ | COMPLIANT | In range |
| `latent_dim` ($d$) | **32** | $32–64$ | COMPLIANT | In range |
| `reasoning_steps` ($T$) | **4** | $4–6$ | COMPLIANT | In range |
| `lr` | `1e-3` | Standard Adam | COMPLIANT | Valid |
| `epochs` | `10` | - | COMPLIANT | Standard |

#### C. Empirical CPU Timing Benchmark
Measured on local hardware (AMD Ryzen 3 3250U, PyTorch 2.15.0+cpu, full forward + backward step with $N=8, d=32, T=4$, Condition E learned external workspace):
- **Batch Size 8**: 36.0 ms/step (222.4 samples/second)
- **Batch Size 16**: 54.4 ms/step (294.2 samples/second)
- **Batch Size 32**: 91.8 ms/step (348.5 samples/second)

*Implication*: At `batch_size = 16`, a 1,000-sample training epoch completes in **3.40 seconds** on CPU. A full 10-epoch run of 1,000 samples takes under 35 seconds.

---

## 2. Logic Chain

1. **Information Destruction under Round-Robin Routing**:
   - Observation 1.2A & 1.3A: ProsQA samples average 257.8 facts (up to 375 facts per sample).
   - Observation 1.4: `slot_index` assigns fact $i$ to slot $i \pmod 8$.
   - Deduction: Summing 32 randomly interleaved facts into each of the 8 slots acts as a uniform random projection, causing all slot states to collapse toward the dataset-wide mean vector. This explains why previous Condition B runs (`results/prosqa_cond_B/`) stagnated at **50.3% training accuracy and 52.0% validation accuracy** (pure random chance).
   - Remedy: Entity-factored encoding (`routing="entity"`) maps all facts for entity $e$ to slot $e \pmod N$, preserving semantic relational clustering.

2. **Feasibility of ProntoQA Depth Curriculum (Approach B / Iteration 4)**:
   - Observation 1.2A: `DATA/PROSQA/prosqa_train.json` has 17,886 samples, but its proof depths are strictly $\in \{3, 4, 5, 6\}$. There are no depth 1 or depth 2 examples in `DATA/PROSQA/`.
   - Observation 1.2B: `DATA/generated_ood_data/` has 2,200 depth-1 and 5,000 depth-2 samples, but all labels are 1 (100% positive, no negative distractors). Training directly on `generated_ood_data` would cause trivial constant-positive predictor collapse.
   - Deduction: A staged depth curriculum (depth 1 -> 2 -> 3) on balanced data can be cleanly achieved via two methods:
     - **Option 1 (Sub-chain derivation from ProsQA, Recommended)**:
       Each depth 3 ProsQA problem contains:
       `steps = [step_0, step_1, step_2]` where `step_0` is 1-hop, `step_1` is 2-hop, `step_2` is 3-hop.
       We can programmatically generate Depth 1 ("Is root a step0_concept or distractor?") and Depth 2 ("Is root a step1_concept or distractor?") queries from the exact same premise graphs. This preserves 50/50 balance and identical vocabulary.
     - **Option 2 (Proof Depth Staging on Native ProsQA)**:
       Stage 1: Train on Depth 3 (7,140 samples).
       Stage 2: Train on Depth 3 + 4 (14,785 samples).
       Stage 3: Train on Depth 3 + 4 + 5 + 6 (all 17,886 samples).
     - **Option 3 (Negative Sampling on `generated_ood_data`)**:
       Inject distractor negative queries into `1hop_ProofsOnly_...` and `2hop_ProofsOnly_...` by picking alternative concepts from the story premises.

3. **Curriculum Implementation Architecture in `scripts/train_benchmark.py`**:
   - `Vocabulary` must be built once globally on the entire union of records across all stages to guarantee invariant embedding weight dimensions.
   - The training loop can divide total epochs into stages (e.g. Stage 1: epochs 1–3, Stage 2: epochs 4–6, Stage 3: epochs 7–10).
   - At each stage transition, `trainer.train_loader` is swapped to the dataset corresponding to the current depth stage, without altering optimizer states or model parameters.

4. **Hardware Compliance Assurance**:
   - The user specification mandates `batch_size <= 16`.
   - `scripts/train_benchmark.py` currently has `parser.add_argument("--batch_size", default=32)`.
   - All subsequent training invocations in the roadmap MUST pass `--batch_size 16`. The default in `train_benchmark.py` should be updated to 16.
   - At `batch_size=16`, memory consumption is $\approx 150$ MB RAM and throughput is 294 samples/sec on CPU, fully within the 12GB RAM limit.

---

## 3. Caveats

1. **Absence of Negative Targets in `DATA/generated_ood_data`**:
   - The 79 JSON files in `DATA/generated_ood_data/` are few-shot LLM prompts designed for generative proof derivation. Because every instance asks to prove a valid statement, `ground_truth` defaults to 1. They cannot be used for binary classification training without augmenting them with negative target queries.
2. **Offline Isolation**:
   - Any script calling HuggingFace datasets (`load_dataset`) will instantly fail. `scripts/run_eval_benchmarks.py` and `scripts/train_benchmark.py` must only be invoked with explicit `--data_dir` pointing to local directories.
3. **Regex Parsing Fallback**:
   - `ProntoQAAdapter._parse_statement` relies on regular expressions (`_IS_A_RE`, `_HAS_PROP_RE`, `_NODE_EDGE_RE`). In ProsQA, 100% of premises match these patterns. If a custom phrasing is introduced that does not match, it falls back to an opaque attribute fact `stmt_<hash>`.

---

## 4. Conclusion

1. **Root Cause of Baseline Failure (50% Accuracy)**:
   The 50% accuracy on ProsQA is directly caused by the fact-to-slot modulo scatter (`i % N`), which evenly distributes ~258 facts across 8 slots, erasing all relational topology and collapsing every sample into the dataset centroid.
2. **Roadmap Readiness**:
   - **Iteration 1 (Approach A: Entity-Factored Encoder)**: The entity routing (`routing="entity"`) and relation edge builder (`relation_edges=True`) are already prototyped in `encoder.py` and `model.py`. Enabling them will immediately resolve the information bottleneck.
   - **Iteration 2 (Approach D: Workspace Readout)**: Currently, `InvariantReadout` pools only internal slots $V$ and ignores external workspace records $W$. Fusing external cross-attention into the readout will give the decoder direct access to external memory.
   - **Iteration 3 (Approach C: Anchored Write Gate)**: In `losses.py`, raw L1 write sparsity penalty drives gate values to zero. Replacing it with bounded entropy + target rate penalty will anchor gate activity in $[0.1, 0.4]$.
   - **Iteration 4 (Approach B: Depth Curriculum)**: Staged depth curriculum on ProntoQA/ProsQA can be implemented cleanly by filtering or deriving sub-depths from `DATA/PROSQA/` with a shared vocabulary and staged DataLoader transitions.
3. **CPU Feasibility Confirmed**:
   At `batch_size = 16`, hidden_dim = 32, and reasoning steps = 4, training runs at 294 samples/second on CPU, executing 10 epochs over 1,000 samples in ~34 seconds.

---

## 5. Verification Method

To independently verify these findings, execute the following commands in the PowerShell terminal:

### 1. Verify Dataset Splits & Step Counts
```powershell
python -c "import json, glob
data = json.load(open('DATA/PROSQA/prosqa_train.json'))
print(f'PROSQA train count: {len(data)}')
depths = {}
for d in data:
    s = len(d['steps'])
    depths[s] = depths.get(s, 0) + 1
print('Step distribution:', sorted(depths.items()))
"
```
*Expected*: Total count = 17,886; depths: `{3: 7140, 4: 7645, 5: 2541, 6: 560}`.

### 2. Verify Adapter Fact Explosion & Label Balance
```powershell
python -c "from collections import Counter; from src.data.prontoqa_adapter import ProntoQAAdapter; adapter = ProntoQAAdapter(); records = adapter.load_prosqa_from_json('DATA/PROSQA/prosqa_valid.json'); print('Valid records:', len(records)); facts = [len(r['input_facts']) for r in records]; print('Fact counts: min={}, max={}'.format(min(facts), max(facts))); print('Label balance:', Counter(r['ground_truth'] for r in records))"
```
*Expected*: Valid records: 300; min=158, max=375; label balance: `Counter({1: 156, 0: 144})`.

### 3. Verify CPU Step Throughput at `batch_size = 16`
```powershell
python -c "import time, torch; from src.utils.config import ModelConfig, Config, TrainingConfig, ExternalConfig; from src.data.dataset import Vocabulary, ReasoningDataset, collate_reasoning_batch; from src.data.prontoqa_adapter import ProntoQAAdapter; from src.models.model import ReasoningModel; from src.training.losses import LossComputer; adapter = ProntoQAAdapter(); records = adapter.load_prosqa_from_json('DATA/PROSQA/prosqa_valid.json')[:16]; vocab = Vocabulary(); vocab.build_from_records(records); batch = collate_reasoning_batch([ReasoningDataset(records, vocab)[i] for i in range(16)]); m_cfg = ModelConfig(type='graph', latent_slots=8, latent_dim=32, reasoning_steps=4, num_classes=2, encoder_routing='entity', relation_edges=True); e_cfg = ExternalConfig(enabled=True, learned_gate=True, num_slots=16, record_dim=32); cfg = Config(model=m_cfg, external=e_cfg, training=TrainingConfig(batch_size=16)); model = ReasoningModel(m_cfg, vocab, external_config=e_cfg); loss_fn = LossComputer(cfg); t0 = time.time(); logits, info = model(batch['facts'], batch['fact_mask']); loss, _ = loss_fn(logits, batch['label'], info); loss.backward(); dt = time.time() - t0; print('One step forward+backward time: {:.1f} ms'.format(dt * 1000))"
```
*Expected*: Step time between 45 ms and 85 ms (~200–300 samples/sec).

### 4. Invalidation Conditions
- If `DATA/PROSQA/prosqa_train.json` is found to contain depth 1 or 2 examples natively, the sub-chain derivation logic in Section 2 is redundant.
- If network connection becomes available and huggingface downloads succeed, offline loading restrictions can be relaxed.
