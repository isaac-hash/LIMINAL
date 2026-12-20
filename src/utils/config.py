from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import random
import numpy as np
import torch
import yaml


@dataclass(frozen=True)
class ModelConfig:
    type: str = "graph"
    latent_slots: int = 8
    latent_dim: int = 32
    edge_dim: int = 1
    msg_hidden_dim: int = 64
    update_hidden_dim: int = 64
    num_msg_layers: int = 1
    reasoning_steps: int = 4
    max_reasoning_steps: int = 16
    decoder_hidden_dim: int = 64
    num_classes: int = 2
    # --- Encoder structure (Phase 9 diagnostics) -------------------------
    # "positional": fact i is pooled into slot (i mod N)  [original behaviour]
    # "entity":     fact is pooled into slot (entity_id mod N)
    # "key":        fact is pooled into slot (key_id mod N)
    # Identity-based routing keeps the same concept in the same slot across
    # every example, so slots stop converging to the global fact centroid.
    encoder_routing: str = "entity"
    # Build the initial edge tensor E_0 directly from the input's relation
    # facts (src_slot -> dst_slot) instead of using a learned edge prior.
    relation_edges: bool | None = None
    # "invariant": permutation-invariant activity-weighted mean over slots
    #              (original behaviour; discards slot identity at readout).
    # "flatten":   concatenate the final slot states, preserving slot identity.
    #              Required for concept-indexed slots to be usable by the
    #              decoder: a permutation-invariant mean cannot tell "slot c4 is
    #              active" from "slot c5 is active".
    readout_mode: str = "invariant"
    # Scale every message by a learned gate on the edge-strength channel so
    # only asserted src -> dst relations propagate (edge-conditioned aggregation).
    edge_gating: bool = False
    # Read out the slots named by the query (root, option A, option B) instead of
    # pooling all slots.  Multi-hop questions are about three *specific* concepts,
    # so the readout must be able to name them.  Requires encoder_routing
    # != "positional" for slot identity to mean anything.
    query_readout: bool = False
    # Stage 4c (algorithm-aligned message passing). Defaults reproduce Stage 3.
    # "sum": sum of incoming messages (original). "max": element-wise max over
    # the senders that have an asserted edge (0 when there is none) -- matches
    # the OR-over-paths structure of reachability.
    aggregation: str = "sum"
    # Add a learned projection of the initial slot state V_0 to every step's
    # aggregated message, so the input stays visible however many steps run.
    input_injection: bool = False
    # Stage 4e: a linear head on every step's slot states predicts whether that
    # slot is reachable from the query root within t steps (labels derived from
    # the input relation facts). Trained via official.reach_weight; unused at
    # inference. Ties the propagation rate to one hop per step.
    reach_probe: bool = False
    # Confidence-edges experiment (exp/confidence-edges). "count" (default) builds
    # E_0 as the number of asserted i->j relation facts (unchanged behaviour).
    # "confidence" reads each relation fact's `value` as a confidence in percent
    # (1-99) and combines repeated mentions of the same edge by noisy-OR:
    # E_0[i, j] = 1 - prod_k (1 - c_k), in [0, 1). The encoder then scales all
    # fact values by 0.01 so the percent values reach it in [0, 1].
    relation_edge_value: str = "count"
    # Stage 5 baselines (src/models/baselines.py). "liminal" = the original
    # LatentWorkspace; "gin" / "gat" / "slot_transformer" replace only the processor.
    processor: str = "liminal"
    processor_tied: bool = True      # one layer reused for reasoning_steps steps
    processor_layers: int = 8        # used when processor_tied is False
    processor_width: int = 0         # hidden width; 0 = unset (required for baselines)
    processor_heads: int = 4         # GAT / transformer heads


@dataclass(frozen=True)
class ActivityConfig:
    enabled: bool = False
    gate_hidden_dim: int = 32
    sparsity_lambda: float = 0.01
    entropy_lambda: float = 0.001


@dataclass(frozen=True)
class ResolutionConfig:
    enabled: bool = False
    halt_hidden_dim: int = 32        # Hidden width of the halt gate MLP
    halt_threshold: float = 1.0     # ACT halts when cumulative H_t >= this
    ponder_lambda: float = 0.01     # λ_ponder weight on mean n_steps cost
    max_reasoning_steps: int = 16   # Hard cap on adaptive loop (overrides model.max_reasoning_steps)


@dataclass(frozen=True)
class ExternalConfig:
    enabled: bool = False
    num_slots: int = 16                       # M <= 32 external record capacity
    record_dim: int = 32                      # d_ext payload dimension (default = latent_dim)
    num_types: int = 7                        # EMPTY, ENTITY, ATTRIBUTE, RELATION, OPERATION, CONSTRAINT, STATUS
    write_top_k: int = 2                      # Top-K latent slots written per reasoning step (used when learned_gate=False)
    write_dedup: bool = True                  # Skip re-writing a slot that already wrote in this forward pass
    read_heads: int = 2                       # Attention heads in read controller
    read_gate: bool = True                    # Per-slot gated injection: V' = V + gate * R
    edge_adaptation: bool = True             # Dynamic e_ij' = MLP(v_i, v_j, e_ij)
    edge_hidden_dim: int = 32                # Hidden width of edge adaptation MLP
    detach_workspace_between_turns: bool = True  # Detach W between sequence turns (mirrors PersistenceConfig)
    # Phase 7: learned write gate (Gumbel-softmax)
    learned_gate: bool = False               # If True, use LearnedWriteController instead of top-K heuristic
    gumbel_tau_start: float = 1.0            # Initial Gumbel temperature (high = soft/uniform)
    gumbel_tau_end: float = 0.1             # Final Gumbel temperature (low = near-discrete)
    gumbel_anneal_epochs: int = 30          # Epochs over which tau is annealed from start to end
    write_sparsity_lambda: float = 0.0      # L1 coefficient on write gate to encourage selectivity (0.0 for Approach C)
    write_gate_bias_init: float = 0.0       # Initial bias of write gate MLP (0.0 = neutral, -1.0 = conservative)
    write_sparsity_warmup_epochs: int = 5   # Epochs with lambda_write = 0 before sparsity penalty kicks in
    # Approach C: Anchored Write Gate & Probe configuration
    write_rate_target: float = 0.20          # Target active write rate per slot (r_target = 0.20)
    write_rate_weight: float = 1.0           # Weight lambda_rate for target rate penalty (g_bar - r_target)^2
    write_entropy_weight: float = 0.05       # Weight lambda_entropy for binary entropy penalty (0.05 for 20% discrete separation)
    write_probe_weight: float = 0.1          # Weight lambda_probe for auxiliary workspace prediction probe



@dataclass(frozen=True)
class PersistenceConfig:
    enabled: bool = False
    gate_hidden_dim: int = 32       # Hidden width of per-slot persistence gate MLP
    detach_between_turns: bool = True   # Detach V_prior gradient between turns (no BPTT)
    init_bias: float = -2.0         # Initial bias of persistence gate MLP


@dataclass(frozen=True)
class DataConfig:
    task_family: str = "affordability"  # single family, "mixed", or "affordability_sequence"
    # Mixed-family mode: list of families to interleave (used when task_family="mixed")
    mixed_families: tuple[str, ...] = ("affordability", "multi_step")
    num_train: int = 8000
    num_val: int = 1000
    num_test: int = 1000
    max_entities: int = 4
    max_operations: int = 2
    distractor_ratio: float = 0.0
    seed: int = 42
    # Sequence mode (task_family="affordability_sequence")
    sequence_turns: int = 3         # number of related turns per sequence
    ops_per_turn: int = 1           # operations added to the chain each turn
    incremental_turns: bool = False # if True, turn t>0 contains ONLY new ops (requires persistence)


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 50
    batch_size: int = 16
    lr: float = 1.0e-3
    weight_decay: float = 1.0e-5
    grad_clip: float = 1.0
    scheduler: str = "cosine"
    log_every: int = 10
    eval_every: int = 1
    checkpoint_dir: str = "results/default"


@dataclass(frozen=True)
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    activity: ActivityConfig = field(default_factory=ActivityConfig)
    resolution: ResolutionConfig = field(default_factory=ResolutionConfig)
    external: ExternalConfig = field(default_factory=ExternalConfig)
    persistence: PersistenceConfig = field(default_factory=PersistenceConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    seed: int = 42


def _deep_update(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Recursively update nested dictionaries."""
    result = dict(base)
    for key, value in overrides.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_update(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> Config:
    """Load YAML config file, apply optional dictionary overrides, and return a frozen Config.
    
    Args:
        path: Path to the YAML configuration file.
        overrides: Optional dictionary of overrides to overlay.
        
    Returns:
        Config: Immutable configuration object.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found at: {path}")

    with open(path, "r", encoding="utf-8") as f:
        raw_dict = yaml.safe_load(f) or {}

    if overrides:
        raw_dict = _deep_update(raw_dict, overrides)

    model_data = raw_dict.get("model", {})
    activity_data = raw_dict.get("activity", {})
    resolution_data = raw_dict.get("resolution", {})
    external_data = raw_dict.get("external", {})
    persistence_data = raw_dict.get("persistence", {})
    data_data = raw_dict.get("data", {})
    training_data = raw_dict.get("training", {})
    seed = raw_dict.get("seed", 42)

    # Convert mixed_families list→tuple if loaded from YAML (YAML gives lists)
    if "mixed_families" in data_data and isinstance(data_data["mixed_families"], list):
        data_data["mixed_families"] = tuple(data_data["mixed_families"])

    return Config(
        model=ModelConfig(**model_data),
        activity=ActivityConfig(**activity_data),
        resolution=ResolutionConfig(**resolution_data),
        external=ExternalConfig(**external_data),
        persistence=PersistenceConfig(**persistence_data),
        data=DataConfig(**data_data),
        training=TrainingConfig(**training_data),
        seed=seed,
    )


def set_seed(seed: int) -> None:
    """Set random seed across standard library, NumPy, and PyTorch for deterministic replay."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
