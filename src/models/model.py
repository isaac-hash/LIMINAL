from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from src.utils.config import ModelConfig, ActivityConfig, ResolutionConfig, ExternalConfig
from src.data.dataset import Vocabulary
from src.models.encoder import Encoder
from src.models.latent_workspace import LatentWorkspace
from src.models.decoder import Decoder
from src.models.external_workspace import ExternalWorkspaceState


class ReasoningModel(nn.Module):
    """End-to-end reasoning model composing Encoder -> LatentWorkspace -> Decoder.

    Passes activity_config, resolution_config, and external_config through to
    LatentWorkspace so Phase 2–5 sub-modules are instantiated when enabled,
    without changing the external interface for Phase 1 callers.

    Phase 9 (structure) additions
    -----------------------------
    ``ModelConfig.encoder_routing``
        Selects how encoder facts are scattered into latent slots.  With
        identity routing (``entity``/``key``) the encoder also emits a slot
        occupancy mask which is passed to the workspace as the initial
        activity tensor ``A_0`` so that empty slots are excluded from message
        passing and from the permutation-invariant readout.

    ``ModelConfig.relation_edges``
        When True the initial edge tensor ``E_0`` is built directly from the
        example's ``relation`` facts (``src_slot -> dst_slot``) instead of
        using the learned ``edge_prior``.  Without this the message-passing
        layers never see the input graph: they only see a per-slot-pair learned
        prior, so relational composition has to be re-discovered from slot
        contents alone.
    """

    def __init__(
        self,
        config: ModelConfig,
        vocab: Vocabulary,
        activity_config: ActivityConfig | None = None,
        resolution_config: ResolutionConfig | None = None,
        external_config: ExternalConfig | None = None,
    ):
        super().__init__()
        self.config = config

        num_slots = 1 if config.type == "vector" else config.latent_slots

        self.encoder_routing = getattr(config, "encoder_routing", "entity")
        # Enable relation edges by default for graph models; vector models have no graph adjacency
        rel_edges_cfg = getattr(config, "relation_edges", None)
        if rel_edges_cfg is not None:
            self.relation_edges = bool(rel_edges_cfg)
        else:
            self.relation_edges = (config.type != "vector")
        self.readout_mode = getattr(config, "readout_mode", "invariant")
        if self.readout_mode not in ("invariant", "flatten"):
            raise ValueError(
                f"Unknown readout_mode '{self.readout_mode}'. "
                "Expected 'invariant' or 'flatten'."
            )
        self.query_readout = bool(getattr(config, "query_readout", False))
        if self.query_readout and self.encoder_routing == "positional":
            raise ValueError(
                "query_readout requires identity-based encoder_routing "
                "('entity' or 'key'); slot identity is meaningless under 'positional'."
            )
        # [h_root, h_opt0, h_opt1, h_root-h_opt0, h_root-h_opt1] -> 5 * latent_dim
        self.query_readout_dim = 5 * config.latent_dim
        # The slot mask is only meaningful when slot assignment is a stable
        # function of concept identity.
        self.use_slot_mask = self.encoder_routing != "positional"
        # Stage 4e: per-slot "reached from the root within t steps" probe.
        self.reach_probe = bool(getattr(config, "reach_probe", False))
        if self.reach_probe:
            if not self.query_readout:
                raise ValueError("reach_probe needs query_readout (to know the root slot)")
            self.reach_head = nn.Linear(config.latent_dim, 1)

        self.encoder = Encoder(
            type_vocab_size=len(vocab.fact_types) + 2,
            entity_vocab_size=len(vocab.entities) + 2,
            key_vocab_size=len(vocab.keys) + 2,
            op_vocab_size=len(vocab.ops) + 2,
            embed_dim=16,
            latent_dim=config.latent_dim,
            num_slots=num_slots,
            routing=self.encoder_routing,
        )

        processor = getattr(config, "processor", "liminal")
        if processor == "liminal":
            self.workspace = LatentWorkspace(
                config,
                activity_config=activity_config,
                resolution_config=resolution_config,
                external_config=external_config,
            )
        else:
            # Stage 5 baseline: replace only the processor (see src/models/baselines.py).
            from src.models.baselines import BaselineProcessor
            if config.type != "graph" or external_config is not None or resolution_config is not None:
                raise ValueError("baseline processors support graph models without external/resolution")
            # Confidence edges: GIN reads E_0 as a soft weight in [0, 1].
            soft = getattr(config, "relation_edge_value", "count") == "confidence" and processor == "gin"
            self.workspace = BaselineProcessor(config, soft_edges=soft)

        self.decoder = Decoder(
            latent_dim=config.latent_dim,
            hidden_dim=config.decoder_hidden_dim,
            num_classes=config.num_classes,
            input_dim=self._decoder_input_dim(num_slots),
        )

        # Backward-compatibility hook for legacy checkpoints (e.g. Iteration 1)
        # where readout was unparameterized InvariantReadout.
        def _compat_load_state_dict_hook(module, incompatible_keys):
            readout_keys = [k for k in incompatible_keys.missing_keys if k.startswith("workspace.readout.")]
            if hasattr(module.workspace, "readout"):
                total_readout_params = len(list(module.workspace.readout.parameters()))
                if total_readout_params > 0 and len(readout_keys) >= total_readout_params:
                    incompatible_keys.missing_keys[:] = [
                        k for k in incompatible_keys.missing_keys if not k.startswith("workspace.readout.")
                    ]

        self.register_load_state_dict_post_hook(_compat_load_state_dict_hook)

        # Relation-fact type id (used to build E_0).  Falls back to -1 so the
        # edge builder becomes a no-op for datasets without relation facts.
        self.relation_type_id = vocab.fact_types.get("relation", -1)
        self.relation_edge_value = getattr(config, "relation_edge_value", "count")
        if self.relation_edge_value not in ("count", "confidence"):
            raise ValueError(f"relation_edge_value must be 'count' or 'confidence', got {self.relation_edge_value!r}")
        if self.relation_edge_value == "confidence":
            # Percent confidences (1-99) in the value field -> [0, 1) for the encoder.
            self.encoder.value_scale = 0.01

        if self.query_readout:
            self.query_opt0_key = vocab.keys.get("query_opt0", -1)
            self.query_opt1_key = vocab.keys.get("query_opt1", -1)
            # op token id -> canonical concept slot (-1 = not a concept token).
            # The query stores its option names in the `op` field, so they must be
            # translated into the same slot space the encoder uses.
            op_lut = torch.full((len(vocab.ops) + 2,), -1, dtype=torch.long)
            for token, op_id in vocab.ops.items():
                entity_id = vocab.entities.get(token)
                if entity_id is not None:
                    op_lut[op_id] = entity_id % num_slots
            self.register_buffer("op_to_slot", op_lut, persistent=False)
        else:
            self.query_opt0_key = -1
            self.query_opt1_key = -1

        if self.relation_edges:
            if config.type == "vector":
                raise ValueError("relation_edges requires a graph workspace (config.type='graph')")
            # key token id -> canonical concept slot (-1 = not a concept token).
            # A relation fact stores its destination token in `key`, but slots are
            # indexed by *entity* id, so we need this translation table to make
            # src and dst slot indices refer to the same slot space.
            lut = torch.full((len(vocab.keys) + 2,), -1, dtype=torch.long)
            for token, key_id in vocab.keys.items():
                entity_id = vocab.entities.get(token)
                if entity_id is not None:
                    lut[key_id] = entity_id % num_slots
            # persistent=False: derived from the vocabulary, not a learned parameter.
            self.register_buffer("key_to_slot", lut, persistent=False)

    def _decoder_input_dim(self, num_slots: int) -> int:
        """Width of the vector handed to the decoder under the active readout."""
        if self.query_readout:
            return self.query_readout_dim
        if self.readout_mode == "flatten":
            return num_slots * self.config.latent_dim
        return self.config.latent_dim

    def _query_slots(
        self, facts: Tensor, fact_mask: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Resolve the slot indices of (root, option A, option B) from the query facts.

        The adapter emits the query as two attribute facts on the root entity::

            {type: attribute, entity: <root>, key: "query_opt0", op: <option A>}
            {type: attribute, entity: <root>, key: "query_opt1", op: <option B>}

        The subject lands in slot ``entity_id % N``; the option token is an ``op``
        token, so it is mapped through ``op_to_slot`` into the same slot space.

        Missing query facts fall back to slot 0.
        """
        B, max_facts, _ = facts.shape
        N = self.config.latent_slots
        device = facts.device
        rows = torch.arange(B, device=device)

        def _resolve(key_id: int, use_entity: bool) -> Tensor:
            if key_id < 0:
                return torch.zeros(B, dtype=torch.long, device=device)
            hit = (facts[..., 2] == key_id) & (fact_mask > 0)      # [B, F]
            present = hit.any(dim=1)                               # [B]
            first = hit.float().argmax(dim=1)                      # [B] (0 when absent)
            gathered = facts[rows, first]                          # [B, 5]
            if use_entity:
                slot = gathered[:, 1] % N
            else:
                op_ids = gathered[:, 4].clamp(max=self.op_to_slot.numel() - 1)
                slot = self.op_to_slot.index_select(0, op_ids).clamp(min=0)
            return torch.where(present, slot, torch.zeros_like(slot))

        root_slot = _resolve(self.query_opt0_key, use_entity=True)
        opt0_slot = _resolve(self.query_opt0_key, use_entity=False)
        opt1_slot = _resolve(self.query_opt1_key, use_entity=False)
        return root_slot, opt0_slot, opt1_slot

    def _query_readout_vector(self, V: Tensor, facts: Tensor, fact_mask: Tensor) -> Tensor:
        """Gather the root / option slots and their differences as decoder input."""
        B = V.shape[0]
        rows = torch.arange(B, device=V.device)
        root_slot, opt0_slot, opt1_slot = self._query_slots(facts, fact_mask)

        h_root = V[rows, root_slot]
        h_opt0 = V[rows, opt0_slot]
        h_opt1 = V[rows, opt1_slot]
        return torch.cat(
            [h_root, h_opt0, h_opt1, h_root - h_opt0, h_root - h_opt1], dim=-1
        )

    @torch.no_grad()
    def reach_targets(self, E_0: Tensor, root_slot: Tensor, steps: int) -> tuple[Tensor, Tensor]:
        """Reachability labels for every step, from the input adjacency only.

        Mirrors the message direction of :class:`MessagePassingLayer`: receiver
        ``i`` aggregates from sender ``j`` where ``E_0[b, i, j] > 0``. So the set
        of slots the root's information can have reached after ``t`` steps is
        ``r_t[i] = r_{t-1}[i] or any_j(E_0[i, j] > 0 and r_{t-1}[j])``, with
        ``r_0`` = the root. Returns ``targets [T, B, N]`` (for the states after
        steps 1..T) and ``node_mask [B, N]`` (slots that occur in an edge, or the root).
        """
        adj = E_0[..., 0] > 0                                   # [B, N, N]
        B, N = adj.shape[:2]
        rows = torch.arange(B, device=adj.device)
        r = torch.zeros(B, N, dtype=torch.bool, device=adj.device)
        r[rows, root_slot] = True
        out = []
        for _ in range(steps):
            r = r | (adj & r.unsqueeze(1)).any(dim=2)
            out.append(r)
        node = adj.any(dim=2) | adj.any(dim=1)
        node[rows, root_slot] = True
        return torch.stack(out).float(), node

    def reach_loss(self, info: dict[str, Any], facts: Tensor, fact_mask: Tensor) -> Tensor:
        """Mean BCE of the reach probe over node slots and all steps."""
        if not self.reach_probe:
            raise ValueError("model was built without reach_probe")
        V_steps = info["V_steps"]
        root_slot = self._query_slots(facts, fact_mask)[0]
        targets, node = self.reach_targets(info["E_0"], root_slot, len(V_steps))
        logits = self.reach_head(torch.stack(V_steps)).squeeze(-1)   # [T, B, N]
        w = node.unsqueeze(0).expand_as(logits).float()
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        return (bce * w).sum() / w.sum().clamp(min=1.0)

    def _build_relation_edges(self, facts: Tensor, fact_mask: Tensor, dtype: torch.dtype) -> Tensor:
        """Build ``E_0`` [B, N, N, edge_dim] from the input's relation facts.

        Each valid relation fact contributes a unit edge from the slot of its
        subject to the slot of its object, so ``E_0[b, i, j, 0]`` counts how
        many ``i -> j`` edges the example asserts.  Message passing therefore
        starts from the true (slot-level) adjacency instead of a learned prior.
        """
        B, max_facts, _ = facts.shape
        N = self.config.latent_slots
        edge_dim = self.config.edge_dim
        device = facts.device

        is_relation = (facts[..., 0] == self.relation_type_id) & (fact_mask > 0)

        src_slot = facts[..., 1] % N
        key_ids = facts[..., 2].clamp(max=self.key_to_slot.numel() - 1)
        dst_slot = self.key_to_slot.index_select(0, key_ids.reshape(-1)).reshape(B, max_facts)

        valid = is_relation & (dst_slot >= 0)
        src_slot = torch.where(valid, src_slot, torch.zeros_like(src_slot))
        dst_slot = torch.where(valid, dst_slot, torch.zeros_like(dst_slot))

        batch_offset = (torch.arange(B, device=device) * (N * N)).unsqueeze(-1)
        flat_index = (src_slot * N + dst_slot + batch_offset).reshape(-1)
        weights = valid.reshape(-1).to(dtype)

        if getattr(self, "relation_edge_value", "count") == "confidence":
            # Noisy-OR over repeated mentions: E = 1 - prod(1 - c), c = value / 100.
            conf = (facts[..., 3].to(dtype) / 100.0).clamp(0.0, 0.999).reshape(-1)
            log_miss = torch.log1p(-conf) * weights
            acc = torch.zeros(B * N * N, device=device, dtype=dtype)
            acc.index_add_(0, flat_index, log_miss)
            counts = (1.0 - torch.exp(acc)).view(B, N, N, 1)
        else:
            counts = torch.zeros(B * N * N, device=device, dtype=dtype)
            counts.index_add_(0, flat_index, weights)
            counts = counts.view(B, N, N, 1)

        if edge_dim == 1:
            return counts
        padding = torch.zeros(B, N, N, edge_dim - 1, device=device, dtype=dtype)
        return torch.cat([counts, padding], dim=-1)

    def forward(
        self,
        facts: Tensor,
        fact_mask: Tensor,
        workspace: ExternalWorkspaceState | None = None,
    ) -> tuple[Tensor, dict[str, Any]]:
        """
        Args:
            facts: Tensor[B, max_facts, 5]
            fact_mask: Tensor[B, max_facts]
            workspace: Optional ExternalWorkspaceState (Phase 5/6)

        Returns:
            logits: Tensor[B, num_classes]
            info: dict containing intermediate trajectories and states
        """
        encoded = self.encoder(facts, fact_mask, return_slot_mask=self.use_slot_mask)
        if self.use_slot_mask:
            V_0, slot_mask = encoded
        else:
            V_0, slot_mask = encoded, None

        E_0 = None
        if self.relation_edges:
            E_0 = self._build_relation_edges(facts, fact_mask, V_0.dtype)

        h_final, info = self.workspace(V_0, E_0=E_0, A_0=slot_mask, workspace=workspace)

        if self.query_readout:
            # Read the three slots the question is about: root, option A, option B.
            decoder_input = self._query_readout_vector(info["V_final"], facts, fact_mask)
        elif self.readout_mode == "flatten":
            # Preserve slot identity: concatenate the final slot states instead
            # of permuting them into a single mean vector.
            B = info["V_final"].shape[0]
            decoder_input = info["V_final"].reshape(B, -1)
        else:
            decoder_input = h_final

        logits = self.decoder(decoder_input)

        info["V_0"] = V_0
        info["A_0"] = slot_mask
        info["E_0"] = E_0
        info["decoder_input"] = decoder_input
        info["logits"] = logits
        return logits, info

