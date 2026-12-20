import torch
import torch.nn as nn
from torch import Tensor


class Encoder(nn.Module):
    """Encodes input facts into an initial latent workspace representation.

    Supports:
    - Vector baseline: masked mean pooling into a single vector [B, 1, latent_dim]
    - Graph workspace: scatter/accumulation into N slot vectors [B, num_slots, latent_dim]

    Routing modes (`routing`)
    -------------------------
    ``positional`` (default, original behaviour)
        Fact index i is accumulated into slot ``i mod N``.  Because ProsQA /
        ProntoQA facts are exchangeable within an example, every slot converges
        to the dataset's global fact centroid and the *example identity* is
        destroyed before reasoning begins (measured between-example std of
        V_0 = 1.7e-4 vs within-example std = 8.1e-2).
    ``entity``
        A fact is accumulated into slot ``entity_id mod N``.  The same concept
        therefore lands in the same slot in every example, so a slot aggregates
        "everything stated about concept c" (including its outgoing edges, since
        the destination token is carried in the `key` field).  This preserves
        per-example relational structure instead of averaging it away.
    ``key``
        Same idea but routing on the `key` token id (used for ablations).
    """

    _ROUTING_MODES = ("positional", "entity", "key")

    def __init__(
        self,
        type_vocab_size: int = 16,
        entity_vocab_size: int = 64,
        key_vocab_size: int = 32,
        op_vocab_size: int = 16,
        embed_dim: int = 16,
        latent_dim: int = 32,
        num_slots: int = 1,
        routing: str = "entity",
    ):
        super().__init__()
        if routing not in self._ROUTING_MODES:
            raise ValueError(
                f"Unknown encoder routing '{routing}'. "
                f"Expected one of {self._ROUTING_MODES}."
            )
        self.num_slots = num_slots
        self.latent_dim = latent_dim
        self.embed_dim = embed_dim
        self.routing = routing

        self.type_embed = nn.Embedding(type_vocab_size, embed_dim)
        self.entity_embed = nn.Embedding(entity_vocab_size, embed_dim)
        self.key_embed = nn.Embedding(key_vocab_size, embed_dim)
        self.op_embed = nn.Embedding(op_vocab_size, embed_dim)
        self.val_proj = nn.Linear(1, embed_dim)
        # Multiplies the raw value token before val_proj (1.0 = original behaviour).
        self.value_scale = 1.0

        fact_feature_dim = 5 * embed_dim
        self.fact_mlp = nn.Sequential(
            nn.Linear(fact_feature_dim, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, latent_dim),
        )

    # ------------------------------------------------------------------
    # Slot routing
    # ------------------------------------------------------------------

    def slot_index(self, facts: Tensor, max_facts: int) -> Tensor:
        """Return the target slot of every fact as ``Tensor[B, max_facts]``.

        Args:
            facts: Tensor[B, max_facts, 5] integer fact tuples.
            max_facts: Width of the padded fact dimension.
        """
        if self.routing == "entity":
            return (facts[..., 1] % self.num_slots).long()
        if self.routing == "key":
            return (facts[..., 2] % self.num_slots).long()

        # positional (original behaviour): index round-robin over slots
        idx = torch.arange(max_facts, device=facts.device) % self.num_slots
        return idx.unsqueeze(0).expand(facts.shape[0], -1)

    def forward(
        self,
        facts: Tensor,
        fact_mask: Tensor,
        return_slot_mask: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """
        Args:
            facts: Tensor[B, max_facts, 5] of integer tokens [type, entity, key, val, op]
            fact_mask: Tensor[B, max_facts] of 1.0 (valid) / 0.0 (pad)
            return_slot_mask: If True, also return a ``[B, num_slots]`` tensor that
                is 1.0 for slots that received at least one fact and 0.0 for empty
                slots.  Identity routing leaves slots empty for concepts that do
                not occur in an example, and downstream modules must not treat
                those zero vectors as data.

        Returns:
            V_0: Tensor[B, num_slots, latent_dim]
            slot_mask: Tensor[B, num_slots] (only when return_slot_mask=True)
        """
        B, max_facts, _ = facts.shape

        type_tokens = facts[..., 0]
        entity_tokens = facts[..., 1]
        key_tokens = facts[..., 2]
        val_tokens = facts[..., 3].unsqueeze(-1).float() * self.value_scale
        op_tokens = facts[..., 4]

        e_type = self.type_embed(type_tokens)
        e_entity = self.entity_embed(entity_tokens)
        e_key = self.key_embed(key_tokens)
        e_val = self.val_proj(val_tokens)
        e_op = self.op_embed(op_tokens)

        # Concatenate 5 features -> [B, max_facts, 5 * embed_dim]
        fact_repr = torch.cat([e_type, e_entity, e_key, e_val, e_op], dim=-1)
        fact_vectors = self.fact_mlp(fact_repr)  # [B, max_facts, latent_dim]

        # Apply fact mask
        mask_expanded = fact_mask.unsqueeze(-1)  # [B, max_facts, 1]
        fact_vectors = fact_vectors * mask_expanded

        if self.num_slots == 1:
            # Masked sum / count -> mean pooling
            denom = mask_expanded.sum(dim=1, keepdim=True).clamp(min=1.0)  # [B, 1, 1]
            v_pool = fact_vectors.sum(dim=1, keepdim=True) / denom        # [B, 1, latent_dim]
            if return_slot_mask:
                slot_mask = (fact_mask.sum(dim=1, keepdim=True) > 0).to(v_pool.dtype)
                return v_pool, slot_mask
            return v_pool

        # Distribute facts into N slots according to the configured routing.
        # Vectorised scatter-add: identical arithmetic to the original per-slot
        # Python loop, but without looping over slots.
        slot_idx = self.slot_index(facts, max_facts)  # [B, max_facts]

        V_0 = torch.zeros(
            (B, self.num_slots, self.latent_dim),
            device=facts.device,
            dtype=fact_vectors.dtype,
        )
        # scatter_add_(dim=1, index, src): V_0[b, slot_idx[b, f], :] += fv[b, f, :]
        V_0.scatter_add_(
            1,
            slot_idx.unsqueeze(-1).expand(-1, -1, self.latent_dim),
            fact_vectors,
        )

        counts = torch.zeros(
            (B, self.num_slots), device=facts.device, dtype=fact_vectors.dtype
        )
        counts.scatter_add_(1, slot_idx, fact_mask)  # per-slot valid fact counts

        V_0 = V_0 / counts.clamp(min=1.0).unsqueeze(-1)  # per-slot mean
        slot_mask = (counts > 0).to(V_0.dtype)

        if self.routing == "entity":
            # Factor out the common background centroid across active slots so
            # each slot encodes its distinct entity-specific semantics.
            mask_un = slot_mask.unsqueeze(-1)
            active_counts = slot_mask.sum(dim=1, keepdim=True).clamp(min=1.0).unsqueeze(-1)
            mean_active = (V_0 * mask_un).sum(dim=1, keepdim=True) / active_counts
            V_0 = (V_0 - 0.96 * mean_active) * mask_un

        if not return_slot_mask:
            return V_0

        return V_0, slot_mask

