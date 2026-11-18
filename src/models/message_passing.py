import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class MessagePassingLayer(nn.Module):
    """Equivariant relational message-passing layer for small slot graphs (N <= 32).

    Implemented via vectorized tensor broadcasting without external graph library dependencies.

    Edge gating (`edge_gating`)
    ---------------------------
    By default every slot sends a message to every other slot and the edge
    features only modulate message *content*, so the adjacency carried in ``E``
    never decides *whether* a message exists.  For a multi-hop task that is fatal:
    one step of unweighted full-graph aggregation mixes all slots, so slots
    homogenise instead of propagating along the graph (measured mean pairwise
    slot cosine: 0.635 at V_0 -> 0.986 after 4 steps).

    With ``edge_gating=True`` every message is additionally scaled by

        w_ij    = a * E_ij / (1 + E_ij)

    where ``a`` is a learnable non-negative scalar (softplus-parameterised,
    initialised to 1).  This is *exactly zero* when no edge is asserted, bounded
    in [0, a) however large ``E`` grows (a dynamic EdgeAdapter adds residual
    tanh terms each step), and differentiable with respect to the edge strength.

    A sigmoid form was tried first and rejected: with a DAG in-degree of ~2-3 and
    ~29 non-neighbours, ``sigmoid(-2)`` per absent edge sums to more weight than
    ``sigmoid(+2)`` per real edge, so the gate does not actually restrict
    propagation to the graph.
    """

    def __init__(
        self,
        latent_dim: int,
        edge_dim: int = 1,
        hidden_dim: int = 64,
        edge_gating: bool = False,
        aggregation: str = "sum",
        input_injection: bool = False,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim
        self.edge_gating = edge_gating
        if aggregation not in ("sum", "max"):
            raise ValueError(f"aggregation must be 'sum' or 'max', got {aggregation!r}")
        if aggregation == "max" and not edge_gating:
            raise ValueError("aggregation='max' needs edge_gating=True to know which senders are neighbours")
        self.aggregation = aggregation
        self.input_injection = input_injection

        # φ_θ(v_i, v_j, e_ij) -> m_ij
        self.msg_mlp = nn.Sequential(
            nn.Linear(2 * latent_dim + edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

        # GRU update per slot
        self.update = nn.GRUCell(input_size=latent_dim, hidden_size=latent_dim)

        if edge_gating:
            # softplus(0) = 0.693 -> initial gate strength a ~= 0.693
            self.edge_gate_scale = nn.Parameter(torch.zeros(1))
            self.edge_gate_bias = nn.Parameter(torch.zeros(1))

        if input_injection:
            self.inject = nn.Linear(latent_dim, latent_dim)

    def forward(self, V: Tensor, E: Tensor | None = None, A: Tensor | None = None,
                V0: Tensor | None = None) -> Tensor:
        """
        Args:
            V: Tensor[B, N, d]      Node/slot states
            E: Tensor[B, N, N, d_e] Edge features (optional, default zeros)
            A: Tensor[B, N]         Activity gates (optional, default ones)
            
        Returns:
            V_new: Tensor[B, N, d]  Updated node states
        """
        B, N, d = V.shape

        if E is None:
            E = torch.zeros((B, N, N, self.edge_dim), device=V.device, dtype=V.dtype)
        if A is None:
            A = torch.ones((B, N), device=V.device, dtype=V.dtype)

        if getattr(self, "sparse_messages", False) and self.edge_gating:
            return self._forward_sparse(V, E, A, V0)

        # Pairwise expansion:
        # v_i (receiver): [B, N, 1, d] -> expand to [B, N, N, d]
        # v_j (sender):   [B, 1, N, d] -> expand to [B, N, N, d]
        v_i = V.unsqueeze(2).expand(B, N, N, d)
        v_j = V.unsqueeze(1).expand(B, N, N, d)

        pair_input = torch.cat([v_i, v_j, E], dim=-1)  # [B, N, N, 2d + d_e]
        messages = self.msg_mlp(pair_input)            # [B, N, N, d]

        # Mask messages by sender activity A_j (dim 2)
        a_j = A.unsqueeze(1).unsqueeze(-1)             # [B, 1, N, 1]
        messages = messages * a_j

        # Gate messages by the edge-strength channel so only asserted
        # src -> dst relations propagate (see class docstring).
        if self.edge_gating:
            edge_strength = E[..., 0:1].clamp(min=0.0)          # [B, N, N, 1]
            # E / (1 + E): exactly 0 with no edge, bounded for large E.
            weight = edge_strength / (1.0 + edge_strength)
            scale = F.softplus(self.edge_gate_scale) + F.softplus(self.edge_gate_bias)
            messages = messages * weight * scale

        if self.aggregation == "max":
            # Max over the senders j that have an asserted edge and are active.
            neighbour = (weight > 0) & (a_j > 0)                 # [B, N, N, 1]
            masked = messages.masked_fill(~neighbour, float("-inf"))
            m_aggregated = masked.max(dim=2).values               # [B, N, d]
            has_any = neighbour.any(dim=2)                        # [B, N, 1]
            m_aggregated = torch.where(has_any, m_aggregated, torch.zeros_like(m_aggregated))
        else:
            # Aggregate incoming messages: sum_j m_ij -> [B, N, d]
            m_aggregated = messages.sum(dim=2)

        if self.input_injection:
            if V0 is None:
                raise ValueError("input_injection=True requires V0")
            m_aggregated = m_aggregated + self.inject(V0)

        # GRU update: reshape to [B*N, d]
        V_flat = V.reshape(B * N, d)
        m_flat = m_aggregated.reshape(B * N, d)
        V_new_flat = self.update(m_flat, V_flat)
        V_new = V_new_flat.reshape(B, N, d)

        return V_new

    def _forward_sparse(self, V: Tensor, E: Tensor, A: Tensor, V0: Tensor | None) -> Tensor:
        """Same function as the dense path with ``edge_gating``, computed only on neighbour pairs.

        Opt-in (``self.sparse_messages = True``; off by default, so earlier stages and the
        frozen model are unchanged). With edge gating, every message from a non-neighbour
        (E_ij <= 0 or inactive sender) is multiplied by 0 (sum) or masked out (max), so
        evaluating the message MLP only on neighbour pairs gives the same values and
        gradients (tested against the dense path in tests/test_message_passing_sparse.py).
        """
        B, N, d = V.shape
        strength = E[..., 0].clamp(min=0.0)                                   # [B, N, N]
        weight = strength / (1.0 + strength)
        nb = (weight > 0) & (A.unsqueeze(1) > 0)                              # receiver i, sender j
        bi, ii, jj = nb.nonzero(as_tuple=True)
        pair_input = torch.cat([V[bi, ii], V[bi, jj], E[bi, ii, jj]], dim=-1)
        scale = F.softplus(self.edge_gate_scale) + F.softplus(self.edge_gate_bias)
        msg = self.msg_mlp(pair_input) * A[bi, jj].unsqueeze(-1) * weight[bi, ii, jj].unsqueeze(-1) * scale
        row = (bi * N + ii).unsqueeze(-1).expand(-1, d)
        if self.aggregation == "max":
            agg = V.new_full((B * N, d), float("-inf")).scatter_reduce(0, row, msg, "amax", include_self=True)
            has_any = nb.any(dim=2).reshape(B * N, 1)
            agg = torch.where(has_any, agg, torch.zeros_like(agg))
        else:
            agg = V.new_zeros(B * N, d).index_add(0, row[:, 0], msg)
        if self.input_injection:
            if V0 is None:
                raise ValueError("input_injection=True requires V0")
            agg = agg + self.inject(V0).reshape(B * N, d)
        return self.update(agg, V.reshape(B * N, d)).reshape(B, N, d)
