import torch.nn as nn
from torch import Tensor


class Decoder(nn.Module):
    """Maps final pooled latent representation to task output logits."""

    def __init__(
        self,
        latent_dim: int,
        hidden_dim: int = 64,
        num_classes: int = 2,
        input_dim: int | None = None,
    ):
        super().__init__()
        in_features = input_dim if input_dim is not None else latent_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, h: Tensor) -> Tensor:
        """
        Args:
            h: Tensor[B, latent_dim]
            
        Returns:
            logits: Tensor[B, num_classes]
        """
        return self.mlp(h)
