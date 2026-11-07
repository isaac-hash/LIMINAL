"""Shared per-epoch schedules for the external-workspace controllers.

Both trainers (``SequentialTrainer`` for multi-turn tasks and ``Trainer`` for the
single-turn benchmarks) must apply the same two schedules, otherwise the
``gumbel_tau_*`` and ``write_sparsity_warmup_epochs`` config fields are inert and
Condition E collapses its write gate before it can discover a use for the
workspace.

Keeping the arithmetic in one place guarantees the two training paths stay
identical.
"""

from src.utils.config import ExternalConfig


def gumbel_tau_for_epoch(config: ExternalConfig, epoch: int) -> float:
    """Linearly anneal the Gumbel temperature from start to end over N epochs.

    Args:
        config: External workspace configuration.
        epoch: Zero-based epoch index.

    Returns:
        Temperature for this epoch.  Held at ``gumbel_tau_end`` after
        ``gumbel_anneal_epochs``.
    """
    anneal_epochs = max(1, config.gumbel_anneal_epochs)
    progress = min(epoch / anneal_epochs, 1.0)
    return config.gumbel_tau_start + progress * (config.gumbel_tau_end - config.gumbel_tau_start)


def write_sparsity_lambda_for_epoch(config: ExternalConfig, epoch: int) -> float:
    """Hold the write-sparsity penalty at 0 for the warm-up epochs, then apply it.

    Args:
        config: External workspace configuration.
        epoch: Zero-based epoch index.

    Returns:
        The L1 coefficient to use for this epoch.
    """
    warmup = max(0, config.write_sparsity_warmup_epochs)
    if warmup <= 0 or epoch >= warmup:
        return config.write_sparsity_lambda
    return 0.0
