from pathlib import Path
import shutil
from typing import Any
import torch


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
    metrics: dict[str, Any],
    path: str | Path,
    config: Any = None,
    drive_path: str | Path | None = None,
) -> None:
    """Save model checkpoint. Optionally copy to Google Drive / external storage path.
    
    Args:
        model: PyTorch model.
        optimizer: PyTorch optimizer (optional).
        epoch: Current epoch index.
        metrics: Dictionary of metric values (loss, accuracy, etc.).
        path: Target file path to write checkpoint.
        config: Configuration object or dict (optional).
        drive_path: Optional secondary path (e.g. Google Drive) to mirror checkpoint.
    """
    target_path = Path(path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    state = {
        "epoch": epoch,
        "metrics": metrics,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "config": config,
    }

    torch.save(state, target_path)

    if drive_path is not None:
        drive_target = Path(drive_path)
        # Warn if writing to /content/drive without actual Google Drive mount
        import os
        if str(drive_target).startswith("/content/drive") and not os.path.ismount("/content/drive"):
            print(
                "  ⚠️ [Drive Warning] /content/drive is NOT mounted to Google Drive!\n"
                "  ⚠️ Checkpoints will not persist across Colab sessions.\n"
                "  ⚠️ Run 'from google.colab import drive; drive.mount(\"/content/drive\")' in Colab to enable persistent storage."
            )
        drive_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(target_path, drive_target)


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    device: torch.device | str = "cpu",
    strict: bool = True,
) -> tuple[int, dict[str, Any], Any]:
    """Load checkpoint into model and optimizer.
    
    Args:
        path: Path to checkpoint file or directory containing best.pt / checkpoint.pt.
        model: PyTorch model instance to populate.
        optimizer: Optional PyTorch optimizer instance to populate.
        device: Device to map storage locations.
        strict: Whether to strictly enforce state_dict matching.
        
    Returns:
        tuple: (epoch, metrics, config)
    """
    ckpt_path = Path(path)
    if ckpt_path.is_dir():
        for fname in ["best.pt", "checkpoint.pt", "model.pt"]:
            candidate = ckpt_path / fname
            if candidate.exists():
                ckpt_path = candidate
                break

    if not ckpt_path.exists() or ckpt_path.is_dir():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")

    # weights_only=False required because checkpoints contain the full Config dataclass
    # alongside the state_dict. PyTorch 2.6 changed the default to weights_only=True.
    # Safe here since we only load checkpoints that this codebase saved.
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=strict)
    if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    epoch = checkpoint.get("epoch", 0)
    metrics = checkpoint.get("metrics", {})
    config = checkpoint.get("config", None)

    return epoch, metrics, config


def resolve_checkpoint_path(
    path: str | Path | None,
    drive_path: str | Path | None = None,
) -> Path | None:
    """Resolve a checkpoint path across local directory, Colab paths, and Drive.

    Searches candidates in order:
      1. Given path directly
      2. Given path resolved to absolute path
      3. /content/LIMINAL / path (standard Colab clone root)
      4. /content / path (Colab default workspace)
      5. drive_path / path
      6. drive_path / <parent_dir_name> / <filename>
      7. drive_path / <filename> (only if path is just a filename, without subdirectories)
    """
    if path is None:
        return None

    raw_path = Path(path)
    candidates = [
        raw_path,
        raw_path.resolve(),
        Path("/content/LIMINAL") / raw_path,
        Path("/content") / raw_path,
    ]

    if drive_path:
        dp = Path(drive_path)
        candidates.append(dp / raw_path)
        if raw_path.parent.name:
            candidates.append(dp / raw_path.parent.name / raw_path.name)
        candidates.append(dp / raw_path.name)

    for cand in candidates:
        if cand.exists() and cand.is_file():
            return cand

    return None
