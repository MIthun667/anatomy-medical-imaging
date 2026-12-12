from __future__ import annotations


def build_scheduler(
    optimizer,
    name: str = "none",
    epochs: int = 100,
):
    name = name.lower()

    if name == "none":
        return None

    if name == "cosine":
        import torch

        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs,
        )

    if name == "plateau":
        import torch

        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            patience=5,
            factor=0.5,
        )

    raise ValueError(f"Unknown scheduler: {name}")