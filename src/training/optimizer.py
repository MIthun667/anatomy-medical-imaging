from __future__ import annotations

import torch


def build_optimizer(
    model: torch.nn.Module,
    name: str = "adamw",
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
):
    name = name.lower()

    if name == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )

    if name == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )

    if name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=0.9,
            weight_decay=weight_decay,
        )

    raise ValueError(f"Unknown optimizer: {name}")