from __future__ import annotations

from src.datasets.busi import BUSIDataset
from src.datasets.isic import ISICDataset
from src.datasets.kvasir import KvasirDataset


def build_dataset(
    name: str,
    transform=None,
    **kwargs,
):
    """
    Generic dataset builder.

    Examples
    --------
    build_dataset(
        name="busi",
        root="datasets/busi/..."
    )

    build_dataset(
        name="isic",
        image_root="...",
        mask_root="..."
    )
    """

    name = name.lower()

    if name == "busi":
        return BUSIDataset(
            root=kwargs["root"],
            transform=transform,
        )

    elif name == "isic":
        return ISICDataset(
            image_root=kwargs["image_root"],
            mask_root=kwargs["mask_root"],
            transform=transform,
        )

    elif name == "kvasir":
        return KvasirDataset(
            root=kwargs["root"],
            transform=transform,
        )

    raise ValueError(f"Unknown dataset: {name}")