from __future__ import annotations

from typing import Any

from src.models.unet import UNet


MODEL_REGISTRY = {
    "unet": UNet,
}


def available_models() -> list[str]:
    """
    Returns all registered segmentation models.
    """
    return sorted(MODEL_REGISTRY.keys())


def build_model(
    model_name: str,
    **kwargs: Any,
):
    """
    Generic model factory.

    Example
    -------
    model = build_model(
        model_name="unet",
        in_channels=3,
        num_classes=1,
        base_channels=32,
    )
    """

    model_name = model_name.lower()

    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{model_name}'. "
            f"Available models: {available_models()}"
        )

    model_class = MODEL_REGISTRY[model_name]

    return model_class(**kwargs)


def register_model(
    name: str,
    model_class,
):
    """
    Register a new segmentation backbone.

    Example
    -------
    register_model(
        "attention_unet",
        AttentionUNet,
    )
    """

    name = name.lower()

    if name in MODEL_REGISTRY:
        raise ValueError(
            f"Model '{name}' already exists."
        )

    MODEL_REGISTRY[name] = model_class