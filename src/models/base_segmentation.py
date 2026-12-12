from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch
import torch.nn as nn


class BaseSegmentationModel(nn.Module, ABC):
    """
    Base interface for all segmentation backbones.

    Every model must return:
        {
            "logits": segmentation output,
            "encoder_features": list of encoder feature maps,
            "decoder_features": list of decoder feature maps,
        }

    This interface is important because AID and future regularizers should work
    with any backbone, not only U-Net.
    """

    def __init__(self) -> None:
        super().__init__()

    @abstractmethod
    def forward(self, x: torch.Tensor) -> dict[str, Any]:
        raise NotImplementedError

    def predict(
        self,
        x: torch.Tensor,
        threshold: float = 0.5,
    ) -> torch.Tensor:
        self.eval()

        with torch.no_grad():
            outputs = self.forward(x)
            logits = outputs["logits"]
            probs = torch.sigmoid(logits)
            masks = (probs >= threshold).float()

        return masks

    def get_logits(self, outputs: dict[str, Any]) -> torch.Tensor:
        if "logits" not in outputs:
            raise KeyError("Model output must contain key: 'logits'")

        return outputs["logits"]

    def get_encoder_features(
        self,
        outputs: dict[str, Any],
    ) -> list[torch.Tensor]:
        if "encoder_features" not in outputs:
            raise KeyError("Model output must contain key: 'encoder_features'")

        return outputs["encoder_features"]

    def get_decoder_features(
        self,
        outputs: dict[str, Any],
    ) -> list[torch.Tensor]:
        if "decoder_features" not in outputs:
            raise KeyError("Model output must contain key: 'decoder_features'")

        return outputs["decoder_features"]

    @property
    def feature_channels(self) -> dict[str, list[int]]:
        """
        Must be overridden by each model.

        Example:
            {
                "encoder": [32, 64, 128, 256, 512],
                "decoder": [256, 128, 64, 32],
            }
        """
        raise NotImplementedError(
            "Each segmentation model must define feature_channels."
        )