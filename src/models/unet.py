from __future__ import annotations

from typing import Any

import torch

from src.models.base_segmentation import BaseSegmentationModel
from src.models.blocks import Encoder, Decoder, OutputHead


class UNet(BaseSegmentationModel):
    """
    Standard 2D U-Net baseline.

    Returns:
        logits
        encoder_features
        decoder_features

    This standardized output allows AID and future regularizers to work
    without depending on the specific backbone.
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 1,
        base_channels: int = 32,
        depth: int = 5,
    ) -> None:
        super().__init__()

        if depth < 3:
            raise ValueError("UNet depth must be at least 3.")

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.base_channels = base_channels
        self.depth = depth

        channels = [
            base_channels * (2 ** i)
            for i in range(depth)
        ]

        self.encoder = Encoder(
            in_channels=in_channels,
            channels=channels,
        )

        self.decoder = Decoder(
            channels=channels,
        )

        self.head = OutputHead(
            in_channels=channels[0],
            num_classes=num_classes,
        )

        self._feature_channels = {
            "encoder": channels,
            "decoder": list(reversed(channels[:-1])),
        }

    def forward(
        self,
        x: torch.Tensor,
    ) -> dict[str, Any]:

        bottleneck, encoder_features = self.encoder(x)

        decoded, decoder_features = self.decoder(
            bottleneck=bottleneck,
            encoder_features=encoder_features,
        )

        logits = self.head(decoded)

        return {
            "logits": logits,
            "encoder_features": encoder_features,
            "decoder_features": decoder_features,
        }

    @property
    def feature_channels(self) -> dict[str, list[int]]:
        return self._feature_channels