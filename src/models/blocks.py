from __future__ import annotations

import torch
import torch.nn as nn


class ConvBNReLU(nn.Module):
    """
    Conv -> BatchNorm -> ReLU
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
    ) -> None:
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride,
                padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DoubleConv(nn.Module):
    """
    Standard U-Net convolution block.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
    ) -> None:
        super().__init__()

        self.block = nn.Sequential(
            ConvBNReLU(in_channels, out_channels),
            ConvBNReLU(out_channels, out_channels),
        )

    def forward(self, x):
        return self.block(x)


class DownBlock(nn.Module):
    """
    Encoder block.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
    ) -> None:
        super().__init__()

        self.pool = nn.MaxPool2d(2)

        self.conv = DoubleConv(
            in_channels,
            out_channels,
        )

    def forward(self, x):
        x = self.pool(x)
        return self.conv(x)


class UpBlock(nn.Module):
    """
    Decoder block.
    """

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
    ) -> None:
        super().__init__()

        self.up = nn.ConvTranspose2d(
            in_channels,
            in_channels // 2,
            kernel_size=2,
            stride=2,
        )

        self.conv = DoubleConv(
            in_channels // 2 + skip_channels,
            out_channels,
        )

    def forward(
        self,
        x,
        skip,
    ):

        x = self.up(x)

        if x.shape[-2:] != skip.shape[-2:]:

            x = torch.nn.functional.interpolate(
                x,
                size=skip.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        x = torch.cat(
            [skip, x],
            dim=1,
        )

        return self.conv(x)


class OutputHead(nn.Module):
    """
    Segmentation prediction layer.
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
    ) -> None:
        super().__init__()

        self.conv = nn.Conv2d(
            in_channels,
            num_classes,
            kernel_size=1,
        )

    def forward(self, x):
        return self.conv(x)


class Encoder(nn.Module):
    """
    Generic encoder.

    Returns:
        final feature
        encoder feature list
    """

    def __init__(
        self,
        in_channels: int,
        channels: list[int],
    ) -> None:
        super().__init__()

        self.stem = DoubleConv(
            in_channels,
            channels[0],
        )

        self.blocks = nn.ModuleList()

        for i in range(len(channels) - 1):

            self.blocks.append(
                DownBlock(
                    channels[i],
                    channels[i + 1],
                )
            )

    def forward(self, x):

        features = []

        x = self.stem(x)

        features.append(x)

        for block in self.blocks:

            x = block(x)

            features.append(x)

        return x, features


class Decoder(nn.Module):
    """
    Generic decoder.
    """

    def __init__(
        self,
        channels: list[int],
    ) -> None:
        super().__init__()

        self.blocks = nn.ModuleList()

        reversed_channels = list(reversed(channels))

        for i in range(len(reversed_channels) - 1):

            self.blocks.append(
                UpBlock(
                    in_channels=reversed_channels[i],
                    skip_channels=reversed_channels[i + 1],
                    out_channels=reversed_channels[i + 1],
                )
            )

    def forward(
        self,
        bottleneck,
        encoder_features,
    ):

        x = bottleneck

        decoder_features = []

        skips = list(reversed(encoder_features[:-1]))

        for block, skip in zip(
            self.blocks,
            skips,
        ):

            x = block(
                x,
                skip,
            )

            decoder_features.append(x)

        return x, decoder_features