from __future__ import annotations

from typing import Callable, Optional, Tuple

import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F


def pil_to_rgb(image: Image.Image) -> Image.Image:
    return image.convert("RGB")


def pil_to_mask(mask: Image.Image) -> Image.Image:
    return mask.convert("L")


def resize_pair(
    image: Image.Image,
    mask: Image.Image,
    image_size: Tuple[int, int],
) -> tuple[Image.Image, Image.Image]:
    image = image.resize(image_size, resample=Image.BILINEAR)
    mask = mask.resize(image_size, resample=Image.NEAREST)
    return image, mask


def image_to_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image).astype(np.float32) / 255.0

    if array.ndim == 2:
        array = np.expand_dims(array, axis=-1)

    array = np.transpose(array, (2, 0, 1))
    return torch.from_numpy(array)


def mask_to_tensor(mask: Image.Image, threshold: int = 127) -> torch.Tensor:
    array = np.asarray(mask).astype(np.uint8)
    binary = (array > threshold).astype(np.float32)
    binary = np.expand_dims(binary, axis=0)
    return torch.from_numpy(binary)


def normalize_image(
    image: torch.Tensor,
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> torch.Tensor:
    mean_t = torch.tensor(mean, dtype=image.dtype).view(-1, 1, 1)
    std_t = torch.tensor(std, dtype=image.dtype).view(-1, 1, 1)
    return (image - mean_t) / std_t


class SegmentationTransform:
    def __init__(
        self,
        image_size: tuple[int, int] = (256, 256),
        normalize: bool = True,
    ) -> None:
        self.image_size = image_size
        self.normalize = normalize

    def __call__(self, image: Image.Image, mask: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
        image = pil_to_rgb(image)
        mask = pil_to_mask(mask)

        image, mask = resize_pair(image, mask, self.image_size)

        image_tensor = image_to_tensor(image)
        mask_tensor = mask_to_tensor(mask)

        if self.normalize:
            image_tensor = normalize_image(image_tensor)

        return image_tensor.float(), mask_tensor.float()


class InferenceTransform:
    def __init__(
        self,
        image_size: tuple[int, int] = (256, 256),
        normalize: bool = True,
    ) -> None:
        self.image_size = image_size
        self.normalize = normalize

    def __call__(self, image: Image.Image) -> torch.Tensor:
        image = pil_to_rgb(image)
        image = image.resize(self.image_size, resample=Image.BILINEAR)

        image_tensor = image_to_tensor(image)

        if self.normalize:
            image_tensor = normalize_image(image_tensor)

        return image_tensor.float()