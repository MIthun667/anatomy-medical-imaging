from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from PIL import Image
from torch.utils.data import Dataset

from src.datasets.transforms import SegmentationTransform


class MedicalSegmentationDataset(Dataset):
    def __init__(
        self,
        samples: list[dict],
        transform: Optional[Callable] = None,
    ) -> None:
        self.samples = samples
        self.transform = transform or SegmentationTransform()

        if len(self.samples) == 0:
            raise ValueError("Dataset contains zero samples.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        sample = self.samples[index]

        image_path = Path(sample["image_path"])
        mask_path = Path(sample["mask_path"])

        image = Image.open(image_path)
        mask = Image.open(mask_path)

        image_tensor, mask_tensor = self.transform(image, mask)

        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "image_path": str(image_path),
            "mask_path": str(mask_path),
            "dataset": sample.get("dataset", "unknown"),
            "class_name": sample.get("class_name", "unknown"),
            "id": sample.get("id", image_path.stem),
        }