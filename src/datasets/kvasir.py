from __future__ import annotations

from pathlib import Path

from src.datasets.base_dataset import MedicalSegmentationDataset


def build_kvasir_samples(root):

    root = Path(root)

    image_dir = root / "images"
    mask_dir = root / "masks"

    samples = []

    for image_path in sorted(image_dir.glob("*")):

        mask_path = mask_dir / image_path.name

        if not mask_path.exists():
            continue

        samples.append(
            {
                "id": image_path.stem,
                "image_path": str(image_path),
                "mask_path": str(mask_path),
                "dataset": "Kvasir",
                "class_name": "polyp",
            }
        )

    return samples


class KvasirDataset(MedicalSegmentationDataset):

    def __init__(
        self,
        root,
        transform=None,
    ):

        samples = build_kvasir_samples(root)

        super().__init__(
            samples=samples,
            transform=transform,
        )