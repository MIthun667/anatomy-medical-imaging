from __future__ import annotations

from pathlib import Path

from src.datasets.base_dataset import MedicalSegmentationDataset


def build_isic_samples(
    image_root,
    mask_root,
):

    image_root = Path(image_root)
    mask_root = Path(mask_root)

    samples = []

    for image_path in sorted(image_root.glob("*.jpg")):

        mask_name = image_path.stem + "_Segmentation.png"

        mask_path = mask_root / mask_name

        if not mask_path.exists():
            continue

        samples.append(
            {
                "id": image_path.stem,
                "image_path": str(image_path),
                "mask_path": str(mask_path),
                "dataset": "ISIC",
                "class_name": "lesion",
            }
        )

    return samples


class ISICDataset(MedicalSegmentationDataset):

    def __init__(
        self,
        image_root,
        mask_root,
        transform=None,
    ):

        samples = build_isic_samples(
            image_root,
            mask_root,
        )

        super().__init__(
            samples=samples,
            transform=transform,
        )