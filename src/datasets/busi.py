from __future__ import annotations

from pathlib import Path

from src.datasets.base_dataset import MedicalSegmentationDataset


BUSI_CLASSES = [
    "benign",
    "malignant",
    "normal",
]


def build_busi_samples(root: str | Path) -> list[dict]:
    root = Path(root)

    samples = []

    for class_name in BUSI_CLASSES:

        class_dir = root / class_name

        if not class_dir.exists():
            continue

        image_files = sorted(class_dir.glob("*.png"))

        for image_path in image_files:

            if "_mask" in image_path.stem:
                continue

            mask_path = image_path.with_name(
                image_path.stem + "_mask.png"
            )

            if not mask_path.exists():
                continue

            samples.append(
                {
                    "id": image_path.stem,
                    "image_path": str(image_path),
                    "mask_path": str(mask_path),
                    "dataset": "BUSI",
                    "class_name": class_name,
                }
            )

    return samples


class BUSIDataset(MedicalSegmentationDataset):

    def __init__(
        self,
        root,
        transform=None,
    ):
        samples = build_busi_samples(root)

        super().__init__(
            samples=samples,
            transform=transform,
        )