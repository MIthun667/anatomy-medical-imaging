from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def audit_dataset(dataset):

    total = len(dataset)

    print("=" * 60)
    print("DATASET AUDIT")
    print("=" * 60)
    print()

    print(f"Samples : {total}")

    missing_masks = 0
    empty_masks = 0

    heights = []
    widths = []

    foreground_pixels = 0
    total_pixels = 0

    for sample in dataset.samples:

        image_path = Path(sample["image_path"])
        mask_path = Path(sample["mask_path"])

        if not mask_path.exists():
            missing_masks += 1
            continue

        image = cv2.imread(str(image_path))

        mask = cv2.imread(
            str(mask_path),
            cv2.IMREAD_GRAYSCALE,
        )

        if image is None:
            continue

        if mask is None:
            continue

        h, w = image.shape[:2]

        heights.append(h)
        widths.append(w)

        binary = mask > 127

        if binary.sum() == 0:
            empty_masks += 1

        foreground_pixels += binary.sum()
        total_pixels += binary.size

    print(f"Missing masks : {missing_masks}")
    print(f"Empty masks   : {empty_masks}")

    print()

    print(
        f"Resolution range : "
        f"{min(heights)}x{min(widths)}"
        f" -> "
        f"{max(heights)}x{max(widths)}"
    )

    print()

    print(
        f"Foreground ratio : "
        f"{foreground_pixels / total_pixels:.4f}"
    )

    print("=" * 60)