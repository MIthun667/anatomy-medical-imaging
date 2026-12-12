from __future__ import annotations

import csv
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def write_manifest(samples: list[dict], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ["id", "image_path", "mask_path", "dataset", "class_name"]

    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for sample in samples:
            writer.writerow({
                "id": sample.get("id", ""),
                "image_path": sample["image_path"],
                "mask_path": sample["mask_path"],
                "dataset": sample.get("dataset", ""),
                "class_name": sample.get("class_name", ""),
            })


def read_manifest(manifest_path: str | Path) -> list[dict]:
    manifest_path = Path(manifest_path)

    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    samples = []

    with manifest_path.open("r", newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            samples.append({
                "id": row["id"],
                "image_path": row["image_path"],
                "mask_path": row["mask_path"],
                "dataset": row["dataset"],
                "class_name": row["class_name"],
            })

    return samples


def find_images(root: str | Path) -> list[Path]:
    root = Path(root)

    if not root.exists():
        raise FileNotFoundError(f"Directory not found: {root}")

    return sorted([
        path for path in root.rglob("*")
        if path.is_file() and is_image_file(path)
    ])