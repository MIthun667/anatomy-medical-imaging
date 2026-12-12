#!/usr/bin/env python3

from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import build_dataset
from src.datasets.audit import audit_dataset


DATASETS = {
    "busi": {
        "root": PROJECT_ROOT
        / "datasets"
        / "busi"
        / "Dataset_BUSI"
        / "Dataset_BUSI_with_GT",
    },
    "isic": {
        "image_root": PROJECT_ROOT
        / "datasets"
        / "isic"
        / "ISBI2016_ISIC_Part1_Training_Data",
        "mask_root": PROJECT_ROOT
        / "datasets"
        / "isic"
        / "ISBI2016_ISIC_Part1_Training_GroundTruth",
    },
    "kvasir": {
        "root": PROJECT_ROOT
        / "datasets"
        / "kvasir"
        / "kvasir-seg"
        / "Kvasir-SEG",
    },
}


def print_tensor_statistics(name, tensor):
    print(f"{name}")
    print(f"  shape : {tuple(tensor.shape)}")
    print(f"  dtype : {tensor.dtype}")
    print(f"  min   : {tensor.min().item():.4f}")
    print(f"  max   : {tensor.max().item():.4f}")
    print()


def run_dataset(name, kwargs):

    print("=" * 80)
    print(name.upper())
    print("=" * 80)

    dataset = build_dataset(
        name=name,
        **kwargs,
    )

    print(f"Samples : {len(dataset)}")
    print()

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0,
    )

    batch = next(iter(loader))

    images = batch["image"]
    masks = batch["mask"]

    print_tensor_statistics("Images", images)
    print_tensor_statistics("Masks", masks)

    unique_values = torch.unique(masks)

    print("Unique mask values:")
    print(unique_values.tolist())
    print()

    if torch.isnan(images).any():
        raise RuntimeError("NaN detected inside image tensor.")

    if torch.isnan(masks).any():
        raise RuntimeError("NaN detected inside mask tensor.")

    audit_dataset(dataset)

    print()
    print("✓ DATASET PASSED")
    print()


def main():

    print()
    print("=" * 80)
    print("MEDICAL SEGMENTATION DATASET SMOKE TEST")
    print("=" * 80)
    print()

    failures = []

    for dataset_name, kwargs in DATASETS.items():

        try:

            run_dataset(
                dataset_name,
                kwargs,
            )

        except Exception as e:

            failures.append(dataset_name)

            print()
            print(f"FAILED : {dataset_name}")
            print(e)
            print()

    print("=" * 80)

    if len(failures) == 0:

        print("ALL DATASETS PASSED")

    else:

        print("FAILED DATASETS")

        for name in failures:
            print(f" - {name}")

    print("=" * 80)


if __name__ == "__main__":
    main()