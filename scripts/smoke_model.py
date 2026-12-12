#!/usr/bin/env python3

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models import build_model


def count_parameters(model):

    total = sum(p.numel() for p in model.parameters())

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    return total, trainable


def print_feature_shapes(title, features):

    print(title)

    for i, feature in enumerate(features):

        print(
            f"  [{i}] "
            f"{tuple(feature.shape)}"
        )

    print()


def main():

    print("=" * 80)
    print("SEGMENTATION MODEL SMOKE TEST")
    print("=" * 80)
    print()

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Device : {device}")
    print()

    model = build_model(
        model_name="unet",
        in_channels=3,
        num_classes=1,
        base_channels=32,
    )

    model = model.to(device)

    total_params, trainable_params = count_parameters(model)

    print(f"Total parameters     : {total_params:,}")
    print(f"Trainable parameters : {trainable_params:,}")
    print()

    x = torch.randn(
        2,
        3,
        256,
        256,
        device=device,
    )

    start = time.time()

    outputs = model(x)

    elapsed = time.time() - start

    logits = outputs["logits"]

    encoder_features = outputs["encoder_features"]

    decoder_features = outputs["decoder_features"]

    print(f"Forward time : {elapsed:.4f} sec")
    print()

    print(f"Input shape  : {tuple(x.shape)}")
    print(f"Output shape : {tuple(logits.shape)}")
    print()

    print_feature_shapes(
        "Encoder features",
        encoder_features,
    )

    print_feature_shapes(
        "Decoder features",
        decoder_features,
    )

    prediction = model.predict(x)

    print(
        "Prediction shape :",
        tuple(prediction.shape),
    )

    print()

    print(
        "Prediction unique values :",
        torch.unique(prediction).tolist(),
    )

    print()

    target = torch.rand_like(logits)

    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits,
        target,
    )

    loss.backward()

    print(f"Backward pass : OK")
    print(f"Loss          : {loss.item():.6f}")
    print()

    grad_sum = 0.0

    grad_count = 0

    for parameter in model.parameters():

        if parameter.grad is not None:

            grad_sum += parameter.grad.abs().mean().item()

            grad_count += 1

    if grad_count > 0:

        print(
            "Average gradient :",
            grad_sum / grad_count,
        )

    print()

    if torch.cuda.is_available():

        memory = (
            torch.cuda.max_memory_allocated()
            / 1024 ** 2
        )

        print(
            f"Peak GPU memory : {memory:.2f} MB"
        )

        print()

    print("=" * 80)
    print("MODEL SMOKE TEST PASSED")
    print("=" * 80)


if __name__ == "__main__":
    main()