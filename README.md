# Medical Image Segmentation Framework

A PyTorch framework for 2D medical image segmentation across four public benchmarks: **BUSI** (breast ultrasound), **ISIC** (skin lesions), **Kvasir-SEG** (polyps) and **STARE** (retinal vessels).

> **Status: work in progress.** The data pipeline, models, losses and metrics are implemented and covered by smoke scripts. The training, evaluation and inference entry points (`train.py`, `evaluate.py`, `infer.py`) and the per-dataset configs are still placeholders.

## What's implemented

| Area | Files |
|---|---|
| Datasets | Loaders for BUSI, ISIC and Kvasir with a shared base class, manifests, dataset audits and augmentation transforms (`src/datasets/`) |
| Models | U-Net built from reusable encoder/decoder blocks, plus a model registry and factory (`src/models/`) |
| Losses | Dice and Dice + BCE (`src/losses/segmentation.py`) |
| Metrics | Segmentation metrics (`src/metrics/segmentation.py`) |
| Training utilities | Optimizer and scheduler builders, early stopping (`src/training/`) |

## Layout

```text
configs/            per-dataset configs (busi, isic, kvasir, stare)
scripts/            smoke tests for datasets and models
src/
  datasets/         loaders, manifests, audits, transforms
  models/           U-Net, blocks, factory
  losses/           segmentation losses
  metrics/          segmentation metrics
  training/         optimizer, scheduler, early stopping, trainer
train.py  evaluate.py  infer.py
```

## Data

Datasets are not included. Download them from their official sources and place them under `datasets/<name>/` (for example `datasets/busi/`).

## Quick check

```bash
python scripts/smoke_dataset.py
python scripts/smoke_model.py
```
