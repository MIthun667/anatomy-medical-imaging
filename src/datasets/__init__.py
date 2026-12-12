from .builder import build_dataset

from .busi import BUSIDataset
from .isic import ISICDataset
from .kvasir import KvasirDataset

__all__ = [
    "build_dataset",
    "BUSIDataset",
    "ISICDataset",
    "KvasirDataset",
    "STAREDataset",
]