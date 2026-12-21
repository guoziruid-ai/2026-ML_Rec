from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class RatingDataset(Dataset):
    """In-memory dataset: all feature transforms happen before DataLoader."""

    def __init__(self, features: dict[str, np.ndarray], ratings=None):
        self.features = {
            name: torch.tensor(value, dtype=(torch.float32 if value.dtype.kind == "f" else torch.long))
            for name, value in features.items()
        }
        self.ratings = None if ratings is None else torch.tensor(ratings, dtype=torch.float32)
        self.length = len(next(iter(self.features.values())))

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        sample = {name: value[index] for name, value in self.features.items()}
        if self.ratings is not None:
            sample["rating"] = self.ratings[index]
        return sample
