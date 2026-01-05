from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

@dataclass
class Sample:
    path: str
    label: int
    split: str

class CsvImageDataset(Dataset):
    def __init__(self, csv_path: str, split: str, transform:None):
        df = pd.read_csv(csv_path)
        df = df[df["split"] == split].reset_index(drop=True)

        self.samples: List[Sample] = [
            Sample(path=row["path"], label=int(row["label"]), split=row["split"])
            for _, row in df.iterrows()
        ]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx:int) -> Tuple[torch.Tensor, int, str]:
        s = self.samples[idx]
        img = Image.open(s.path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)

        return img, s.label, s.path