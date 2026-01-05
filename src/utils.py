from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import torch

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def ensure_dir(p: str | Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p

def save_json(path: str | Path, obj: Dict[str, Any]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")

def load_json(path: str | Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))

def device_from_args(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    return torch.device(device)

def apply_tag_to_path(path: str | Path, tag: str | None) -> Path:
    """
    Append tag before the file extension. If tag is falsy, returns original path.
    Example: results/metrics/foo.json + tag=exp1 -> results/metrics/foo_exp1.json
    """
    if not tag:
        return Path(path)

    p = Path(path)
    if p.suffix:
        return p.with_name(f"{p.stem}_{tag}{p.suffix}")
    return p.with_name(f"{p.name}_{tag}")

@dataclass
class AvgMeter:
    total: float = 0.0
    count: int = 0

    def update(self, value: float, n:int = 1) -> None:
        self.total += float(value) * n
        self.count += int(n)

    @property
    def avg(self) -> float:
        return self.total / max(self.count, 1)
    
def chunked( xs: List[Any], n: int) -> Iterable[List[Any]]:
    for i in range(0, len(xs), n):
        yield xs[i: i + n]
