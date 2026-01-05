from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from src.dataset import CsvImageDataset
from src.models import build_mobilenet_v3_small, freeze_backbone
from src.utils import apply_tag_to_path, device_from_args, ensure_dir, save_json, set_seed


@torch.no_grad()
def eval_acc(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    ys, ps = [], []
    for x, y, _paths in loader:
        x = x.to(device)
        logits = model(x)
        pred = logits.argmax(dim=1).cpu().tolist()
        ys.extend(y.tolist())
        ps.extend(pred)
    return float(accuracy_score(ys, ps))


def train_for_size(
    base_csv: str,
    size: int,
    epochs: int,
    lr: float,
    batch: int,
    img_size: int,
    seed: int,
    device: torch.device,
    pretrained: bool,
    freeze: bool,
    variant: str,
) -> Dict[str, float]:
    df = pd.read_csv(base_csv)

    train_df = df[df["split"] == "train"].copy().reset_index(drop=True)
    val_df = df[df["split"] == "val"].copy().reset_index(drop=True)
    test_df = df[df["split"] == "test"].copy().reset_index(drop=True)

    # amostra estratificada do train
    if size < len(train_df):
        idx, _ = train_test_split(
            train_df.index,
            train_size=size,
            random_state=seed,
            shuffle=True,
            stratify=train_df["label"],
        )
        train_df = train_df.loc[idx].reset_index(drop=True)

    tmp_csv = Path("results/metrics/_tmp_subset.csv")
    ensure_dir(tmp_csv.parent)
    merged = pd.concat([train_df.assign(split="train"), val_df, test_df], ignore_index=True)
    merged.to_csv(tmp_csv, index=False)

    tfm_train = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    tfm_eval = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )

    train_ds = CsvImageDataset(str(tmp_csv), "train", tfm_train)
    val_ds = CsvImageDataset(str(tmp_csv), "val", tfm_eval)
    test_ds = CsvImageDataset(str(tmp_csv), "test", tfm_eval)

    train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=max(64, batch), shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=max(64, batch), shuffle=False, num_workers=0)

    model = build_mobilenet_v3_small(
        num_classes=2, pretrained=pretrained, variant=variant
    ).to(device)
    if freeze:
        freeze_backbone(model)
        params = [p for p in model.parameters() if p.requires_grad]
    else:
        params = model.parameters()

    opt = torch.optim.AdamW(params, lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    best_val = -1.0
    best_state = None

    for _ep in range(epochs):
        model.train()
        for x, y, _paths in train_loader:
            x = x.to(device)
            y = y.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()

        v = eval_acc(model, val_loader, device)
        if v > best_val:
            best_val = v
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    test_acc = eval_acc(model, test_loader, device)
    return {"val_acc": float(best_val), "test_acc": float(test_acc), "n_train_used": int(len(train_ds))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/splits.csv")
    ap.add_argument("--sizes", nargs="+", type=int, default=[50, 100, 200, 500, 1000])
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    ap.add_argument(
        "--model",
        default="torchvision",
        choices=["torchvision", "scratch"],
        help="Escolhe MobileNetV3 do torchvision ou implementação scratch",
    )
    ap.add_argument("--pretrained", action="store_true")
    ap.add_argument("--freeze_backbone", action="store_true")
    ap.add_argument("--tag", default="", help="Sufixo para artefatos (métricas/figura)")
    args = ap.parse_args()

    set_seed(args.seed)
    device = device_from_args(args.device)

    results: List[Dict[str, float]] = []
    for s in args.sizes:
        r = train_for_size(
            base_csv=args.csv,
            size=s,
            epochs=args.epochs,
            lr=args.lr,
            batch=args.batch,
            img_size=args.img_size,
            seed=args.seed,
            device=device,
            pretrained=args.pretrained,
            freeze=args.freeze_backbone,
            variant=args.model,
        )
        r["size"] = int(s)
        results.append(r)
        print(f"size={s} -> val_acc={r['val_acc']:.4f} test_acc={r['test_acc']:.4f} n_train_used={r['n_train_used']}")

    out = {"args": vars(args), "results": results, "tag": args.tag}
    metrics_path = apply_tag_to_path(Path("results/metrics/learning_curve.json"), args.tag)
    save_json(metrics_path, out)

    # Plot
    sizes = [r["size"] for r in results]
    test_accs = [r["test_acc"] for r in results]
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.plot(sizes, test_accs, marker="o")
    ax.set_title("Learning Curve (Test Accuracy vs Train Size)")
    ax.set_xlabel("Train Size (samples)")
    ax.set_ylabel("Test Accuracy")
    ensure_dir("results/figures")
    fig_path = apply_tag_to_path(Path("results/figures/learning_curve.png"), args.tag)
    fig.savefig(fig_path, bbox_inches="tight", dpi=150)
    plt.close(fig)

    print(f"Saved: {metrics_path}")
    print(f"Saved: {fig_path}")


if __name__ == "__main__":
    main()
