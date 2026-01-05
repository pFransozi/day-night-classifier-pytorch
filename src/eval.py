from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch

from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image

from src.dataset import CsvImageDataset
from src.models import build_mobilenet_v3_small
from src.utils import apply_tag_to_path, device_from_args, ensure_dir, save_json

@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[List[int], List[int], List[str], List[float]]:
    model.eval()
    ys, ps, paths, confs = [], [], [], []
    for x, y, p in loader:
        x = x.to(device)
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
        pred = probs.argmax(dim=1)
        conf = probs.max(dim=1).values

        ys.extend(y.tolist())
        ps.extend(pred.cpu().tolist())
        paths.extend(list(p))
        confs.extend(conf.cpu().tolist())

    return ys, ps, paths, confs

def plot_confusion(cm: np.ndarray, out_path: str, title: str) -> None:
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.imshow(cm, interpolation="nearest")
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["day", "night"])
    ax.set_yticklabels(["day", "night"])

    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    ensure_dir(Path(out_path).parent)
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)

def save_error_grid(error_items: List[Tuple[str, int, int, float]], out_path: str, max_items: int = 25) -> None:
    # error_items: (path, y_true, y_pred, conf)
    items = error_items[:max_items]
    if not items:
        return

    cols = 5
    rows = int(np.ceil(len(items) / cols))
    fig = plt.figure(figsize=(cols * 3, rows * 3))

    for i, (path, yt, yp, conf) in enumerate(items):
        ax = fig.add_subplot(rows, cols, i + 1)
        img = Image.open(path).convert("RGB")
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(f"T={ 'night' if yt==1 else 'day'} | P={ 'night' if yp==1 else 'day'}\nconf={conf:.2f}", fontsize=9)

    ensure_dir(Path(out_path).parent)
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/splits.csv")
    ap.add_argument("--ckpt", default="results/checkpoints/best.pt")
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="auto")
    ap.add_argument(
        "--model",
        default="torchvision",
        choices=["torchvision", "scratch"],
        help="Escolhe MobileNetV3 do torchvision ou implementação scratch",
    )
    ap.add_argument("--pretrained", action="store_true", help="(não necessário aqui, pois carregamos checkpoint)")
    ap.add_argument("--tag", default="", help="Sufixo para artefatos de saída (métricas/figuras)")
    args = ap.parse_args()

    device = device_from_args(args.device)

    tfm = transforms.Compose(
        [
            transforms.Resize((args.img_size, args.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )

    test_ds = CsvImageDataset(args.csv, "test", tfm)
    test_loader = DataLoader(test_ds
                             , batch_size=args.batch
                             ,shuffle=False, num_workers=0)


    model = build_mobilenet_v3_small(num_classes=2, pretrained=False, variant=args.model)

    ckpt = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model = model.to(device)

    ys, ps, paths, confs = predict(model, test_loader, device)

    acc = float(accuracy_score(ys, ps))
    f1 = float(f1_score(ys, ps, zero_division=0))
    cm = confusion_matrix(ys, ps, labels=[0, 1])

    # Erros ordenados por confiança (mais “confiantes e errados” primeiro)
    errors = []
    for y, p, path, conf in zip(ys, ps, paths, confs):
        if y != p:
            errors.append((path, int(y), int(p), float(conf)))
    errors.sort(key=lambda t: t[3], reverse=True)

    out = {
        "acc": acc,
        "f1": f1,
        "confusion_matrix": cm.tolist(),
        "n_test": len(ys),
        "n_errors": len(errors),
        "tag": args.tag,
        "top_errors": [
            {"path": e[0], "y_true": e[1], "y_pred": e[2], "conf": e[3]} for e in errors[:25]
        ],
    }
    metrics_path = apply_tag_to_path(Path("results/metrics/eval_cnn.json"), args.tag)
    save_json(metrics_path, out)

    confusion_path = apply_tag_to_path(Path("results/figures/confusion_cnn.png"), args.tag)
    errors_path = apply_tag_to_path(Path("results/figures/errors_cnn.png"), args.tag)
    plot_confusion(cm, confusion_path, "CNN (MobileNetV3) Confusion Matrix")
    save_error_grid(errors, errors_path, max_items=25)

    print(f"Saved: {metrics_path}")
    print(f"Saved: {confusion_path}")
    print(f"Saved: {errors_path}")
    print(f"acc={acc:.4f} f1={f1:.4f} errors={len(errors)}")

if __name__ == "__main__":
    main()
