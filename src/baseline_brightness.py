from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from src.utils import apply_tag_to_path, ensure_dir, save_json

def luminance_mean(path:str) -> float:
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img).astype(np.float32) / 255.0
    lum = 0.299 * arr[...,0]\
          + 0.587 * arr[..., 1]\
          + 0.114 * arr[..., 2]
    
    return float(lum.mean())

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
    items = error_items[:max_items]
    if not items:
        return

    cols = 5
    rows = int(np.ceil(len(items) / cols))
    fig = plt.figure(figsize=(cols * 3, rows * 3))

    for i, (path, yt, yp, score) in enumerate(items):
        ax = fig.add_subplot(rows, cols, i + 1)
        img = Image.open(path).convert("RGB")
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(f"T={ 'night' if yt==1 else 'day'} | P={ 'night' if yp==1 else 'day'}\nscore={score:.3f}", fontsize=9)

    ensure_dir(Path(out_path).parent)
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/splits.csv")
    ap.add_argument("--n_thresholds", type=int, default=200)
    ap.add_argument("--tag", default="", help="Sufixo para artefatos (métricas/figuras)")
    args = ap.parse_args()

    df = pd.read_csv(args.csv).copy()
    df["lum"] = [luminance_mean(p) for p in df["path"]]

    val = df[df["split"] == "val"].copy()
    test = df[df["split"] == "test"].copy()

    # Busca threshold no val maximizando accuracy
    ts = np.linspace(val["lum"].min(), val["lum"].max(), args.n_thresholds)

    best_t = None
    best_acc = -1.0
    for t in ts:
        pred = (val["lum"] < t).astype(int)  # mais escuro => night (1)
        acc = accuracy_score(val["label"], pred)
        if acc > best_acc:
            best_acc = float(acc)
            best_t = float(t)

    test_pred = (test["lum"] < best_t).astype(int)
    acc_test = float(accuracy_score(test["label"], test_pred))
    f1_test = float(f1_score(test["label"], test_pred))
    cm = confusion_matrix(test["label"], test_pred)

    # Erros “mais confiantes”: distância do threshold
    errors = []
    for path, y, lum in zip(test["path"], test["label"], test["lum"]):
        yp = int(lum < best_t)
        if yp != int(y):
            score = float(abs(lum - best_t))  # quanto mais longe, mais “confiante”
            errors.append((path, int(y), yp, score))
    errors.sort(key=lambda t: t[3], reverse=True)

    out = {
        "threshold": best_t,
        "val_acc": best_acc,
        "test_acc": acc_test,
        "test_f1": f1_test,
        "confusion_matrix": cm.tolist(),
        "n_test": int(len(test)),
        "n_errors": int(len(errors)),
        "tag": args.tag,
        "top_errors": [
            {"path": e[0], "y_true": e[1], "y_pred": e[2], "score": e[3]} for e in errors[:25]
        ],
    }

    metrics_path = apply_tag_to_path(Path("results/metrics/baseline_brightness.json"), args.tag)
    confusion_path = apply_tag_to_path(Path("results/figures/confusion_brightness.png"), args.tag)
    errors_path = apply_tag_to_path(Path("results/figures/errors_brightness.png"), args.tag)

    save_json(metrics_path, out)
    plot_confusion(cm, confusion_path, "Baseline (Brightness) Confusion Matrix")
    save_error_grid(errors, errors_path, max_items=25)

    print(f"Saved: {metrics_path}")
    print(f"Saved: {confusion_path}")
    print(f"Saved: {errors_path}")
    print(f"val_acc={best_acc:.4f} test_acc={acc_test:.4f} test_f1={f1_test:.4f}")


if __name__ == "__main__":
    main()
