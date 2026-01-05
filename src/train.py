from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score

from src.dataset import CsvImageDataset
from src.models import build_mobilenet_v3_small, freeze_backbone
from src.utils import AvgMeter, apply_tag_to_path, device_from_args, ensure_dir, save_json, set_seed

@torch.no_grad()
def eval_simple(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device
) -> dict:
    model.eval()
    ys, ps = [], []
    for x, y, _paths in loader:
        x = x.to(device)
        logits = model(x)
        pred = logits.argmax(dim=1).cpu().tolist()
        ys.extend(y.tolist())
        ps.extend(pred)

    
    return {
        "acc": float(accuracy_score(ys, ps)),
        "f1": float(f1_score(ys, ps))
    }

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/splits.csv")
    ap.add_argument("--epochs", type=int, default=3)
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
    ap.add_argument("--pretrained", action="store_true", help="Usar pesos ImageNet (recomendado)")
    ap.add_argument("--freeze_backbone", action="store_true", help="Congela backbone e treina só o head")
    ap.add_argument("--tag", default="", help="Sufixo para nomear artefatos de saída (ckpt, métricas)")

    args = ap.parse_args()
    set_seed(args.seed)
    device = device_from_args(args.device)

    tfm_train = transforms.Compose(
        [
            transforms.Resize((args.img_size, args.img_size))
            ,transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),

        ]
    )

    tfm_eval = transforms.Compose(
        [
            transforms.Resize((args.img_size, args.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )

    train_ds = CsvImageDataset(args.csv, "train", tfm_train)
    val_ds = CsvImageDataset(args.csv, "val", tfm_eval)
    test_ds = CsvImageDataset(args.csv, "test", tfm_eval)

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=max(64, args.batch), shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=max(64, args.batch), shuffle=False, num_workers=0)

    model = build_mobilenet_v3_small(
        num_classes=2,
        pretrained=args.pretrained,
        variant=args.model,
    ).to(device)


    if args.freeze_backbone:
        freeze_backbone(model)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    ckpt_dir = ensure_dir("results/checkpoints")
    best_path = apply_tag_to_path(ckpt_dir / "best.pt", args.tag)
    best_val_acc = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_meter = AvgMeter()

        for x, y, _paths in tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}"):
            x = x.to(device)
            y = y.to(device)

            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()

            loss_meter.update(loss.item(), n=x.size(0))

        val_metrics = eval_simple(model, val_loader, device)
        row = {"epoch": epoch, "train_loss": loss_meter.avg, **val_metrics}
        history.append(row)

        print(
            f"epoch={epoch} train_loss={loss_meter.avg:.4f} "
            f"val_acc={val_metrics['acc']:.4f} val_f1={val_metrics['f1']:.4f}"
        )

        if val_metrics["acc"] > best_val_acc:
            best_val_acc = val_metrics["acc"]
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "args": vars(args),
                    "epoch": epoch,
                    "best_val_acc": float(best_val_acc),
                },
                best_path,
            )

    # Test com melhor checkpoint
    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    test_metrics = eval_simple(model, test_loader, device)

    out = {
        "checkpoint": str(best_path.as_posix()),
        "best_val_acc": float(best_val_acc),
        "test": test_metrics,
        "history": history,
        "tag": args.tag,
        "args": vars(args),
    }
    metrics_path = apply_tag_to_path(Path("results/metrics/train_eval.json"), args.tag)
    save_json(metrics_path, out)
    print(f"Saved: {metrics_path}")
    print("Test:", test_metrics)


if __name__ == "__main__":
    main()
