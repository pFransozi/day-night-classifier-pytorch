from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}

def infer_label(p: Path) -> int | None:
    """
    Infer label by looking for a folder literally named \"day\" or \"night\".
    Walk from the file upwards to avoid matching generic names such as
    \"day_night_images\" that contain both substrings.
    """
    for part in reversed(p.parts):
        part = part.lower()
        if part == "day":
            return 0
        if part == "night":
            return 1
    return None

def infer_split(p: Path) -> str | None:
    s = p.as_posix().lower()

    if "/training/" in s or "/train/" in s:
        return "train"
    
    if "/test/" in s:
        return "test"
    
    if "/val" in s or "valid" in s:
        return "val"
    
    return None

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data_root",
        default="data/raw",
        help="Raíz onde está o dataset (default: data/raw)"
    )

    ap.add_argument(
        "--out_csv",
        default="data/splits.csv"
    )
    ap.add_argument(
        "--tag",
        default="",
        help="Sufixo para nomear o CSV gerado"
    )

    ap.add_argument(
        "--val_ratio",
        type=float,
        default=0.15,
        help="Percentual do train que vira val (se não existir val)"
    )

    ap.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = ap.parse_args()
    root = Path(args.data_root)

    if not root.exists():
        raise SystemExit(f"Pasta não encontrada: {root}")
    
    imgs = [
        p for p in root.rglob("*") 
        if p.is_file() and p.suffix.lower() in IMG_EXT
    ]

    rows = []
    for p in imgs:
        y = infer_label(p)
        sp = infer_split(p)

        if y is None or sp is None:
            continue

        rows.append(
            {
                "path": p.as_posix(),
                "label": int(y),
                "label_name": "night" if y == 1 else "day",
                "split":sp
            }
        )

    if not rows:
        raise SystemExit(
            "Não encontrei imagens rotuláveis. Garanta que existam pastas day/night e training/test no caminho."
        )
    
    df = pd.DataFrame(rows)

    if (df["split"] == "val").sum() == 0:
        train_df = df[df["split"] == "train"].copy().reset_index(drop=True)
        test_df = df[df["split"] == "test"].copy().reset_index(drop=True)

        if len(train_df) < 10:
            raise SystemExit("Muito poucos exemplos em train para criar validação")
        
        train_idx, val_idx = train_test_split(
            train_df.index,
            test_size=args.val_ratio,
            random_state=args.seed,
            shuffle=True,
            stratify=train_df["label"]
        )

        train_df.loc[val_idx, "split"] = "val"

        df = pd.concat([train_df, test_df], ignore_index=True)

    df = df.sample(frac=1.0
                , random_state=args.seed)\
                .reset_index(drop=True)

    out = Path(args.out_csv)
    if args.tag:
        out = out.with_name(f"{out.stem}_{args.tag}{out.suffix}")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    print(f"Saved: {out} | rows={len(df)}")
    print(df.groupby(["split", "label_name"]).size())

if __name__ == "__main__":
    main()    
