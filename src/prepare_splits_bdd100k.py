from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

DAY = 0
NIGHT = 1


def load_json_list(p: Path) -> list[dict]:
    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(f"JSON não é lista: {p}")

    return data


def build_name_to_path(images_dir: Path) -> Tuple[Dict[str, Path], List[Tuple[str, Path, Path]]]:
    """Map image filename to its path, keeping first occurrence if duplicated."""
    mapping: Dict[str, Path] = {}
    duplicates: List[Tuple[str, Path, Path]] = []

    for img in images_dir.rglob("*.jpg"):
        name = img.name
        if name in mapping:
            duplicates.append((name, mapping[name], img))
            continue
        mapping[name] = img

    return mapping, duplicates


def extract_rows(entries: list[dict], name_to_path: Dict[str, Path], split_name: str) -> Tuple[List[dict], dict]:
    rows: List[dict] = []
    stats = defaultdict(int)
    missing_paths: List[str] = []

    for e in entries:
        stats["total"] += 1
        name = e.get("name")
        attrs = e.get("attributes", {}) or {}
        tod = attrs.get("timeofday")

        if tod not in ("daytime", "night"):
            stats["skipped_time"] += 1
            continue  # descarta dawn, dusk e undefined

        if not name:
            stats["missing_name"] += 1
            continue

        path = name_to_path.get(name)
        if path is None:
            missing_paths.append(name)
            continue

        label = DAY if tod == "daytime" else NIGHT
        rows.append(
            {
                "path": path.as_posix(),
                "label": int(label),
                "label_name": "day" if label == DAY else "night",
                "split": split_name,
            }
        )

    stats["missing_paths"] = len(missing_paths)
    if missing_paths:
        stats["missing_paths_examples"] = missing_paths[:5]
    return rows, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_dir", default="data/raw/bdd100k/images")
    ap.add_argument(
        "--labels_train",
        default="data/raw/bdd100k/labels/bdd100k_labels_images_train.json",
    )
    ap.add_argument(
        "--labels_val",
        default="data/raw/bdd100k/labels/bdd100k_labels_images_val.json",
    )
    ap.add_argument("--out_csv", default="data/splits_bdd100k.csv")
    ap.add_argument("--val_ratio", type=float, default=0.1, help="Frac. do train usada como val")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="", help="Sufixo para nomear o CSV gerado")
    args = ap.parse_args()

    images_dir = Path(args.images_dir)
    if not images_dir.exists():
        raise SystemExit(f"Pasta de imagens não encontrada: {images_dir}")

    name_to_path, duplicates = build_name_to_path(images_dir)
    print(f"Indexadas {len(name_to_path)} imagens (duplicados ignorados: {len(duplicates)})")

    train_entries = load_json_list(Path(args.labels_train))
    val_entries = load_json_list(Path(args.labels_val))

    train_rows_raw, train_stats = extract_rows(train_entries, name_to_path, split_name="train")
    val_rows, val_stats = extract_rows(val_entries, name_to_path, split_name="test")  # usamos val oficial como teste

    if not train_rows_raw:
        raise SystemExit("Nenhuma imagem elegível encontrada no train.")

    df_train = pd.DataFrame(train_rows_raw)
    if args.val_ratio <= 0 or args.val_ratio >= 1:
        train_df = df_train
        val_df = pd.DataFrame(columns=df_train.columns)
    else:
        train_idx, val_idx = train_test_split(
            df_train.index,
            test_size=args.val_ratio,
            random_state=args.seed,
            shuffle=True,
            stratify=df_train["label"],
        )
        train_df = df_train.loc[train_idx].copy()
        val_df = df_train.loc[val_idx].copy()
        val_df["split"] = "val"

    df_test = pd.DataFrame(val_rows)
    df = pd.concat([train_df, val_df, df_test], ignore_index=True)
    df = df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    out = Path(args.out_csv)
    if args.tag:
        out = out.with_name(f"{out.stem}_{args.tag}{out.suffix}")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    print(f"Saved: {out} | rows={len(df)}")
    print(df.groupby(["split", "label_name"]).size())
    print(f"Treino: total={train_stats['total']} skipped_time={train_stats['skipped_time']} missing_paths={train_stats['missing_paths']}")
    print(f"Val/test: total={val_stats['total']} skipped_time={val_stats['skipped_time']} missing_paths={val_stats['missing_paths']}")
    if val_stats.get("missing_paths_examples"):
        print(f"Exemplos de nomes sem arquivo: {val_stats['missing_paths_examples']}")


if __name__ == "__main__":
    main()
