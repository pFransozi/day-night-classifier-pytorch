from __future__ import annotations

import argparse

from src.utils import load_json, save_json


def safe_load(path: str):
    try:
        return load_json(path)
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="results/metrics/baseline_brightness.json")
    ap.add_argument("--cnn_train", default="results/metrics/train_eval.json")
    ap.add_argument("--cnn_eval", default="results/metrics/eval_cnn.json")
    ap.add_argument("--lc", default="results/metrics/learning_curve.json")
    args = ap.parse_args()

    summary = {
        "baseline_brightness": safe_load(args.baseline),
        "cnn_train_eval": safe_load(args.cnn_train),
        "cnn_test_eval": safe_load(args.cnn_eval),
        "learning_curve": safe_load(args.lc),
    }

    save_json("results/metrics/summary.json", summary)
    print("Saved: results/metrics/summary.json")


if __name__ == "__main__":
    main()
