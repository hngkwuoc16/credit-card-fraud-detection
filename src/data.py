"""Bước dữ liệu, tái lập đúng notebook 02: bỏ dòng trùng → chia stratified 60/20/20.

Chạy:  python -m src.data
Đầu vào : data/raw/creditcard.csv  (tải từ Kaggle, xem README)
Đầu ra  : data/processed/{train,val,test}.csv, split_meta.json
          app/sample_transactions.csv  (mẫu nhỏ từ TEST cho app demo — commit được lên GitHub)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.preprocessing import TARGET

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RANDOM_STATE = 42


def make_splits(raw_path: Path, out_dir: Path, test_size: float = 0.2, val_size: float = 0.2) -> dict:
    df_raw = pd.read_csv(raw_path)
    df = df_raw.drop_duplicates(keep="first").reset_index(drop=True)   # bỏ trùng TRƯỚC khi chia
    X, y = df.drop(columns=TARGET), df[TARGET]

    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=val_size / (1 - test_size), stratify=y_tmp, random_state=RANDOM_STATE)

    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"n_raw": len(df_raw), "n_after_dedup": len(df), "random_state": RANDOM_STATE,
            "strategy": "drop_duplicates → stratified random split 60/20/20", "sizes": {}, "n_fraud": {}}
    for name, Xs, ys in [("train", X_train, y_train), ("val", X_val, y_val), ("test", X_test, y_test)]:
        out = Xs.assign(**{TARGET: ys})
        out.index.name = "orig_index"
        out.to_csv(out_dir / f"{name}.csv")
        meta["sizes"][name], meta["n_fraud"][name] = len(out), int(ys.sum())
    (out_dir / "split_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def make_demo_sample(test_csv: Path, out_csv: Path, n_fraud: int = 15, n_normal: int = 185) -> pd.DataFrame:
    """Mẫu nhỏ lấy từ TEST (dữ liệu model chưa từng thấy) để app demo chạy được mà không cần dataset 150 MB."""
    test = pd.read_csv(test_csv, index_col="orig_index")
    sample = pd.concat([
        test[test[TARGET] == 1].sample(n_fraud, random_state=RANDOM_STATE),
        test[test[TARGET] == 0].sample(n_normal, random_state=RANDOM_STATE),
    ]).sample(frac=1, random_state=RANDOM_STATE)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(out_csv)
    return sample


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=PROJECT_ROOT / "data" / "raw" / "creditcard.csv")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "processed")
    args = parser.parse_args()

    meta = make_splits(args.raw, args.out)
    print(json.dumps(meta, indent=2))
    sample = make_demo_sample(args.out / "test.csv", PROJECT_ROOT / "app" / "sample_transactions.csv")
    print(f"Demo sample: {len(sample)} giao dịch ({int(sample[TARGET].sum())} fraud) → app/sample_transactions.csv")
