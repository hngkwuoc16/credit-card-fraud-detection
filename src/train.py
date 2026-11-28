"""Huấn luyện model cuối cùng (MLP seed ensemble) và chọn ngưỡng — tái lập notebook 07.

Chạy:  python -m src.train            (≈ 4–5 phút trên CPU)
       python -m src.train --seeds 0 1 2 --review-cost 5

Đầu vào : data/processed/train.csv, val.csv  (tạo bằng python -m src.data)
Đầu ra  : models/mlp_ensemble.pt (+ mlp_ensemble_numpy.npz cho app), mlp_preprocessor.joblib, mlp_meta.json

Lưu ý: PyTorch không tái lập tuyệt đối giữa các máy/phiên bản ⇒ chạy lại sẽ ra trọng số hơi khác
so với model đã báo cáo trong README (kết quả trong README đến từ notebook 07–08).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

from src.evaluation import business_cost
from src.mlp import MLPConfig, predict_proba_ensemble, train_mlp
from src.preprocessing import build_preprocessor, load_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def choose_threshold(y, scores, amount, review_cost: float) -> float:
    """Ngưỡng làm tổng chi phí (kiểm tra + tiền mất do bỏ sót) nhỏ nhất. Gọi trên VAL, không bao giờ trên test."""
    thresholds = np.logspace(-5, 0, 400)
    costs = [business_cost(y, scores, amount, t, review_cost)["total_cost"] for t in thresholds]
    return float(thresholds[int(np.argmin(costs))])


def main(data_dir: Path, model_dir: Path, seeds: list[int], review_cost: float, scaler: str):
    X_train, y_train = load_split(data_dir / "train.csv")
    X_val, y_val = load_split(data_dir / "val.csv")

    # 15% train làm tập early stopping (val để dành cho chọn ngưỡng)
    X_fit, X_es, y_fit, y_es = train_test_split(
        X_train, y_train, test_size=0.15, stratify=y_train, random_state=42)
    prep = build_preprocessor(scaler).fit(X_fit)
    to_np = lambda X: prep.transform(X).to_numpy(dtype=np.float32)
    A_fit, A_es, A_val = to_np(X_fit), to_np(X_es), to_np(X_val)

    models, per_seed = [], []
    for seed in seeds:
        model, cfg = train_mlp(A_fit, y_fit.to_numpy(), A_es, y_es.to_numpy(), MLPConfig(seed=seed))
        score = average_precision_score(y_val, predict_proba_ensemble([model], A_val))
        models.append(model)
        per_seed.append(round(float(score), 4))
        print(f"seed {seed}: best epoch {cfg.history_best_epoch}/{len(cfg.history)}, val PR-AUC {score:.4f}")

    p_val = predict_proba_ensemble(models, A_val)
    threshold = choose_threshold(y_val, p_val, X_val["Amount"].to_numpy(), review_cost)
    base_cfg = MLPConfig()

    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dicts": [m.state_dict() for m in models],
                "config": {k: v for k, v in vars(base_cfg).items() if k != "history"},
                "n_features": A_fit.shape[1],
                "feature_names": list(prep.get_feature_names_out())},
               model_dir / "mlp_ensemble.pt")
    joblib.dump(prep, model_dir / "mlp_preprocessor.joblib")
    from src.export_numpy import export
    export(model_dir / "mlp_ensemble.pt", model_dir / "mlp_ensemble_numpy.npz")   # bản cho app (không cần torch)
    meta = {
        "model": f"MLP ensemble ({len(seeds)} seed, trung bình xác suất)",
        "architecture": f"{A_fit.shape[1]} → {' → '.join(map(str, base_cfg.hidden))} → 1, ReLU, dropout {base_cfg.dropout}",
        "seeds": seeds, "scaler": scaler,
        "val_pr_auc_ensemble": round(float(average_precision_score(y_val, p_val)), 4),
        "val_pr_auc_per_seed": per_seed,
        "threshold": threshold,
        "threshold_selection": f"tối thiểu chi phí trên val; REVIEW_COST={review_cost} USD/alert, FN mất đúng Amount",
        "torch_version": torch.__version__, "sklearn_version": sklearn.__version__,
    }
    (model_dir / "mlp_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "processed")
    parser.add_argument("--model-dir", type=Path, default=PROJECT_ROOT / "models")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--review-cost", type=float, default=3.0)
    parser.add_argument("--scaler", choices=["robust", "standard"], default="robust")
    args = parser.parse_args()
    main(args.data_dir, args.model_dir, args.seeds, args.review_cost, args.scaler)
