"""Suy luận: nạp model đã train và chấm điểm giao dịch mới.

Dùng trong Python:
    from src.predict import FraudDetector
    detector = FraudDetector.load("models")
    result = detector.predict(df)          # df có các cột Time, V1..V28, Amount

Dùng từ dòng lệnh:
    python -m src.predict path/to/transactions.csv --out scored.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.preprocessing import AMOUNT_COL, PCA_COLS, TIME_COL

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_COLUMNS = [TIME_COL, *PCA_COLS, AMOUNT_COL]


class NumpyMLPEnsemble:
    """Forward pass của MLP ensemble bằng NumPy (không cần PyTorch khi chạy app).

    Mỗi model: x → [Linear → ReLU] × (L−1) → Linear → sigmoid. Dropout không hoạt động khi dự đoán nên bỏ qua.
    Trọng số được xuất từ file .pt bằng `python -m src.export_numpy`.
    """

    def __init__(self, npz_path: Path):
        data = np.load(npz_path)
        self.models = []
        for m in range(int(data["n_models"])):
            n_layers = int(data[f"m{m}_n_layers"])
            self.models.append([(data[f"m{m}_W{i}"], data[f"m{m}_b{i}"]) for i in range(n_layers)])

    @staticmethod
    def _forward(layers, X: np.ndarray) -> np.ndarray:
        h = X
        for i, (W, b) in enumerate(layers):
            h = h @ W + b
            if i < len(layers) - 1:
                h = np.maximum(h, 0.0)                     # ReLU
        logit = h[:, 0]
        return 1.0 / (1.0 + np.exp(-np.clip(logit, -60, 60)))   # sigmoid ổn định số học

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.mean([self._forward(layers, X) for layers in self.models], axis=0)


class FraudDetector:
    def __init__(self, models, preprocessor, threshold: float, meta: dict):
        self.models, self.preprocessor, self.threshold, self.meta = models, preprocessor, threshold, meta

    @classmethod
    def load(cls, model_dir: Path | str = PROJECT_ROOT / "models") -> "FraudDetector":
        model_dir = Path(model_dir)
        meta = json.loads((model_dir / "mlp_meta.json").read_text())
        return cls(models=NumpyMLPEnsemble(model_dir / "mlp_ensemble_numpy.npz"),
                   preprocessor=joblib.load(model_dir / "mlp_preprocessor.joblib"),
                   threshold=float(meta["threshold"]), meta=meta)

    def _validate(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Thiếu cột: {missing}")
        X = df[REQUIRED_COLUMNS].astype(float)
        if X.isna().any().any():
            raise ValueError("Dữ liệu có giá trị thiếu (NaN) — model không được train để xử lý trường hợp này")
        if (X[AMOUNT_COL] < 0).any():
            raise ValueError("Amount âm — không hợp lệ")
        return X

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = self._validate(df)
        return self.models.predict_proba(self.preprocessor.transform(X).to_numpy(dtype=np.float32))

    def predict(self, df: pd.DataFrame, threshold: float | None = None) -> pd.DataFrame:
        thr = self.threshold if threshold is None else threshold
        proba = self.predict_proba(df)
        return pd.DataFrame({"fraud_probability": proba, "flagged": proba >= thr}, index=df.index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", type=Path, help="CSV có các cột Time, V1..V28, Amount")
    parser.add_argument("--model-dir", type=Path, default=PROJECT_ROOT / "models")
    parser.add_argument("--threshold", type=float, default=None, help="mặc định: ngưỡng đã chọn trên val")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    detector = FraudDetector.load(args.model_dir)
    df = pd.read_csv(args.csv)
    scored = df.join(detector.predict(df, args.threshold))
    print(f"{len(scored):,} giao dịch | gắn cờ {int(scored['flagged'].sum()):,} "
          f"(ngưỡng {args.threshold or detector.threshold:.4f})")
    if args.out:
        scored.to_csv(args.out, index=False)
        print("Đã lưu:", args.out)
