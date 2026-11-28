"""Hàm tạo model, viết sao cho chạy được trên cả scikit-learn cũ (< 1.8) và mới (>= 1.8).

Từ sklearn 1.8, `LogisticRegression(penalty=...)` bị deprecated: loại phạt được chọn qua `l1_ratio`
(0 = L2, 1 = L1). Hàm `make_logreg` che sự khác biệt này để phần còn lại của project không phải quan tâm.
"""
from __future__ import annotations

import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.preprocessing import build_preprocessor

SKLEARN_VERSION = tuple(int(part) for part in sklearn.__version__.split(".")[:2])
_PENALTY_VIA_L1_RATIO = SKLEARN_VERSION >= (1, 8)


def make_logreg(penalty: str = "l2", C: float = 1.0, class_weight=None) -> LogisticRegression:
    """LogisticRegression với L1 hoặc L2.

    solver="liblinear": hỗ trợ cả L1 lẫn L2, nhanh với bài toán nhị phân cỡ vừa (~3 giây / lần fit ở đây).
        "lbfgs" không hỗ trợ L1; "saga" hỗ trợ nhưng hội tụ rất chậm trên dữ liệu đuôi dài này.
    intercept_scaling=10: liblinear coi intercept như một feature hằng và PHẠT nó cùng với w.
        Intercept ở bài này ≈ −8.5 (vì fraud rất hiếm); tăng intercept_scaling làm phần phạt lên intercept
        nhỏ đi, để regularization chủ yếu tác động lên các hệ số feature như lý thuyết.
    """
    if penalty not in ("l1", "l2"):
        raise ValueError(f"penalty phải là 'l1' hoặc 'l2', nhận được {penalty!r}")
    kwargs = dict(C=C, class_weight=class_weight, solver="liblinear",
                  intercept_scaling=10, max_iter=2000)
    if _PENALTY_VIA_L1_RATIO:
        kwargs["l1_ratio"] = 1.0 if penalty == "l1" else 0.0
    else:
        kwargs["penalty"] = penalty
    return LogisticRegression(**kwargs)


def penalty_of(clf: LogisticRegression) -> str:
    """Đọc ngược loại phạt từ một LogisticRegression (dùng khi tổng hợp kết quả GridSearch)."""
    if _PENALTY_VIA_L1_RATIO:
        return "l1" if clf.get_params().get("l1_ratio") == 1.0 else "l2"
    return clf.get_params()["penalty"]


def make_logreg_pipeline(penalty: str = "l2", C: float = 1.0, class_weight=None,
                         scaler: str = "robust") -> Pipeline:
    return Pipeline([
        ("prep", build_preprocessor(scaler=scaler)),
        ("clf", make_logreg(penalty=penalty, C=C, class_weight=class_weight)),
    ])
