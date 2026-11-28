"""Các hàm đánh giá dùng chung cho mọi model (bước 5 → 8).

Nguyên tắc: tách 2 loại metric
- Metric KHÔNG phụ thuộc ngưỡng (PR-AUC, ROC-AUC): đo khả năng XẾP HẠNG — fraud có được chấm điểm
  cao hơn normal không. Dùng để so sánh model.
- Metric PHỤ THUỘC ngưỡng (precision, recall, F1, confusion matrix): đo QUYẾT ĐỊNH cuối cùng
  sau khi chọn ngưỡng. Ngưỡng phải được chọn trên validation, không bao giờ trên test.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_scores(y_true, y_score, threshold: float = 0.5) -> dict:
    """Tính đủ bộ metric cho một vector điểm số (xác suất fraud) tại một ngưỡng."""
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "PR_AUC": average_precision_score(y_true, y_score),
        "ROC_AUC": roc_auc_score(y_true, y_score),
        "threshold": threshold,
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "F2": fbeta_score(y_true, y_pred, beta=2, zero_division=0),  # F2: coi recall quan trọng gấp đôi precision
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
        "alerts": int(tp + fp),   # số giao dịch bị gắn cờ = khối lượng việc của đội kiểm tra thủ công
    }


def bootstrap_pr_auc_diff(y_true, score_a, score_b, n_boot: int = 1000, seed: int = 42) -> dict:
    """Paired bootstrap: PR-AUC(a) - PR-AUC(b) có khác 0 thật không, hay chỉ do nhiễu?

    'Paired' = cả 2 model được đánh giá trên CÙNG một mẫu bootstrap mỗi lần, nên nhiễu do chọn mẫu
    triệt tiêu một phần và khoảng tin cậy hẹp hơn so với bootstrap riêng từng model.
    """
    rng = np.random.default_rng(seed)
    y_true, score_a, score_b = map(np.asarray, (y_true, score_a, score_b))
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y_true[idx].sum() == 0:   # mẫu không có fraud nào thì PR-AUC không xác định
            continue
        diffs.append(average_precision_score(y_true[idx], score_a[idx])
                     - average_precision_score(y_true[idx], score_b[idx]))
    diffs = np.array(diffs)
    return {"diff_mean": diffs.mean(),
            "ci95_low": np.percentile(diffs, 2.5),
            "ci95_high": np.percentile(diffs, 97.5)}


def business_cost(y_true, y_score, amount, threshold: float, review_cost: float) -> dict:
    """Chi phí vận hành tại một ngưỡng, theo 2 giả định đơn giản (có thể thay):

    - Mỗi giao dịch bị gắn cờ (alert) tốn `review_cost` USD công kiểm tra thủ công (cả TP lẫn FP).
    - Mỗi fraud bị bỏ sót (FN) làm mất đúng số tiền của giao dịch đó (`amount`).
    Fraud bắt được (TP) coi như chặn kịp, không mất tiền.
    """
    y_true, y_score, amount = map(np.asarray, (y_true, y_score, amount))
    flagged = y_score >= threshold
    missed = (y_true == 1) & ~flagged
    review = review_cost * flagged.sum()
    loss = amount[missed].sum()
    return {"threshold": threshold, "alerts": int(flagged.sum()), "missed_fraud": int(missed.sum()),
            "review_cost": review, "fraud_loss": loss, "total_cost": review + loss}


def plot_pr_curves(ax, y_true, scores: dict, floor: float | None = None):
    """Vẽ nhiều đường Precision–Recall trên cùng một trục. scores = {tên: vector điểm}."""
    for name, s in scores.items():
        p, r, _ = precision_recall_curve(y_true, s)
        ax.plot(r, p, lw=2, label=f"{name} (PR-AUC={average_precision_score(y_true, s):.3f})")
    if floor is not None:
        ax.axhline(floor, ls=":", color="gray", label=f"Đoán ngẫu nhiên ({floor:.4f})")
    ax.set_xlabel("Recall (tỉ lệ fraud bắt được)")
    ax.set_ylabel("Precision (tỉ lệ cảnh báo đúng)")
    ax.set_xlim(0, 1.01); ax.set_ylim(0, 1.02)
    ax.legend(loc="lower left")
    return ax


def bootstrap_pr_auc_ci(y_true, y_score, n_boot: int = 1000, seed: int = 42) -> dict:
    """Khoảng tin cậy 95% của PR-AUC cho MỘT model (bootstrap trên tập đánh giá)."""
    rng = np.random.default_rng(seed)
    y_true, y_score = np.asarray(y_true), np.asarray(y_score)
    n, vals = len(y_true), []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y_true[idx].sum() > 0:
            vals.append(average_precision_score(y_true[idx], y_score[idx]))
    return {"PR_AUC": average_precision_score(y_true, y_score),
            "ci95_low": float(np.percentile(vals, 2.5)), "ci95_high": float(np.percentile(vals, 97.5))}
