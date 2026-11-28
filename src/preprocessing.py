"""Tiền xử lý cho bài toán Credit Card Fraud Detection.

Module này chỉ ĐỊNH NGHĨA preprocessor (chưa fit). Việc fit luôn diễn ra bên trong
một sklearn Pipeline, trên tập train (hoặc trên từng fold train khi cross-validation),
nhờ đó val/test không bao giờ "lọt" vào các tham số đã học (median, IQR, mean, std...).

Dùng ở mọi notebook/script sau để đảm bảo mọi model nhận ĐÚNG MỘT kiểu tiền xử lý.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler, StandardScaler

TARGET = "Class"
PCA_COLS = [f"V{i}" for i in range(1, 29)]
AMOUNT_COL = "Amount"
TIME_COL = "Time"
SECONDS_PER_DAY = 86_400


# ---------------------------------------------------------------------------
# Các hàm biến đổi KHÔNG HỌC TỪ DỮ LIỆU (stateless).
# Viết thành hàm cấp module (không dùng lambda) để Pipeline pickle/joblib được khi lưu model.
# ---------------------------------------------------------------------------
def hour_to_cyclical(X):
    """Time (giây kể từ giao dịch đầu tiên) -> (sin, cos) của giờ trong ngày.

    Vì sao sin/cos: giờ là biến vòng tròn, 23h và 0h cách nhau 1 giờ chứ không phải 23.
    Mã hoá lên vòng tròn đơn vị giữ đúng khoảng cách đó. Giá trị đã nằm trong [-1, 1]
    nên không cần scale thêm.
    Giả định: Time=0 ứng với 0h (chưa được xác nhận) — nếu lệch, chỉ là xoay vòng tròn,
    model tuyến tính vẫn học được vì sin/cos của góc lệch là tổ hợp tuyến tính của sin/cos gốc.
    """
    seconds = np.asarray(X, dtype=float).reshape(-1)
    angle = 2 * np.pi * (seconds % SECONDS_PER_DAY) / SECONDS_PER_DAY
    return np.column_stack([np.sin(angle), np.cos(angle)])


def hour_feature_names(transformer, input_features):
    return np.array(["hour_sin", "hour_cos"])


def make_scaler(kind: str):
    if kind == "robust":
        return RobustScaler()      # center = median, scale = IQR (Q3 - Q1)
    if kind == "standard":
        return StandardScaler()    # center = mean,   scale = std
    raise ValueError(f"scaler phải là 'robust' hoặc 'standard', nhận được: {kind!r}")


# ---------------------------------------------------------------------------
# Preprocessor chính
# ---------------------------------------------------------------------------
def build_preprocessor(scaler: str = "robust") -> ColumnTransformer:
    """Trả về ColumnTransformer CHƯA FIT.

    | Nhóm cột | Biến đổi                    | Lý do                                            |
    |----------|-----------------------------|--------------------------------------------------|
    | V1–V28   | scaler                      | đưa về cùng thang đo -> phạt L1/L2 công bằng      |
    | Amount   | log1p -> scaler             | log1p sửa độ lệch phải; scaler chỉ dịch & co giãn |
    | Time     | -> hour_sin, hour_cos       | bỏ Time thô (chỉ là thứ tự), giữ chu kỳ ngày đêm  |
    """
    amount_pipe = Pipeline([
        # log1p = log(1 + x): xử lý được Amount = 0; stateless nên an toàn với leakage
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", make_scaler(scaler)),
    ])
    hour_pipe = FunctionTransformer(hour_to_cyclical, feature_names_out=hour_feature_names)

    preprocessor = ColumnTransformer(
        transformers=[
            ("pca", make_scaler(scaler), PCA_COLS),
            ("amount", amount_pipe, [AMOUNT_COL]),
            ("hour", hour_pipe, [TIME_COL]),
        ],
        remainder="drop",                 # cột lạ ngoài danh sách sẽ bị bỏ, không lọt vào model
        verbose_feature_names_out=False,  # tên cột gọn: "V14" thay vì "pca__V14"
    )
    return preprocessor.set_output(transform="pandas")  # output là DataFrame, dễ kiểm tra


def load_split(path) -> tuple[pd.DataFrame, pd.Series]:
    """Đọc một file train/val/test đã lưu ở bước 2 -> (X, y)."""
    df = pd.read_csv(path, index_col="orig_index")
    return df.drop(columns=TARGET), df[TARGET]
