"""MLP (PyTorch) cho bài toán fraud: định nghĩa mạng, vòng lặp huấn luyện có early stopping, và dự đoán.

Thiết kế cố ý đơn giản (2 lớp ẩn) — mục tiêu là trả lời câu hỏi: một model PHI TUYẾN có bắt được
nhóm fraud nằm lẫn trong normal mà Logistic Regression bỏ lỡ không?
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class MLPConfig:
    hidden: tuple = (64, 32)     # số neuron mỗi lớp ẩn
    dropout: float = 0.2         # tắt ngẫu nhiên 20% neuron khi train → chống overfit
    lr: float = 1e-3             # learning rate của Adam
    weight_decay: float = 1e-4   # L2 regularization (tương đương ½λ‖w‖² trong lý thuyết)
    batch_size: int = 2048       # batch lớn: mỗi batch kỳ vọng có ~3 fraud (0.17% × 2048)
    max_epochs: int = 60
    patience: int = 8            # dừng nếu PR-AUC trên tập early-stopping không cải thiện sau 8 epoch
    pos_weight: float = 1.0      # >1 tương đương class_weight cho lớp fraud; 1.0 = không weight
    seed: int = 42
    history: list = field(default_factory=list, repr=False)


class FraudMLP(nn.Module):
    def __init__(self, n_features: int, hidden=(64, 32), dropout: float = 0.2):
        super().__init__()
        layers, d_in = [], n_features
        for d_out in hidden:
            layers += [nn.Linear(d_in, d_out), nn.ReLU(), nn.Dropout(dropout)]
            d_in = d_out
        layers.append(nn.Linear(d_in, 1))   # 1 logit; sigmoid được áp trong loss / khi dự đoán
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def predict_proba(model: nn.Module, X: np.ndarray, batch_size: int = 8192) -> np.ndarray:
    """Xác suất fraud cho từng dòng. model.eval() tắt dropout khi dự đoán."""
    model.eval()
    X_t = torch.as_tensor(X, dtype=torch.float32)
    out = [torch.sigmoid(model(X_t[i:i + batch_size])) for i in range(0, len(X_t), batch_size)]
    return torch.cat(out).numpy()


def train_mlp(X_train: np.ndarray, y_train: np.ndarray,
              X_es: np.ndarray, y_es: np.ndarray, cfg: MLPConfig) -> tuple[nn.Module, MLPConfig]:
    """Huấn luyện với mini-batch Adam; early stopping theo PR-AUC trên tập (X_es, y_es).

    Trả về model ở epoch có PR-AUC early-stopping tốt nhất (không phải epoch cuối).
    """
    set_seed(cfg.seed)
    model = FraudMLP(X_train.shape[1], cfg.hidden, cfg.dropout)
    # BCEWithLogitsLoss = sigmoid + binary cross-entropy gộp làm một → ổn định số học hơn tách rời
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(cfg.pos_weight))
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    loader = DataLoader(
        TensorDataset(torch.as_tensor(X_train, dtype=torch.float32),
                      torch.as_tensor(y_train, dtype=torch.float32)),
        batch_size=cfg.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(cfg.seed),   # thứ tự batch tái lập được
    )

    best_score, best_state, best_epoch, wait = -np.inf, None, 0, 0
    cfg.history = []
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()                                         # bật dropout
        total_loss = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()                                   # backprop: tính gradient
            optimizer.step()                                  # cập nhật trọng số
            total_loss += loss.item() * len(xb)

        es_score = average_precision_score(y_es, predict_proba(model, X_es))
        cfg.history.append({"epoch": epoch, "train_loss": total_loss / len(X_train), "es_pr_auc": es_score})

        if es_score > best_score:
            best_score, best_epoch, wait = es_score, epoch, 0
            best_state = copy.deepcopy(model.state_dict())    # lưu bản tốt nhất
        else:
            wait += 1
            if wait >= cfg.patience:
                break

    model.load_state_dict(best_state)
    cfg.history_best_epoch = best_epoch
    return model, cfg


def load_mlp_ensemble(path) -> list[nn.Module]:
    """Đọc file .pt do notebook 07 lưu → danh sách model (mỗi seed một model), đã ở chế độ eval."""
    ckpt = torch.load(path, map_location="cpu")
    cfg = ckpt["config"]
    models = []
    for state in ckpt["state_dicts"]:
        m = FraudMLP(ckpt["n_features"], tuple(cfg["hidden"]), cfg["dropout"])
        m.load_state_dict(state)
        m.eval()
        models.append(m)
    return models


def predict_proba_ensemble(models: list[nn.Module], X: np.ndarray) -> np.ndarray:
    """Seed ensemble: trung bình xác suất của các model."""
    return np.mean([predict_proba(m, X) for m in models], axis=0)
