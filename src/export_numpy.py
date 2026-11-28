"""Chuyển MLP ensemble (PyTorch .pt) sang NumPy (.npz) để app/predict chạy KHÔNG cần cài PyTorch.

Chạy:  python -m src.export_numpy        (cần torch — chỉ chạy trên máy/Colab dùng để train)
Đầu ra: models/mlp_ensemble_numpy.npz

Vì sao: mạng chỉ gồm Linear + ReLU (dropout tắt khi dự đoán) ⇒ forward pass chỉ là vài phép nhân ma trận.
Bỏ PyTorch (~vài trăm MB – vài GB) khỏi môi trường chạy app giúp deploy nhanh và nhẹ hơn nhiều.
"""
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def export(pt_path: Path, npz_path: Path) -> None:
    import torch
    ckpt = torch.load(pt_path, map_location="cpu")
    arrays = {"n_models": np.array(len(ckpt["state_dicts"]))}
    for m, state in enumerate(ckpt["state_dicts"]):
        # các lớp Linear nằm ở vị trí 0, 3, 6 trong nn.Sequential (Linear, ReLU, Dropout, ...)
        linear_keys = sorted({k.rsplit(".", 1)[0] for k in state if k.endswith(".weight")},
                             key=lambda k: int(k.split(".")[1]))
        arrays[f"m{m}_n_layers"] = np.array(len(linear_keys))
        for i, key in enumerate(linear_keys):
            arrays[f"m{m}_W{i}"] = state[f"{key}.weight"].numpy().T   # (in, out)
            arrays[f"m{m}_b{i}"] = state[f"{key}.bias"].numpy()
    np.savez(npz_path, **arrays)


if __name__ == "__main__":
    export(PROJECT_ROOT / "models" / "mlp_ensemble.pt", PROJECT_ROOT / "models" / "mlp_ensemble_numpy.npz")
    print("Đã lưu models/mlp_ensemble_numpy.npz")
