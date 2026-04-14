#!/usr/bin/env python3
"""
run_kong_sic.py - 路線 B（Aux-TX realistic analog + Kong NN）

用於 precomp_kong 這條線：
  Aux-TX realistic analog（有 PA nonlinearity）→ MP 線性消除 → MLP 非線性補正

為什麼這條線有意義：
  Aux-TX + MP 後 SINR 7.91 dB，PSNR 27.64 dB，說明有顯著非線性殘留
  MLP 從 xd 的非線性特徵（xd^3, xd^5）學習 PA 非線性殘留
  理論上能從 27.64 dB 往上推，落在 MP 和 Diffusion 之間

流程：
  1. 讀 xd 和 yd（Aux-TX analog 後）
  2. 跑 MP → bridge_digital/y_clean.npy
  3. 讀 y_after_mp
  4. 計算非線性特徵（per-chunk normalized）
  5. MLP 推論（per-chunk normalized）
  6. y_final = y_after_mp - MLP(feat) * global_std
  7. 覆寫 bridge_digital/y_clean.npy

toy_kong 那條線（IBFD-SC oracle analog）保留為 run_kong_sic_toy.py
"""

import os, json, subprocess
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path

MEST       = 13
NL_ORDER   = 3
N_INPUT    = 2 * MEST * NL_ORDER   # 78
N_HIDDEN1  = 64
N_HIDDEN2  = 32
N_OUTPUT   = 2
MODEL_PATH = "kong_models/kong_mlp_v4/best.pt"
STD_PATH   = "kong_models/kong_mlp_v4/global_std.json"
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
CHUNK_SIZE = 256

# True = 只跑 MP，跳過 MLP（sanity check 用）
LS_ONLY    = False


class KongMLP_V4(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(N_INPUT, N_HIDDEN1), nn.ReLU(),
            nn.Linear(N_HIDDEN1, N_HIDDEN2), nn.ReLU(),
            nn.Linear(N_HIDDEN2, N_OUTPUT),
        )

    def forward(self, x):
        return self.net(x)


def load_complex_full(path):
    return np.load(path).flatten().astype(np.complex64)


def make_nl_features(xd, mest, nl_order):
    """非線性特徵：xd^1, xd^3, xd^5 的滑窗版本"""
    L = len(xd)
    orders = [2 * k - 1 for k in range(1, nl_order + 1)]
    feats = []
    for i in range(mest):
        seg = xd[mest - 1 - i: L - 1 - i]
        for p in orders:
            r = np.abs(seg)
            seg_p = (seg / (r + 1e-12)) * (r ** p)
            feats.append(seg_p.real.astype(np.float32))
            feats.append(seg_p.imag.astype(np.float32))
    feat_trunc = np.stack(feats, axis=1)
    pad = np.zeros((mest, feat_trunc.shape[1]), dtype=np.float32)
    return np.concatenate([pad, feat_trunc], axis=0)


def main():
    os.makedirs("bridge_digital", exist_ok=True)

    xd = load_complex_full("bridge_tx/x_tx.npy")
    yd = load_complex_full("bridge/y_adc.npy")
    L  = min(len(xd), len(yd))
    xd = xd[:L]; yd = yd[:L]
    print(f"[Kong SIC B]  xd len={L}  yd len={L}")

    # MP 線性消除
    print("[Kong SIC B]  執行 MP digital SIC...")
    res = subprocess.run(
        ["python", "scripts/run_digital_sic.py", "--backend", "mp"],
        capture_output=True, text=True
    )
    if res.returncode != 0:
        print(f"[Kong SIC B] ❌ MP 失敗: {res.stderr[:300]}")
        return

    y_after_mp = load_complex_full("bridge_digital/y_clean.npy")
    print(f"[Kong SIC B]  MP 完成  y_after_mp len={len(y_after_mp)}")

    if LS_ONLY:
        print("[Kong SIC B]  MP-Only 模式：跳過 MLP")
        _write_metrics(y_after_mp, yd, len(y_after_mp), "kong_mp_only_b")
        return

    if not Path(MODEL_PATH).exists():
        print(f"[Kong SIC B] ❌ 找不到模型：{MODEL_PATH}，輸出 MP 結果")
        _write_metrics(y_after_mp, yd, len(y_after_mp), "kong_mp_fallback_b")
        return

    # 讀 global_std
    global_std = 1.0
    if Path(STD_PATH).exists():
        with open(STD_PATH) as f:
            global_std = float(json.load(f).get("global_nl_std", 1.0))
    print(f"[Kong SIC B]  GLOBAL_NL_STD = {global_std:.6f}")

    model = KongMLP_V4().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False))
    model.eval()

    # 非線性特徵
    feat_np = make_nl_features(xd, MEST, NL_ORDER)
    L_feat  = min(len(feat_np), len(y_after_mp))
    feat_np = feat_np[:L_feat]

    # Per-chunk normalization + MLP 推論
    nl_est_list = []
    with torch.no_grad():
        for start in range(0, L_feat, CHUNK_SIZE):
            chunk = torch.from_numpy(feat_np[start: start + CHUNK_SIZE])
            fm = chunk.mean()
            fs = chunk.std().clamp(min=1e-8)
            chunk_norm = (chunk - fm) / fs
            out = model(chunk_norm.to(DEVICE)).cpu().numpy()
            nl_est_list.append(out)

    nl_est    = np.concatenate(nl_est_list, axis=0)
    nl_denorm = nl_est * global_std
    nl_complex = nl_denorm[:, 0] + 1j * nl_denorm[:, 1]
    y_final   = (y_after_mp[:L_feat] - nl_complex).astype(np.complex64)

    np.save("bridge_digital/y_clean.npy", y_final)
    print(f"[Kong SIC B]  y_final 輸出完成  shape={y_final.shape}")
    _write_metrics(y_final, yd, L_feat, "kong_nn_b")


def _write_metrics(y_clean, yd, L, backend):
    P_yd       = float(np.mean(np.abs(yd[:L])**2)) + 1e-12
    P_clean    = float(np.mean(np.abs(y_clean)**2))
    sinr_after = 10 * np.log10(P_clean / P_yd) if P_clean > 0 else float("nan")
    sinr_analog = None
    try:
        with open("bridge/meta.json") as f:
            sinr_analog = json.load(f).get("SINR_analog")
    except Exception:
        pass
    metrics = {"backend": backend, "SINR_after_digital": sinr_after, "SINR_analog": sinr_analog}
    with open("bridge_digital/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[Kong SIC B]  SINR_after={sinr_after:.2f} dB  backend={backend}")


if __name__ == "__main__":
    main()