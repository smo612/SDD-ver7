#!/usr/bin/env python3
"""
train_kong_mlp_v4.py
Kong et al. TVT 2022 - v4 訓練

輸入維度：N_INPUT = 2 * MEST * NL_ORDER = 2*13*3 = 78
架構：78 → 64 → 32 → 2（比 v3 稍大，因為非線性特徵更豐富）
"""

import os, json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from pathlib import Path

MEST      = 13
NL_ORDER  = 3
N_INPUT   = 2 * MEST * NL_ORDER   # 78
N_HIDDEN1 = 64
N_HIDDEN2 = 32
N_OUTPUT  = 2
LR        = 1e-3
LR_MIN    = 1e-5
BATCH_SIZE = 256
EPOCHS    = 200
DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"
RUN_NAME  = "kong_mlp_v4"
STATS_PATH = "kong_v4_stats.json"


def load_global_std():
    if Path(STATS_PATH).exists():
        with open(STATS_PATH) as f:
            stats = json.load(f)
        std = float(stats["global_nl_std_mean"])
        print(f"  GLOBAL_NL_STD = {std:.6f}  (from {STATS_PATH})")
        return std
    print("  ⚠️  找不到 stats，使用預設值 1.0")
    return 1.0


class KongDatasetV4(Dataset):
    def __init__(self, pt_file, global_std):
        print(f"  載入 {pt_file} ...")
        raw = torch.load(pt_file, weights_only=False)
        self.global_std = global_std
        feats, targets = [], []
        for item in raw:
            feats.append(item["feat"])
            targets.append(item["target"])
        # Per-chunk normalization：每個 chunk 各自 normalize（保留 chunk 邊界）
        # 這樣 inference 時也對同樣大小的 window 做相同 normalization，train/infer 真正一致
        normed_feats = []
        for f in feats:  # f: (chunk_size, N_INPUT)
            fm = f.mean()
            fs = f.std().clamp(min=1e-8)
            normed_feats.append((f - fm) / fs)
        targets_list = targets

        self.feat   = torch.cat(normed_feats, dim=0)   # (N_total, N_INPUT)
        self.target = torch.cat(targets_list, dim=0)   # (N_total, 2)
        print(f"    {len(self.feat)} 個 time step 樣本（per-chunk normalized）")

    def __len__(self):
        return len(self.feat)

    def __getitem__(self, idx):
        return self.feat[idx], self.target[idx] / self.global_std


class KongMLP_V4(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(N_INPUT, N_HIDDEN1),
            nn.ReLU(),
            nn.Linear(N_HIDDEN1, N_HIDDEN2),
            nn.ReLU(),
            nn.Linear(N_HIDDEN2, N_OUTPUT),
        )

    def forward(self, x):
        return self.net(x)


def train():
    global_std = load_global_std()
    os.makedirs(f"kong_models/{RUN_NAME}", exist_ok=True)
    with open(f"kong_models/{RUN_NAME}/global_std.json", "w") as f:
        json.dump({"global_nl_std": global_std, "n_input": N_INPUT}, f)

    # feat normalization stats 在 train 後存（先 placeholder，train_ds 建立後覆寫）
    feat_stats = {}

    train_ds = KongDatasetV4("kong_dataset_v4_train.pt", global_std)
    val_ds   = KongDatasetV4("kong_dataset_v4_val.pt",   global_std)

    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=4, pin_memory=True)
    val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=4, pin_memory=True)

    print(f"Train: {len(train_ds)}  Val: {len(val_ds)}  Device: {DEVICE}")
    print(f"Model: {N_INPUT}→{N_HIDDEN1}→{N_HIDDEN2}→{N_OUTPUT}")

    model     = KongMLP_V4().to(DEVICE)
    opt       = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR_MIN)
    mse       = nn.MSELoss()

    best_val = float("inf")
    history  = []

    for epoch in range(EPOCHS):
        model.train()
        train_losses = []
        for feat, target in tqdm(train_dl, desc=f"Epoch {epoch+1}/{EPOCHS}", leave=False):
            feat, target = feat.to(DEVICE), target.to(DEVICE)
            loss = mse(model(feat), target)
            opt.zero_grad(); loss.backward(); opt.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for feat, target in val_dl:
                feat, target = feat.to(DEVICE), target.to(DEVICE)
                val_losses.append(mse(model(feat), target).item())

        avg_train = float(np.mean(train_losses))
        avg_val   = float(np.mean(val_losses))
        lr_now    = scheduler.get_last_lr()[0]
        scheduler.step()
        history.append({"epoch": epoch, "train": avg_train, "val": avg_val})

        if (epoch + 1) % 10 == 0 or epoch < 5:
            print(f"  Epoch {epoch+1:3d}  train={avg_train:.6f}  val={avg_val:.6f}  lr={lr_now:.2e}")

        if avg_val < best_val:
            best_val = avg_val
            torch.save(model.state_dict(), f"kong_models/{RUN_NAME}/best.pt")
            print(f"  ★ new best val={avg_val:.6f} (epoch {epoch+1})")

    torch.save(model.state_dict(), f"kong_models/{RUN_NAME}/last.pt")

    # 存 feature normalization stats（推論時用）
    # feat_stats 不再需要：推論端用 per-window normalize，不依賴全域統計
    pass
    with open(f"kong_models/{RUN_NAME}/history.json", "w") as f:
        json.dump({"best_val": best_val, "history": history}, f, indent=2)
    print(f"\n✅ 訓練完成  best_val={best_val:.6f}")
    print(f"   模型存至 kong_models/{RUN_NAME}/best.pt")


if __name__ == "__main__":
    train()