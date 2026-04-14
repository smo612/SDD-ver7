#!/usr/bin/env python3
"""
train_kong_mlp_v3.py
Kong et al. TVT 2022 - v3 訓練

v3 vs v2 差異：
  - Dataset 的 target 是 raw（未正規化）
  - 訓練時統一除以 GLOBAL_NL_STD（從 kong_v3_stats.json 讀取）
  - 推論時統一乘回 GLOBAL_NL_STD
  - 完整 normalization 閉環
"""

import os, json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from pathlib import Path

# ── 超參數 ─────────────────────────────────────────────────────────────────
MEST        = 13
N_INPUT     = 2 * MEST
N_HIDDEN    = 17
N_OUTPUT    = 2
LR          = 1e-3
LR_MIN      = 1e-5
BATCH_SIZE  = 256
EPOCHS      = 200
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
RUN_NAME    = "kong_mlp_v3"

# 從 stats 檔讀取
STATS_PATH  = "kong_v3_stats.json"
# ────────────────────────────────────────────────────────────────────────────


def load_global_std():
    if Path(STATS_PATH).exists():
        with open(STATS_PATH) as f:
            stats = json.load(f)
        std = float(stats["global_nl_std_mean"])
        print(f"  GLOBAL_NL_STD = {std:.6f}  (from {STATS_PATH})")
        return std
    else:
        print(f"  ⚠️  找不到 {STATS_PATH}，使用預設值 1.0")
        return 1.0


class KongDatasetV3(Dataset):
    """
    target 是 raw（未正規化），在 __getitem__ 裡除以 GLOBAL_NL_STD
    """
    def __init__(self, pt_file, global_std):
        print(f"  載入 {pt_file} ...")
        raw = torch.load(pt_file, weights_only=False)
        self.global_std = global_std

        feats   = []
        targets = []
        for item in raw:
            feats.append(item["feat"])      # (chunk_size, 2*mest)
            targets.append(item["target"])  # (chunk_size, 2) raw
        self.feat   = torch.cat(feats,   dim=0)
        self.target = torch.cat(targets, dim=0)
        print(f"    {len(self.feat)} 個 time step 樣本")

    def __len__(self):
        return len(self.feat)

    def __getitem__(self, idx):
        feat   = self.feat[idx]
        target = self.target[idx] / self.global_std   # normalize here
        return feat, target


class KongMLP(nn.Module):
    def __init__(self, n_input=N_INPUT, n_hidden=N_HIDDEN, n_output=N_OUTPUT):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_input, n_hidden),
            nn.ReLU(),
            nn.Linear(n_hidden, n_output),
        )

    def forward(self, x):
        return self.net(x)


def train():
    global_std = load_global_std()
    os.makedirs(f"kong_models/{RUN_NAME}", exist_ok=True)

    # 存 global_std 進模型目錄，inference 用
    with open(f"kong_models/{RUN_NAME}/global_std.json", "w") as f:
        json.dump({"global_nl_std": global_std}, f)

    train_ds = KongDatasetV3("kong_dataset_v3_train.pt", global_std)
    val_ds   = KongDatasetV3("kong_dataset_v3_val.pt",   global_std)

    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=4, pin_memory=True)
    val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=4, pin_memory=True)

    print(f"Train: {len(train_ds)} samples  Val: {len(val_ds)} samples")
    print(f"Device: {DEVICE}")

    model     = KongMLP().to(DEVICE)
    opt       = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR_MIN)
    mse       = nn.MSELoss()

    best_val = float("inf")
    history  = []

    for epoch in range(EPOCHS):
        model.train()
        train_losses = []
        for feat, target in tqdm(train_dl, desc=f"Epoch {epoch+1}/{EPOCHS} [train]", leave=False):
            feat, target = feat.to(DEVICE), target.to(DEVICE)
            pred = model(feat)
            loss = mse(pred, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for feat, target in val_dl:
                feat, target = feat.to(DEVICE), target.to(DEVICE)
                pred = model(feat)
                val_losses.append(mse(pred, target).item())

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
    with open(f"kong_models/{RUN_NAME}/history.json", "w") as f:
        json.dump({"best_val": best_val, "global_nl_std": global_std, "history": history}, f, indent=2)

    print(f"\n✅ 訓練完成  best_val={best_val:.6f}")
    print(f"   模型存至 kong_models/{RUN_NAME}/best.pt")


if __name__ == "__main__":
    train()
