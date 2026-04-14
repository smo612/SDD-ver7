#!/usr/bin/env python3
"""
train_kong_mlp_v2.py
Kong et al. TVT 2022 - 修正版訓練

架構：
  Input  : feat (chunk_size, 2*mest) → 每個 time step 獨立
  Hidden : 17 nodes, ReLU
  Output : 2 nodes (normalized 非線性殘留 real+imag)

Dataset 是 chunk-based，每筆是連續 256 個 time step，
讓 DataLoader 自動 shuffle chunk，MLP 逐 time step 做推論。
"""

import os, json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ── 超參數 ─────────────────────────────────────────────────────────────────
MEST        = 13
N_INPUT     = 2 * MEST      # 26
N_HIDDEN    = 17
N_OUTPUT    = 2
LR          = 1e-3
LR_MIN      = 1e-5
BATCH_SIZE  = 256           # 每個 batch 是 256 個 time step
EPOCHS      = 200
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
RUN_NAME    = "kong_mlp_v2"
# ────────────────────────────────────────────────────────────────────────────


class KongDatasetV2(Dataset):
    """
    每筆是一個 (chunk_size, 2*mest) 的 feature chunk，
    flatten 後每個 time step 是一個獨立樣本。
    """
    def __init__(self, pt_file):
        print(f"  載入 {pt_file} ...")
        raw = torch.load(pt_file, weights_only=False)
        # 把所有 chunk 的每個 time step 展開成獨立樣本
        feats   = []
        targets = []
        for item in raw:
            f = item["feat"]    # (chunk_size, 2*mest)
            t = item["target"]  # (chunk_size, 2)
            feats.append(f)
            targets.append(t)
        self.feat   = torch.cat(feats,   dim=0)   # (N_total, 2*mest)
        self.target = torch.cat(targets, dim=0)   # (N_total, 2)
        print(f"    {len(self.feat)} 個 time step 樣本")

    def __len__(self):
        return len(self.feat)

    def __getitem__(self, idx):
        return self.feat[idx], self.target[idx]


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
    os.makedirs(f"kong_models/{RUN_NAME}", exist_ok=True)

    train_ds = KongDatasetV2("kong_dataset_v2_train.pt")
    val_ds   = KongDatasetV2("kong_dataset_v2_val.pt")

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
        # ── train ──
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

        # ── val ──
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
        json.dump({"best_val": best_val, "history": history}, f, indent=2)

    print(f"\n✅ 訓練完成  best_val={best_val:.6f}")
    print(f"   模型存至 kong_models/{RUN_NAME}/best.pt")


if __name__ == "__main__":
    train()