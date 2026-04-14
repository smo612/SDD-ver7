#!/usr/bin/env python3
"""
train_kong_mlp.py
Kong et al. TVT 2022 - Channel Robust NN-Aided SIC 訓練

架構（對應 paper Fig.5, Fig.6）：
  Input  : feat (2*mest,) + yd_sample (2,) → concat → (2*mest+2,)
  Hidden : 17 nodes, ReLU
  Output : 2 nodes (real + imag of non-linear SI estimate)
  Loss   : MSE between output and (yd - label)，學習非線性殘留分量

訓練完後存 kong_mlp.pt，供 run_kong_sic.py 使用。
"""

import os, json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ── 超參數（對應 Kong et al. Table V）──────────────────────────────────────
MEST        = 13
N_INPUT     = 2 * MEST          # feat 維度：2(real+imag) * mest taps
N_HIDDEN    = 17
N_OUTPUT    = 2
LR          = 0.004
BATCH_SIZE  = 32
EPOCHS      = 100
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
RUN_NAME    = "kong_mlp"
# ────────────────────────────────────────────────────────────────────────────


class KongDataset(Dataset):
    """
    每筆：從 (2*mest, L_trunc) 中隨機抽一個 time step 作為一個樣本
    Input  : feat[:, t]  shape (2*mest,)
    Target : (yd - label)[:, t]  shape (2,)  ← 非線性殘留
    """
    def __init__(self, pt_file, samples_per_item=32):
        print(f"  載入 {pt_file} ...")
        self.data = torch.load(pt_file, weights_only=False)
        self.spi  = samples_per_item  # 每筆資料隨機抽幾個 time step

    def __len__(self):
        return len(self.data) * self.spi

    def __getitem__(self, idx):
        item = self.data[idx // self.spi]
        feat  = item["feat"]    # (2*mest, L_trunc)
        yd    = item["yd"]      # (2, L_trunc)
        label = item["label"]   # (2, L_trunc)

        L = feat.shape[1]
        t = torch.randint(0, L, (1,)).item()

        x_in  = feat[:, t]           # (2*mest,)
        # 非線性殘留 = yd - label（模型要學會估計這個然後從 yd 消除它）
        nl_si = yd[:, t] - label[:, t]  # (2,)
        return x_in, nl_si


class KongMLP(nn.Module):
    """
    單隱層 MLP，對應 Kong et al. Fig.6
    Input: 2*mest = 26 nodes
    Hidden: 17 nodes + ReLU
    Output: 2 nodes (identity)
    """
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

    train_ds = KongDataset("kong_dataset_train.pt")
    val_ds   = KongDataset("kong_dataset_val.pt", samples_per_item=16)

    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2, pin_memory=True)
    val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    print(f"Train: {len(train_ds)} samples  Val: {len(val_ds)} samples")
    print(f"Device: {DEVICE}")

    model = KongMLP().to(DEVICE)
    opt   = torch.optim.Adam(model.parameters(), lr=LR)
    mse   = nn.MSELoss()

    best_val = float("inf")
    history  = []

    for epoch in range(EPOCHS):
        # ── train ──
        model.train()
        train_losses = []
        for x_in, target in tqdm(train_dl, desc=f"Epoch {epoch+1}/{EPOCHS} [train]", leave=False):
            x_in, target = x_in.to(DEVICE), target.to(DEVICE)
            pred = model(x_in)
            loss = mse(pred, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            train_losses.append(loss.item())

        # ── val ──
        model.eval()
        val_losses = []
        with torch.no_grad():
            for x_in, target in val_dl:
                x_in, target = x_in.to(DEVICE), target.to(DEVICE)
                pred = model(x_in)
                val_losses.append(mse(pred, target).item())

        avg_train = float(np.mean(train_losses))
        avg_val   = float(np.mean(val_losses))
        history.append({"epoch": epoch, "train": avg_train, "val": avg_val})
        print(f"  Epoch {epoch+1:3d}  train={avg_train:.6f}  val={avg_val:.6f}")

        # 存 best
        if avg_val < best_val:
            best_val = avg_val
            torch.save(model.state_dict(), f"kong_models/{RUN_NAME}/best.pt")
            print(f"  ★ new best val={avg_val:.6f}")

    # 存最後一個 epoch
    torch.save(model.state_dict(), f"kong_models/{RUN_NAME}/last.pt")

    with open(f"kong_models/{RUN_NAME}/history.json", "w") as f:
        json.dump({"best_val": best_val, "history": history}, f, indent=2)

    print(f"\n✅ 訓練完成  best_val={best_val:.6f}")
    print(f"   模型存至 kong_models/{RUN_NAME}/best.pt")


if __name__ == "__main__":
    train()