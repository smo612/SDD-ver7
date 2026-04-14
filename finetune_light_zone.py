#!/usr/bin/env python3
"""
finetune_light_zone.py
輕度區 Fine-tune 腳本

策略：
  - 從現有重度區最強 checkpoint 出發
  - 混入輕度區新資料 + 少量重度區 replay（防止 catastrophic forgetting）
  - 極小 lr（1/10 原始 lr），只跑 50 epochs
  - 每 10 epoch 存一次，全程監控 val loss

資料混合比例：light : heavy_replay = 3 : 1
  → 讓模型主要學輕度，但不忘重度

輸出：
  ddpm_models/SDD_Diffusion_LightFT/ckpt_epoch_XX.pt
  （best val loss 版本會額外存成 best.pt）
"""

import os
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from torch import optim
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from modules_CDiff import UNet
from CDiff import Diffusion
import logging
from torch.utils.tensorboard import SummaryWriter

logging.basicConfig(format="%(asctime)s - %(levelname)s: %(message)s",
                    level=logging.INFO, datefmt="%I:%M:%S")

# ── 參數 ──────────────────────────────────────────────────────────────────
# 從哪個 checkpoint 開始 fine-tune

BASE_CKPT = "ddpm_models/SDD_Diffusion_LightFT/best.pt"

LIGHT_TRAIN_PT = "sdd_diffusion_dataset_light_train.pt"
LIGHT_VAL_PT   = "sdd_diffusion_dataset_light_val.pt"
HEAVY_TRAIN_PT = "sdd_diffusion_dataset_train.pt"   # 原本重度區資料（replay用）

RUN_NAME  = "SDD_Diffusion_LightFT_L1"
EPOCHS    = 50
BATCH_SIZE  = 4
LR        = 1e-5   # 再小一點，從已收斂的點繼續
DEVICE      = "cuda"

# replay 比例：每個 light batch，從 heavy 隨機抽幾筆混入
# light : heavy = 3 : 1（每個 dataloader batch 有 3/4 light + 1/4 heavy）
HEAVY_REPLAY_RATIO = 0.25   # 重度資料佔最終 dataset 的比例
# ──────────────────────────────────────────────────────────────────────────


class SDDDataset(Dataset):
    def __init__(self, pt_file, max_samples=None):
        logging.info(f"載入資料集: {pt_file}")
        data = torch.load(pt_file, weights_only=False)
        if max_samples and len(data) > max_samples:
            import random
            data = random.sample(data, max_samples)
        self.data = data
        logging.info(f"  → {len(self.data)} 筆")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        return item['target'], item['cond'], item['noisy']


def load_ckpt(model, ckpt_path, device):
    """支援新版（含 model_state_dict key）和舊版（直接 state_dict）"""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
        state = ckpt['model_state_dict']
        ep    = ckpt.get('epoch', '?')
        logging.info(f"  [新版格式] epoch={ep}")
    else:
        state = ckpt
        logging.info(f"  [舊版格式]")
    model.load_state_dict(state)
    return model


def main():
    # ── 確認檔案存在 ──────────────────────────────────────────────────────
    for p in [BASE_CKPT, LIGHT_TRAIN_PT, LIGHT_VAL_PT]:
        if not os.path.exists(p):
            print(f"❌ 找不到：{p}")
            print("   請先執行 generate_light_zone_dataset.py")
            return

    # ── 建立混合資料集 ────────────────────────────────────────────────────
    light_train = SDDDataset(LIGHT_TRAIN_PT)
    light_val   = SDDDataset(LIGHT_VAL_PT)

    # 計算 heavy replay 數量：light × (ratio / (1-ratio))
    n_light   = len(light_train)
    n_replay  = int(n_light * HEAVY_REPLAY_RATIO / (1 - HEAVY_REPLAY_RATIO))

    if os.path.exists(HEAVY_TRAIN_PT):
        heavy_replay = SDDDataset(HEAVY_TRAIN_PT, max_samples=n_replay)
        train_dataset = ConcatDataset([light_train, heavy_replay])
        logging.info(f"混合資料集：light={n_light}  heavy_replay={len(heavy_replay)}  "
                     f"total={len(train_dataset)}")
    else:
        train_dataset = light_train
        logging.info(f"⚠️ 找不到重度資料 {HEAVY_TRAIN_PT}，只用輕度資料（有 forgetting 風險）")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, pin_memory=True)
    val_loader   = DataLoader(light_val,     batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=0, pin_memory=True)

    # ── 載入模型 ──────────────────────────────────────────────────────────
    logging.info(f"從 checkpoint 載入：{BASE_CKPT}")
    model = UNet(c_in=6, c_out=2, device=DEVICE).to(DEVICE)
    model = load_ckpt(model, BASE_CKPT, DEVICE)

    diffusion = Diffusion(device=DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=LR)

    # Cosine annealing：lr 從 LR 降到 LR/10
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=LR/10)

    # mse    = nn.MSELoss()
    mse = nn.L1Loss()
    logger = SummaryWriter(os.path.join("runs", RUN_NAME))
    out_dir = os.path.join("ddpm_models", RUN_NAME)
    os.makedirs(out_dir, exist_ok=True)

    best_val_loss = float('inf')
    global_step   = 0

    logging.info(f"開始 Fine-tune：epochs={EPOCHS}  lr={LR}  batch={BATCH_SIZE}")
    logging.info(f"輸出目錄：{out_dir}")

    for epoch in range(EPOCHS):
        # ── Train ─────────────────────────────────────────────────────────
        model.train()
        train_losses = []
        pbar = tqdm(train_loader, desc=f"Epoch {epoch:03d} [Train]")

        for target, cond, noisy in pbar:
            target = target.to(DEVICE)
            cond   = cond.to(DEVICE)
            noisy  = noisy.to(DEVICE)

            t = diffusion.sample_timesteps(target.shape[0]).to(DEVICE)
            x_t, noise = diffusion.add_noise_ddpm(target, t)

            condition = torch.cat([noisy, cond], dim=1)
            predicted_noise = model(x_t, t, x_hat=condition)

            loss = mse(noise, predicted_noise)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loss_val = loss.item()
            train_losses.append(loss_val)
            pbar.set_postfix(MSE=f"{loss_val:.4f}")
            logger.add_scalar("Train/MSE", loss_val, global_step)
            global_step += 1

        avg_train = np.mean(train_losses)

        # ── Val ───────────────────────────────────────────────────────────
        model.eval()
        val_losses = []
        with torch.no_grad():
            for target, cond, noisy in val_loader:
                target = target.to(DEVICE)
                cond   = cond.to(DEVICE)
                noisy  = noisy.to(DEVICE)

                t = diffusion.sample_timesteps(target.shape[0]).to(DEVICE)
                x_t, noise = diffusion.add_noise_ddpm(target, t)

                condition = torch.cat([noisy, cond], dim=1)
                predicted_noise = model(x_t, t, x_hat=condition)
                val_losses.append(mse(noise, predicted_noise).item())

        avg_val = np.mean(val_losses)
        scheduler.step()

        logger.add_scalar("Val/MSE",   avg_val,   epoch)
        logger.add_scalar("Train/MSE_epoch", avg_train, epoch)
        logger.add_scalar("LR", scheduler.get_last_lr()[0], epoch)

        logging.info(f"Epoch {epoch:03d}  train={avg_train:.4f}  val={avg_val:.4f}  "
                     f"lr={scheduler.get_last_lr()[0]:.2e}")

        # ── 儲存 ──────────────────────────────────────────────────────────
        # 每 10 epoch 存一次
        if epoch % 10 == 0 or epoch == EPOCHS - 1:
            ckpt_path = os.path.join(out_dir, f"ckpt_epoch_{epoch}.pt")
            torch.save({
                'epoch':            epoch,
                'model_state_dict': model.state_dict(),
                'val_loss':         avg_val,
                'train_loss':       avg_train,
            }, ckpt_path)
            logging.info(f"  → 儲存：{ckpt_path}")

        # best val loss
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            best_path = os.path.join(out_dir, "best.pt")
            torch.save({
                'epoch':            epoch,
                'model_state_dict': model.state_dict(),
                'val_loss':         avg_val,
            }, best_path)
            logging.info(f"  ★ 新 best val={avg_val:.4f}  → {best_path}")

    logging.info(f"\n✅ Fine-tune 完成")
    logging.info(f"   best val loss = {best_val_loss:.4f}")
    logging.info(f"   best ckpt     = {os.path.join(out_dir, 'best.pt')}")
    logging.info(f"\n下一步驗證（輕度區）：")
    logging.info(f"  MODEL_PATH=ddpm_models/{RUN_NAME}/best.pt \\")
    logging.info(f"  python run_sdd_final.py --local data/kodak/kodim01.png \\")
    logging.info(f"    --remote data/kodak/kodim24.png --rsi-scale 10000 --use-diffusion")


if __name__ == "__main__":
    main()
