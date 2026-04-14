#!/usr/bin/env python3
"""
finetune_residual.py
Residual/Delta 導向 Fine-tune

核心改動：
  原版：模型學習重建整個 clean signal（x_remote）
  這版：模型學習 delta = x_remote - y_adc（殘差）
  推論：y_out = y_adc + model_output

為什麼這樣在輕度區更有機會：
  高 SINR 時 y_adc 已很乾淨，最優 delta ≈ 0
  模型不需要輸出整個訊號，只需要輸出接近零的小修正
  比「重建整個訊號」更自然地退化成 identity

不需要重新生資料：
  dataset 裡已有 target（x_remote）和 noisy（y_adc）
  delta = target - noisy，在訓練時即時計算

從 LightFT/best.pt 出發：
  delta 比 clean signal 小很多，模型快速適應新輸出尺度
  不需要從頭訓練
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
BASE_CKPT = "ddpm_models/SDD_Diffusion_LightFT/best.pt"

LIGHT_TRAIN_PT = "sdd_diffusion_dataset_light_train.pt"
LIGHT_VAL_PT   = "sdd_diffusion_dataset_light_val.pt"
HEAVY_TRAIN_PT = "sdd_diffusion_dataset_train.pt"

RUN_NAME   = "SDD_Diffusion_ResidualFT"
EPOCHS     = 60
BATCH_SIZE = 4
LR         = 1e-5
DEVICE     = "cuda"

HEAVY_REPLAY_RATIO = 0.25
# ──────────────────────────────────────────────────────────────────────────


class ResidualSDDDataset(Dataset):
    """
    把 target 改成 delta = target - noisy（殘差）
    noisy 和 cond 不變
    """
    def __init__(self, pt_file, max_samples=None):
        logging.info(f"載入資料集（Residual mode）: {pt_file}")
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
        target = item['target']   # x_remote（normalized）
        noisy  = item['noisy']    # y_adc（normalized）
        cond   = item['cond']     # x_local（normalized）

        # delta = x_remote - y_adc（模型要學的殘差）
        delta = target - noisy

        return delta, cond, noisy


def load_ckpt(model, ckpt_path, device):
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
    for p in [BASE_CKPT, LIGHT_TRAIN_PT, LIGHT_VAL_PT]:
        if not os.path.exists(p):
            print(f"❌ 找不到：{p}")
            return

    # ── 資料集 ────────────────────────────────────────────────────────────
    light_train = ResidualSDDDataset(LIGHT_TRAIN_PT)
    light_val   = ResidualSDDDataset(LIGHT_VAL_PT)

    n_light  = len(light_train)
    n_replay = int(n_light * HEAVY_REPLAY_RATIO / (1 - HEAVY_REPLAY_RATIO))

    if os.path.exists(HEAVY_TRAIN_PT):
        heavy_replay  = ResidualSDDDataset(HEAVY_TRAIN_PT, max_samples=n_replay)
        train_dataset = ConcatDataset([light_train, heavy_replay])
        logging.info(f"混合資料集：light={n_light}  heavy_replay={len(heavy_replay)}  "
                     f"total={len(train_dataset)}")
    else:
        train_dataset = light_train
        logging.info("⚠️ 找不到重度資料，只用輕度資料")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, pin_memory=True)
    val_loader   = DataLoader(light_val, batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=0, pin_memory=True)

    # ── 模型 ──────────────────────────────────────────────────────────────
    logging.info(f"從 checkpoint 載入：{BASE_CKPT}")
    model = UNet(c_in=6, c_out=2, device=DEVICE).to(DEVICE)
    model = load_ckpt(model, BASE_CKPT, DEVICE)

    diffusion = Diffusion(device=DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=LR/10)
    criterion = nn.MSELoss()

    logger  = SummaryWriter(os.path.join("runs", RUN_NAME))
    out_dir = os.path.join("ddpm_models", RUN_NAME)
    os.makedirs(out_dir, exist_ok=True)

    best_val_loss = float('inf')
    global_step   = 0

    logging.info(f"開始 Residual Fine-tune：epochs={EPOCHS}  lr={LR}")
    logging.info(f"target = x_remote - y_adc（delta）")
    logging.info(f"輸出目錄：{out_dir}")

    for epoch in range(EPOCHS):
        # ── Train ─────────────────────────────────────────────────────────
        model.train()
        train_losses = []
        pbar = tqdm(train_loader, desc=f"Epoch {epoch:03d} [Train]")

        for delta, cond, noisy in pbar:
            delta = delta.to(DEVICE)
            cond  = cond.to(DEVICE)
            noisy = noisy.to(DEVICE)

            # DDPM：對 delta 加噪，讓模型學習去噪 delta
            t = diffusion.sample_timesteps(delta.shape[0]).to(DEVICE)
            x_t, noise = diffusion.add_noise_ddpm(delta, t)

            condition       = torch.cat([noisy, cond], dim=1)
            predicted_noise = model(x_t, t, x_hat=condition)

            loss = criterion(noise, predicted_noise)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loss_val = loss.item()
            train_losses.append(loss_val)
            pbar.set_postfix(Loss=f"{loss_val:.4f}")
            logger.add_scalar("Train/Loss", loss_val, global_step)
            global_step += 1

        avg_train = np.mean(train_losses)

        # ── Val ───────────────────────────────────────────────────────────
        model.eval()
        val_losses = []
        with torch.no_grad():
            for delta, cond, noisy in val_loader:
                delta = delta.to(DEVICE)
                cond  = cond.to(DEVICE)
                noisy = noisy.to(DEVICE)

                t = diffusion.sample_timesteps(delta.shape[0]).to(DEVICE)
                x_t, noise = diffusion.add_noise_ddpm(delta, t)

                condition       = torch.cat([noisy, cond], dim=1)
                predicted_noise = model(x_t, t, x_hat=condition)
                val_losses.append(criterion(noise, predicted_noise).item())

        avg_val = np.mean(val_losses)
        scheduler.step()

        logger.add_scalar("Val/Loss",        avg_val,   epoch)
        logger.add_scalar("Train/Loss_epoch", avg_train, epoch)
        logger.add_scalar("LR", scheduler.get_last_lr()[0], epoch)

        logging.info(f"Epoch {epoch:03d}  train={avg_train:.4f}  val={avg_val:.4f}  "
                     f"lr={scheduler.get_last_lr()[0]:.2e}")

        if epoch % 10 == 0 or epoch == EPOCHS - 1:
            ckpt_path = os.path.join(out_dir, f"ckpt_epoch_{epoch}.pt")
            torch.save({
                'epoch':            epoch,
                'model_state_dict': model.state_dict(),
                'val_loss':         avg_val,
            }, ckpt_path)
            logging.info(f"  → 儲存：{ckpt_path}")

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            best_path = os.path.join(out_dir, "best.pt")
            torch.save({
                'epoch':            epoch,
                'model_state_dict': model.state_dict(),
                'val_loss':         avg_val,
            }, best_path)
            logging.info(f"  ★ 新 best val={avg_val:.4f}  → {best_path}")

    logging.info(f"\n✅ Residual Fine-tune 完成")
    logging.info(f"   best val loss = {best_val_loss:.4f}")
    logging.info(f"   best ckpt     = {os.path.join(out_dir, 'best.pt')}")
    logging.info(f"\n驗證指令：")
    logging.info(f"  DIFF_MODEL_PATH=ddpm_models/{RUN_NAME}/best.pt \\")
    logging.info(f"  DIFF_RESIDUAL=true \\")
    logging.info(f"  python run_sdd_final.py --local data/kodak/kodim01.png \\")
    logging.info(f"    --remote data/kodak/kodim24.png --rsi-scale 10000 --use-diffusion")


if __name__ == "__main__":
    main()
