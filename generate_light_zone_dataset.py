#!/usr/bin/env python3
"""
generate_light_zone_dataset.py
輕度區專用資料生成腳本

生成 RSI = 10K / 50K / 100K / 250K 四個輕度條件的訓練資料，
用於 fine-tune diffusion model 補充輕度區學習。

輸出：
  sdd_diffusion_dataset_light_train.pt  （輕度區 train）
  sdd_diffusion_dataset_light_val.pt    （輕度區 val，少量即可）

策略：
  - 每個 RSI 各跑 NUM_PER_RSI 筆
  - 4 個 RSI × NUM_PER_RSI = 總筆數
  - 只跑 train/val split 的圖片
"""

import os
import sys
import json
import glob
import random
import subprocess
import numpy as np
import torch
from tqdm import tqdm
from pathlib import Path
import re

sys.path.insert(0, os.getcwd())
from src.pipelines.tx_semantic import SemanticTX

# ── 參數 ──────────────────────────────────────────────────────────────────
ROOT_DIR     = "data/div2k_robust"
NTSCC_CKPT   = "checkpoints/PSNR_SNR=10_gaussian/ntscc_hyperprior_quality_4_psnr.pth"
TARGET_LEN   = 8704

# 輕度區 RSI：由重到輕
LIGHT_RSI_LIST = [250000.0, 100000.0, 50000.0, 10000.0]

NUM_PER_RSI_TRAIN = 75    # 4 RSI × 75 = 300 筆 train
NUM_PER_RSI_VAL   = 15    # 4 RSI × 15 = 60 筆 val

SEED = 99
# ──────────────────────────────────────────────────────────────────────────


def process_complex_to_1d(signal, target_len=TARGET_LEN):
    signal = np.asarray(signal).flatten()
    if len(signal) < target_len:
        signal = np.pad(signal, (0, target_len - len(signal)), mode="constant")
    elif len(signal) > target_len:
        signal = signal[:target_len]
    real_part = np.real(signal).astype(np.float32)
    imag_part = np.imag(signal).astype(np.float32)
    return torch.from_numpy(np.stack([real_part, imag_part], axis=0))


def set_rsi_in_config(rsi_scale):
    cfg_path = Path("config.py")
    orig = cfg_path.read_text()
    new  = re.sub(r"RSI_SCALE\s*=\s*[\d.]+", f"RSI_SCALE = {rsi_scale}", orig)
    new  = re.sub(r"AUX_DISABLE_IQPA\s*=\s*(True|False)", "AUX_DISABLE_IQPA = False", new)
    cfg_path.write_text(new)
    return orig


def restore_config(orig):
    Path("config.py").write_text(orig)


def generate_for_rsi(rsi_scale, pairs, tx_model, desc=""):
    """
    對給定的 (local, remote) pair 列表，跑 Aux-TX analog，
    收集 (target, cond, noisy) 三元組。
    """
    dataset = []
    errors  = 0
    orig_cfg = set_rsi_in_config(rsi_scale)

    try:
        for loc_path, rem_path in tqdm(pairs, desc=desc):
            try:
                from PIL import Image as PILImage

                img_loc = np.array(PILImage.open(loc_path).convert('RGB')
                                   .resize((128, 128))).astype(np.float32) / 255.0
                res_loc = tx_model.transmit(img_loc, cbr=1/16)
                np.save('bridge_tx/x_tx.npy', res_loc['x_tx'])
                with open('bridge_tx/meta_tx.json', 'w') as f:
                    json.dump(res_loc['meta'], f)

                img_rem = np.array(PILImage.open(rem_path).convert('RGB')
                                   .resize((128, 128))).astype(np.float32) / 255.0
                res_rem = tx_model.transmit(img_rem, cbr=1/16)
                np.save('bridge_tx_remote/x_tx.npy', res_rem['x_tx'])
                with open('bridge_tx_remote/meta_tx.json', 'w') as f:
                    json.dump(res_rem['meta'], f)

                res = subprocess.run("python run_analog_semantic.py",
                                     shell=True, capture_output=True, text=True)
                if res.returncode != 0:
                    errors += 1
                    continue

                x_target_np = np.load('bridge_tx_remote/x_tx.npy')
                x_cond_np   = np.load('bridge_tx/x_tx.npy')
                y_noisy_np  = np.load('bridge/y_adc.npy')

                scale = np.std(y_noisy_np) + 1e-8
                dataset.append({
                    'target': process_complex_to_1d(x_target_np / scale),
                    'cond':   process_complex_to_1d(x_cond_np   / scale),
                    'noisy':  process_complex_to_1d(y_noisy_np  / scale),
                    'rsi':    rsi_scale,   # 記錄來源 RSI（debug 用）
                })

            except Exception as e:
                errors += 1

    finally:
        restore_config(orig_cfg)

    print(f"  RSI={rsi_scale:g}  成功={len(dataset)}  失敗={errors}")
    return dataset


def main():
    random.seed(SEED)
    np.random.seed(SEED)

    print("=" * 60)
    print("輕度區資料生成")
    print(f"  RSI list   : {LIGHT_RSI_LIST}")
    print(f"  train/RSI  : {NUM_PER_RSI_TRAIN}  → 總計 {NUM_PER_RSI_TRAIN * len(LIGHT_RSI_LIST)}")
    print(f"  val/RSI    : {NUM_PER_RSI_VAL}    → 總計 {NUM_PER_RSI_VAL   * len(LIGHT_RSI_LIST)}")
    print("=" * 60)

    for d in ['bridge_tx', 'bridge_tx_remote', 'bridge']:
        os.makedirs(d, exist_ok=True)

    print("🧠 載入 NTSCC 模型...")
    tx_model = SemanticTX(ntscc_ckpt=NTSCC_CKPT, normalize_power=True)

    # 收集圖片路徑
    def get_pairs(split):
        local_imgs  = sorted(glob.glob(os.path.join(ROOT_DIR, split, "local",  "*.png")))
        remote_imgs = sorted(glob.glob(os.path.join(ROOT_DIR, split, "remote", "*.png")))
        return list(zip(local_imgs, remote_imgs))

    all_train_pairs = get_pairs("train")
    all_val_pairs   = get_pairs("val")

    train_dataset = []
    val_dataset   = []

    for rsi in LIGHT_RSI_LIST:
        # 隨機抽取
        train_pairs = random.sample(all_train_pairs,
                                    min(NUM_PER_RSI_TRAIN, len(all_train_pairs)))
        val_pairs   = random.sample(all_val_pairs,
                                    min(NUM_PER_RSI_VAL,   len(all_val_pairs)))

        train_data = generate_for_rsi(rsi, train_pairs, tx_model,
                                      desc=f"Train RSI={rsi:g}")
        val_data   = generate_for_rsi(rsi, val_pairs,   tx_model,
                                      desc=f"Val   RSI={rsi:g}")

        train_dataset.extend(train_data)
        val_dataset.extend(val_data)

    # 儲存
    torch.save(train_dataset, "sdd_diffusion_dataset_light_train.pt")
    torch.save(val_dataset,   "sdd_diffusion_dataset_light_val.pt")

    print(f"\n✅ 完成")
    print(f"   sdd_diffusion_dataset_light_train.pt  ({len(train_dataset)} 筆)")
    print(f"   sdd_diffusion_dataset_light_val.pt    ({len(val_dataset)} 筆)")
    print(f"\n下一步：python finetune_light_zone.py")


if __name__ == "__main__":
    main()
