#!/usr/bin/env python3
"""
generate_kong_dataset_v2.py
Kong et al. TVT 2022 - 修正版訓練資料生成

核心修正：
  - MLP target 改成「LS 線性消除後的 y_tilde」
    即讓 MLP 學習從 feature 直接預測 y_tilde，
    相當於學習非線性殘留補正。
  - 但實際上更穩定的做法是讓 MLP 學習：
    input: feat (preprocessed xd × ĥl)
    target: y_tilde (線性消除後的乾淨殘留)
    推論時: y_final = MLP(feat) 作為 nonlinear SI 估計
            y_clean = y_tilde_new - MLP(feat_new)
  - 每筆資料取連續 chunk 而非隨機單點

實際上最正確的對應：
  feat[t] → 非線性 SI 的估計值 nl_si[t]
  其中 nl_si[t] = y_tilde[t] - label[t]
  （y_tilde 是線性消除後，label 是乾淨 remote）

問題在於 nl_si 數值很小且隨機，難以學習。

改用更穩定的設計：
  feat[t] → y_tilde[t]  （直接預測線性消後的殘留訊號）
  推論時: nl_est[t] = MLP(feat[t])
          y_clean[t] = y_tilde[t] - (nl_est[t] - label_approx)
  
最終採用：直接用 (y_tilde - label) 的 normalized 版本作為 target，
但改用 per-sample normalization 讓數值穩定。
"""

import os, sys, json, random, subprocess
import numpy as np
import torch
from tqdm import tqdm
from pathlib import Path
import re

sys.path.insert(0, os.getcwd())

# ── 參數 ──────────────────────────────────────────────────────────────────
ROOT_DIR    = "data/div2k_robust"
NTSCC_CKPT  = "checkpoints/PSNR_SNR=10_gaussian/ntscc_hyperprior_quality_4_psnr.pth"
MEST        = 13
NUM_TRAIN   = 3000
NUM_VAL     = 300
RSI_SCALE   = 3150000.0
SEED        = 42
CHUNK_SIZE  = 256   # 每個 chunk 取連續 256 個 time step
CHUNKS_PER_SIG = 8  # 每筆訊號取幾個 chunk
# ────────────────────────────────────────────────────────────────────────────


def load_complex_full(path):
    """讀取完整長度複數訊號，不截斷"""
    return np.load(path).flatten().astype(np.complex64)


def collect_pairs(split, max_pairs=None):
    local_dir  = Path(ROOT_DIR) / split / "local"
    remote_dir = Path(ROOT_DIR) / split / "remote"
    local_imgs  = sorted(local_dir.glob("*.png"))
    remote_imgs = sorted(remote_dir.glob("*.png"))
    pairs = list(zip(local_imgs, remote_imgs))
    if max_pairs:
        pairs = pairs[:max_pairs]
    return pairs


def run_toy_analog(local_img, remote_img, rsi_scale):
    """跑 toy analog（50dB oracle）並回傳 xd, yd, label"""
    cfg_path = Path("config.py")
    orig = cfg_path.read_text()
    new  = re.sub(r"RSI_SCALE\s*=\s*[\d.]+", f"RSI_SCALE = {rsi_scale}", orig)
    cfg_path.write_text(new)

    try:
        cmd = [
            "python", "run_sdd_final.py",
            "--local",     str(local_img),
            "--remote",    str(remote_img),
            "--rsi-scale", str(rsi_scale),
            "--toy-analog",
            "--no-digital-sic",
            "--no-normalize",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            return None
    finally:
        cfg_path.write_text(orig)

    try:
        xd    = load_complex_full("bridge_tx/x_tx.npy")
        yd    = load_complex_full("bridge/y_adc.npy")
        label = load_complex_full("bridge_tx_remote/x_tx.npy")
        return xd, yd, label
    except Exception:
        return None


def ls_estimate_channel(xd, yd, mest):
    """LS 估計線性 SI channel，回傳 ĥl 和 y_tilde"""
    L = len(xd)
    L_trunc = L - mest
    X = np.zeros((L_trunc, mest), dtype=np.complex64)
    for i in range(mest):
        X[:, i] = xd[mest - 1 - i: L - 1 - i]

    y_trunc = yd[mest:]
    try:
        hl, _, _, _ = np.linalg.lstsq(X, y_trunc, rcond=None)
    except Exception:
        hl = np.zeros(mest, dtype=np.complex64)

    y_linear_si = X @ hl
    y_tilde_trunc = y_trunc - y_linear_si  # 線性消除後

    # 補回前 mest 個（用原始 yd）
    y_tilde = np.concatenate([yd[:mest], y_tilde_trunc]).astype(np.complex64)
    return hl, y_tilde


def make_features_full(xd, hl, mest):
    """
    對整段訊號做 preprocessor，回傳 (L, 2*mest) float32
    前 mest 個 time step 補零
    """
    L = len(xd)
    L_trunc = L - mest
    feats = []
    for i in range(mest):
        prod = hl[i] * xd[mest - 1 - i: L - 1 - i]
        feats.append(prod.real.astype(np.float32))
        feats.append(prod.imag.astype(np.float32))
    feat_trunc = np.stack(feats, axis=1)  # (L_trunc, 2*mest)
    pad = np.zeros((mest, 2 * mest), dtype=np.float32)
    feat_arr = np.concatenate([pad, feat_trunc], axis=0)  # (L, 2*mest)
    return feat_arr


def extract_chunks(feat_arr, y_tilde, label, mest, chunk_size, n_chunks, rng):
    """
    從整段訊號中隨機抽取 n_chunks 個連續 chunk。
    每個 chunk:
      input : feat_arr[t:t+chunk_size]  (chunk_size, 2*mest)
      target: nl_si[t:t+chunk_size]     (chunk_size, 2)
        其中 nl_si = y_tilde - label_aligned（非線性殘留）
    """
    L = len(y_tilde)
    # label 和 y_tilde 長度可能不同（pilot 導致），取最短
    L_common = min(L, len(label))
    nl_si = y_tilde[:L_common] - label[:L_common]  # 非線性 SI 估計目標

    # 計算 nl_si 的 std 用於 normalization
    nl_std = float(np.std(nl_si)) + 1e-8

    chunks = []
    max_start = L_common - chunk_size - mest
    if max_start <= mest:
        return chunks

    starts = rng.choice(max_start - mest, size=min(n_chunks, max_start - mest), replace=False)
    starts = starts + mest  # 跳過前 mest 個補零的位置

    for t in starts:
        feat_chunk = feat_arr[t: t + chunk_size]     # (chunk_size, 2*mest)
        nl_chunk   = nl_si[t: t + chunk_size]         # (chunk_size,) complex

        if len(feat_chunk) < chunk_size or len(nl_chunk) < chunk_size:
            continue

        # 轉成 real (chunk_size, 2)
        nl_real = np.stack([nl_chunk.real, nl_chunk.imag], axis=1).astype(np.float32)

        # per-chunk normalization（讓數值 scale 穩定）
        nl_real_norm = nl_real / nl_std

        chunks.append({
            "feat":    torch.from_numpy(feat_chunk),           # (chunk_size, 2*mest)
            "target":  torch.from_numpy(nl_real_norm),         # (chunk_size, 2)
            "nl_std":  float(nl_std),                          # 用於反normalization
        })
    return chunks


def generate_split(split, num_signals, rsi_scale, seed):
    rng = np.random.default_rng(seed)
    random.seed(seed)

    pairs = collect_pairs(split)
    if not pairs:
        print(f"⚠️  找不到 {split} 資料，跳過")
        return []

    selected = [random.choice(pairs) for _ in range(num_signals)]

    all_chunks = []
    errors = 0

    for local_img, remote_img in tqdm(selected, desc=f"[{split}]"):
        result = run_toy_analog(local_img, remote_img, rsi_scale)
        if result is None:
            errors += 1
            continue

        xd, yd, label = result

        # LS 估計通道
        hl, y_tilde = ls_estimate_channel(xd, yd, MEST)

        # 做 preprocessor
        feat_arr = make_features_full(xd, hl, MEST)

        # 抽 chunks
        chunks = extract_chunks(feat_arr, y_tilde, label, MEST,
                                CHUNK_SIZE, CHUNKS_PER_SIG, rng)
        all_chunks.extend(chunks)

    print(f"  {split}: {len(selected) - errors} 筆訊號成功，"
          f"{errors} 筆失敗，共 {len(all_chunks)} 個 chunks")
    return all_chunks


def main():
    print("=" * 60)
    print("Kong et al. TVT 2022 - 訓練資料生成 v2")
    print(f"  mest={MEST}, chunk_size={CHUNK_SIZE}, chunks_per_sig={CHUNKS_PER_SIG}")
    print(f"  train signals={NUM_TRAIN}, val signals={NUM_VAL}")
    print(f"  RSI_SCALE={RSI_SCALE}")
    print("=" * 60)

    train_chunks = generate_split("train", NUM_TRAIN, RSI_SCALE, SEED)
    val_chunks   = generate_split("val",   NUM_VAL,   RSI_SCALE, SEED + 1)

    torch.save(train_chunks, "kong_dataset_v2_train.pt")
    torch.save(val_chunks,   "kong_dataset_v2_val.pt")

    print(f"\n✅ 儲存完成")
    print(f"   kong_dataset_v2_train.pt  ({len(train_chunks)} chunks)")
    print(f"   kong_dataset_v2_val.pt    ({len(val_chunks)} chunks)")


if __name__ == "__main__":
    main()