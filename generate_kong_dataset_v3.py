#!/usr/bin/env python3
"""
generate_kong_dataset_v3.py
Kong et al. TVT 2022 - v3 修正版

核心修正：兩次模擬分開估 channel 和做消除
  Pass 1：local TX + remote TX → y_adc（含 desired + SI）
  Pass 2：local TX + remote=0  → y_si_only（只有 SI，無 desired 汙染）
  
  用 y_si_only 估 ĥl，再對 y_adc 做線性消除
  這樣 y_tilde 品質才是對的，MLP 才能學到有用的非線性殘留

v1/v2 失敗根本原因：
  LS 用混有 desired signal 的 y_adc 估 channel，
  估出的 ĥl 被 remote 汙染，y_tilde = y_adc - X@ĥl
  把部分 remote signal 也消掉了，PSNR 直接爛到 11 dB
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
MEST        = 13
NUM_TRAIN   = 20
NUM_VAL     = 5
RSI_SCALE   = 3150000.0
SEED        = 42
CHUNK_SIZE  = 256
CHUNKS_PER_SIG = 8
GLOBAL_NL_STD = None   # 跑完後統計，寫入 kong_v3_stats.json
# ────────────────────────────────────────────────────────────────────────────


def load_complex_full(path):
    return np.load(path).flatten().astype(np.complex64)


def collect_pairs(split):
    local_dir  = Path(ROOT_DIR) / split / "local"
    remote_dir = Path(ROOT_DIR) / split / "remote"
    local_imgs  = sorted(local_dir.glob("*.png"))
    remote_imgs = sorted(remote_dir.glob("*.png"))
    return list(zip(local_imgs, remote_imgs))


def set_rsi_in_config(rsi_scale):
    cfg_path = Path("config.py")
    orig = cfg_path.read_text()
    new  = re.sub(r"RSI_SCALE\s*=\s*[\d.]+", f"RSI_SCALE = {rsi_scale}", orig)
    cfg_path.write_text(new)
    return orig


def restore_config(orig):
    Path("config.py").write_text(orig)


def run_pass1(local_img, remote_img, rsi_scale):
    """Pass 1：正常雙向傳輸，取得 xd, y_adc, label"""
    orig = set_rsi_in_config(rsi_scale)
    try:
        cmd = [
            "python", "run_sdd_final.py",
            "--local",     str(local_img),
            "--remote",    str(remote_img),
            "--rsi-scale", str(rsi_scale),
            "--toy-analog", "--no-digital-sic", "--no-normalize",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            return None
    finally:
        restore_config(orig)

    try:
        xd    = load_complex_full("bridge_tx/x_tx.npy")           # local TX
        y_adc = load_complex_full("bridge/y_adc.npy")             # desired + SI + noise
        label = load_complex_full("bridge_tx_remote/x_tx.npy")    # clean remote
        return xd, y_adc, label
    except Exception:
        return None


def run_pass2_si_only(rsi_scale):
    """
    Pass 2：直接呼叫 run_analog_semantic_toy.py --si-only
    x_remote = 0，bridge/y_adc.npy 就是純 SI 接收訊號
    
    注意：bridge_tx 和 bridge_tx_remote 必須已由 run_pass1 建立好
    這裡只跑類比模擬，不跑 TX pipeline
    """
    orig = set_rsi_in_config(rsi_scale)
    try:
        cmd = ["python", "run_analog_semantic_toy.py", "--si-only"]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            return None
    finally:
        restore_config(orig)

    # 從 bridge_si_only/ 讀，不碰主流程的 bridge/
    try:
        return load_complex_full("bridge_si_only/y_adc.npy")
    except Exception:
        return None


def ls_estimate_clean(xd, y_si_only, mest):
    """
    用純 SI 訊號估 channel（不被 desired signal 汙染）
    """
    L = len(xd)
    L_trunc = L - mest
    X = np.zeros((L_trunc, mest), dtype=np.complex64)
    for i in range(mest):
        X[:, i] = xd[mest - 1 - i: L - 1 - i]

    y_trunc = y_si_only[mest:]
    # 長度對齊
    min_len = min(len(X), len(y_trunc))
    X = X[:min_len]
    y_trunc = y_trunc[:min_len]

    try:
        hl, _, _, _ = np.linalg.lstsq(X, y_trunc, rcond=None)
    except Exception:
        hl = np.zeros(mest, dtype=np.complex64)
    return hl


def apply_linear_cancel(xd, y_adc, hl, mest):
    """用估好的 ĥl 對 y_adc 做線性消除，回傳全長 y_tilde"""
    L = len(xd)
    L_trunc = L - mest
    X = np.zeros((L_trunc, mest), dtype=np.complex64)
    for i in range(mest):
        X[:, i] = xd[mest - 1 - i: L - 1 - i]

    y_linear_si = X @ hl
    y_tilde_trunc = y_adc[mest:mest + L_trunc] - y_linear_si

    # 補回前 mest 個
    y_tilde = np.concatenate([y_adc[:mest], y_tilde_trunc]).astype(np.complex64)
    return y_tilde


def make_features_full(xd, hl, mest):
    """Preprocessor：Re/Im(ĥl[i] * xd[n-i])，全長，前 mest 補零"""
    L = len(xd)
    L_trunc = L - mest
    feats = []
    for i in range(mest):
        prod = hl[i] * xd[mest - 1 - i: L - 1 - i]
        feats.append(prod.real.astype(np.float32))
        feats.append(prod.imag.astype(np.float32))
    feat_trunc = np.stack(feats, axis=1)
    pad = np.zeros((mest, 2 * mest), dtype=np.float32)
    return np.concatenate([pad, feat_trunc], axis=0)


def extract_chunks_v3(feat_arr, y_tilde, label, mest, chunk_size, n_chunks, rng):
    """
    target = y_tilde - label（非線性殘留，raw 不做 per-chunk normalization）
    存 raw target，訓練時再除以 GLOBAL_NL_STD
    """
    L = len(y_tilde)
    L_common = min(L, len(label))
    nl_si = y_tilde[:L_common] - label[:L_common]

    chunks = []
    max_start = L_common - chunk_size - mest
    if max_start <= mest:
        return chunks, []

    nl_std_list = []
    starts = rng.choice(max_start - mest, size=min(n_chunks, max_start - mest), replace=False)
    starts = starts + mest

    for t in starts:
        feat_chunk = feat_arr[t: t + chunk_size]
        nl_chunk   = nl_si[t: t + chunk_size]

        if len(feat_chunk) < chunk_size or len(nl_chunk) < chunk_size:
            continue

        # raw target（不正規化，統一由訓練腳本除以 GLOBAL_NL_STD）
        nl_real = np.stack([nl_chunk.real, nl_chunk.imag], axis=1).astype(np.float32)
        nl_std  = float(np.std(nl_real)) + 1e-8
        nl_std_list.append(nl_std)

        chunks.append({
            "feat":   torch.from_numpy(feat_chunk),   # (chunk_size, 2*mest)
            "target": torch.from_numpy(nl_real),       # (chunk_size, 2) raw
        })
    return chunks, nl_std_list


def generate_split(split, num_signals, rsi_scale, seed):
    rng = np.random.default_rng(seed)
    random.seed(seed)

    pairs = collect_pairs(split)
    if not pairs:
        print(f"⚠️  找不到 {split} 資料，跳過")
        return [], []

    selected = [random.choice(pairs) for _ in range(num_signals)]

    all_chunks = []
    all_stds   = []
    errors = 0

    for local_img, remote_img in tqdm(selected, desc=f"[{split}]"):
        # Pass 1：正常雙向
        r1 = run_pass1(local_img, remote_img, rsi_scale)
        if r1 is None:
            errors += 1
            continue
        xd, y_adc, label = r1

        # Pass 2：SI-only（用 local 當 remote 近似）
        y_si_only = run_pass2_si_only(rsi_scale)
        if y_si_only is None:
            errors += 1
            continue

        # 長度對齊
        L = min(len(xd), len(y_adc), len(y_si_only))
        xd = xd[:L]; y_adc = y_adc[:L]; y_si_only = y_si_only[:L]

        # 用 SI-only 估 channel
        hl = ls_estimate_clean(xd, y_si_only, MEST)

        # 用估好的 hl 消除 y_adc
        y_tilde = apply_linear_cancel(xd, y_adc, hl, MEST)

        # Feature
        feat_arr = make_features_full(xd, hl, MEST)

        # Chunks（raw target）
        chunks, stds = extract_chunks_v3(feat_arr, y_tilde, label, MEST,
                                          CHUNK_SIZE, CHUNKS_PER_SIG, rng)
        all_chunks.extend(chunks)
        all_stds.extend(stds)

    print(f"  {split}: {len(selected) - errors} 筆成功，"
          f"{errors} 筆失敗，共 {len(all_chunks)} chunks")
    return all_chunks, all_stds


def main():
    print("=" * 60)
    print("Kong et al. TVT 2022 - 資料生成 v3")
    print("  核心修正：用 SI-only 估 channel，避免 desired signal 汙染")
    print(f"  mest={MEST}, chunk_size={CHUNK_SIZE}, chunks_per_sig={CHUNKS_PER_SIG}")
    print(f"  train={NUM_TRAIN}, val={NUM_VAL}, RSI={RSI_SCALE}")
    print("=" * 60)

    train_chunks, train_stds = generate_split("train", NUM_TRAIN, RSI_SCALE, SEED)
    val_chunks,   val_stds   = generate_split("val",   NUM_VAL,   RSI_SCALE, SEED + 1)

    # 統計 global nl_std
    all_stds = train_stds + val_stds
    global_std = float(np.mean(all_stds)) if all_stds else 1.0
    stats = {
        "global_nl_std_mean":   global_std,
        "global_nl_std_median": float(np.median(all_stds)) if all_stds else 1.0,
        "global_nl_std_std":    float(np.std(all_stds)) if all_stds else 0.0,
        "n_train_chunks": len(train_chunks),
        "n_val_chunks":   len(val_chunks),
    }
    with open("kong_v3_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    torch.save(train_chunks, "kong_dataset_v3_train.pt")
    torch.save(val_chunks,   "kong_dataset_v3_val.pt")

    print(f"\n✅ 儲存完成")
    print(f"   kong_dataset_v3_train.pt  ({len(train_chunks)} chunks)")
    print(f"   kong_dataset_v3_val.pt    ({len(val_chunks)} chunks)")
    print(f"   global_nl_std_mean = {global_std:.6f}  → 填入 train/infer 腳本")
    print(f"   kong_v3_stats.json")


if __name__ == "__main__":
    main()