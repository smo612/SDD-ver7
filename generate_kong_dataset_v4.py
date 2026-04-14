#!/usr/bin/env python3
"""
generate_kong_dataset_v4.py
Kong et al. TVT 2022 - v4

核心改動：
  - 線性前端改用 MP（取代 13-tap LS）
  - MP 消完後 y_after_mp 品質 = toy_digital 水準（PSNR ~25 dB）
  - MLP 學習 y_after_mp - label（MP 之後的非線性殘留）
  - 推論時：y_clean = y_after_mp - MLP(feat)

為什麼這樣能超過 MP：
  MP 消除後仍有非線性殘留（PA 高次諧波）
  MLP 從 xd 的非線性特徵估計這個殘留並消除
  理論上能比純 MP 再多消幾 dB

資料生成流程：
  1. 跑 run_sdd_final.py --no-digital-sic → 取得 xd, y_adc, label（Aux-TX realistic）
  2. 跑 scripts/run_digital_sic.py --backend mp → 取得 y_after_mp
  3. feat = nonlinear features from xd（PA 高次項）
  4. target = y_after_mp - label（MP 後殘留，raw）
  5. 統計 global_nl_std，存 kong_v4_stats.json

修改記錄：
  - train 跑完立刻存 .pt，避免 val 中斷時 train 資料也丟失
  - generate_split 支援 checkpoint（每 500 筆存一次中間結果）
"""

import os, sys, json, random, subprocess
import numpy as np
import torch
from tqdm import tqdm
from pathlib import Path
import re

sys.path.insert(0, os.getcwd())

# ── 參數 ──────────────────────────────────────────────────────────────────
ROOT_DIR       = "data/div2k_robust"
MEST           = 13         # nonlinear feature 的 tap 數
NL_ORDER       = 3          # 非線性特徵的最高次數（1, 3, 5）PA 主要是奇次諧波
NUM_TRAIN      = 3000
NUM_VAL        = 300
RSI_SCALE      = 3150000.0
SEED           = 42
CHUNK_SIZE     = 256
CHUNKS_PER_SIG = 8
CKPT_EVERY     = 500        # 每幾筆存一次 checkpoint
# ────────────────────────────────────────────────────────────────────────────

N_INPUT = 2 * MEST * NL_ORDER  # real+imag × mest taps × nl_order 次項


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


def run_auxtx_analog_and_mp(local_img, remote_img, rsi_scale):
    """
    跑 Aux-TX realistic analog + MP digital，取得：
      xd         : local TX（SI 來源）
      y_after_mp : MP 消除後的訊號
      label      : clean remote TX
    """
    orig = set_rsi_in_config(rsi_scale)
    try:
        # Step 1: TX + Aux-TX realistic analog（不加 --toy-analog）
        cmd = [
            "python", "run_sdd_final.py",
            "--local",     str(local_img),
            "--remote",    str(remote_img),
            "--rsi-scale", str(rsi_scale),
            "--no-digital-sic",
            "--no-normalize",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            return None

        # Step 2: MP digital SIC
        cmd2 = ["python", "scripts/run_digital_sic.py", "--backend", "mp"]
        res2 = subprocess.run(cmd2, capture_output=True, text=True)
        if res2.returncode != 0:
            return None

    finally:
        restore_config(orig)

    try:
        xd         = load_complex_full("bridge_tx/x_tx.npy")
        y_after_mp = load_complex_full("bridge_digital/y_clean.npy")
        label      = load_complex_full("bridge_tx_remote/x_tx.npy")
        return xd, y_after_mp, label
    except Exception:
        return None


def make_nl_features(xd, mest, nl_order):
    """
    非線性特徵：對 xd 的滑窗版本取奇次冪
    輸入: xd (L,) complex
    輸出: feat (L, 2 * mest * nl_order) float32

    feat[t, :] = [Re(xd[t-i]^(2k-1)), Im(xd[t-i]^(2k-1))]
                 for i in range(mest), k in range(1, nl_order+1)
    前 mest 個 time step 補零
    """
    L = len(xd)
    orders = [2 * k - 1 for k in range(1, nl_order + 1)]  # [1, 3, 5, ...]

    feats = []
    for i in range(mest):
        seg = xd[mest - 1 - i: L - 1 - i]   # (L-mest,)
        for p in orders:
            r = np.abs(seg)
            seg_p = (seg / (r + 1e-12)) * (r ** p)   # 保持相位，只對振幅取次方
            feats.append(seg_p.real.astype(np.float32))
            feats.append(seg_p.imag.astype(np.float32))

    feat_trunc = np.stack(feats, axis=1)   # (L-mest, 2*mest*nl_order)
    pad = np.zeros((mest, feat_trunc.shape[1]), dtype=np.float32)
    feat_full = np.concatenate([pad, feat_trunc], axis=0)  # (L, ...)
    return feat_full


def extract_chunks_v4(feat_arr, y_after_mp, label, mest, chunk_size, n_chunks, rng):
    """
    target = y_after_mp - label（MP 後的非線性殘留，raw）
    """
    L = len(y_after_mp)
    L_common = min(L, len(label))
    nl_residual = y_after_mp[:L_common] - label[:L_common]

    chunks = []
    nl_stds = []
    max_start = L_common - chunk_size - mest
    if max_start <= mest:
        return chunks, nl_stds

    starts = rng.choice(max_start - mest,
                        size=min(n_chunks, max_start - mest),
                        replace=False)
    starts = starts + mest

    for t in starts:
        feat_chunk = feat_arr[t: t + chunk_size]
        nl_chunk   = nl_residual[t: t + chunk_size]

        if len(feat_chunk) < chunk_size or len(nl_chunk) < chunk_size:
            continue

        nl_real = np.stack([nl_chunk.real, nl_chunk.imag], axis=1).astype(np.float32)
        nl_std  = float(np.std(nl_real)) + 1e-8
        nl_stds.append(nl_std)

        chunks.append({
            "feat":   torch.from_numpy(feat_chunk),  # (chunk_size, N_INPUT)
            "target": torch.from_numpy(nl_real),      # (chunk_size, 2) raw
        })
    return chunks, nl_stds


def generate_split(split, num_signals, rsi_scale, seed, ckpt_path=None):
    """
    ckpt_path: 若指定，每 CKPT_EVERY 筆存一次中間 checkpoint，
               下次可從此繼續（目前實作為從頭跑，checkpoint 只防止全丟）
    """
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

    for idx, (local_img, remote_img) in enumerate(tqdm(selected, desc=f"[{split}]")):
        result = run_auxtx_analog_and_mp(local_img, remote_img, rsi_scale)
        if result is None:
            errors += 1
            continue

        xd, y_after_mp, label = result
        L = min(len(xd), len(y_after_mp), len(label))
        xd = xd[:L]; y_after_mp = y_after_mp[:L]; label = label[:L]

        feat_arr = make_nl_features(xd, MEST, NL_ORDER)

        chunks, stds = extract_chunks_v4(feat_arr, y_after_mp, label,
                                          MEST, CHUNK_SIZE, CHUNKS_PER_SIG, rng)
        all_chunks.extend(chunks)
        all_stds.extend(stds)

        # ── Checkpoint：每 CKPT_EVERY 筆存一次，防止中途崩潰全丟 ──
        if ckpt_path and (idx + 1) % CKPT_EVERY == 0:
            torch.save(all_chunks, ckpt_path)
            print(f"\n  💾 checkpoint 已儲存（{idx+1}/{num_signals} 筆，{len(all_chunks)} chunks）→ {ckpt_path}")

    print(f"  {split}: {len(selected) - errors} 筆成功，"
          f"{errors} 筆失敗，共 {len(all_chunks)} chunks")
    return all_chunks, all_stds


def main():
    print("=" * 60)
    print("Kong et al. TVT 2022 - 資料生成 v4")
    print("  類比前端：Aux-TX realistic analog（含 PA nonlinearity）")
    print("  線性前端：MP（取代 13-tap LS）")
    print("  MLP target：MP 後的非線性殘留")
    print(f"  mest={MEST}, nl_order={NL_ORDER}, N_INPUT={N_INPUT}")
    print(f"  chunk_size={CHUNK_SIZE}, chunks_per_sig={CHUNKS_PER_SIG}")
    print(f"  train={NUM_TRAIN}, val={NUM_VAL}, RSI={RSI_SCALE}")
    print(f"  checkpoint 每 {CKPT_EVERY} 筆存一次")
    print("=" * 60)

    # ── TRAIN ──────────────────────────────────────────────────────────────
    train_chunks, train_stds = generate_split(
        "train", NUM_TRAIN, RSI_SCALE, SEED,
        ckpt_path="kong_dataset_v4_train_ckpt.pt"
    )

    # train 跑完立刻存，不等 val
    torch.save(train_chunks, "kong_dataset_v4_train.pt")
    print(f"\n✅ train 已儲存：kong_dataset_v4_train.pt ({len(train_chunks)} chunks)")

    # 存 train-only stats（val 中斷時至少有這份）
    train_global_std = float(np.mean(train_stds)) if train_stds else 1.0
    stats_partial = {
        "global_nl_std_mean":   train_global_std,
        "global_nl_std_median": float(np.median(train_stds)) if train_stds else 1.0,
        "global_nl_std_std":    float(np.std(train_stds)) if train_stds else 0.0,
        "n_train_chunks":       len(train_chunks),
        "n_val_chunks":         "PENDING",
        "n_input":              N_INPUT,
        "mest":                 MEST,
        "nl_order":             NL_ORDER,
        "note":                 "train-only stats，val 完成後會更新"
    }
    with open("kong_v4_stats.json", "w") as f:
        json.dump(stats_partial, f, indent=2)
    print(f"   train global_nl_std = {train_global_std:.6f}（已存 kong_v4_stats.json）")

    # ── VAL ────────────────────────────────────────────────────────────────
    val_chunks, val_stds = generate_split(
        "val", NUM_VAL, RSI_SCALE, SEED + 1,
        ckpt_path="kong_dataset_v4_val_ckpt.pt"
    )

    torch.save(val_chunks, "kong_dataset_v4_val.pt")
    print(f"\n✅ val 已儲存：kong_dataset_v4_val.pt ({len(val_chunks)} chunks)")

    # ── 最終 stats（train + val 合併）──────────────────────────────────────
    all_stds = train_stds + val_stds
    global_std = float(np.mean(all_stds)) if all_stds else 1.0
    stats_final = {
        "global_nl_std_mean":   global_std,
        "global_nl_std_median": float(np.median(all_stds)) if all_stds else 1.0,
        "global_nl_std_std":    float(np.std(all_stds)) if all_stds else 0.0,
        "n_train_chunks":       len(train_chunks),
        "n_val_chunks":         len(val_chunks),
        "n_input":              N_INPUT,
        "mest":                 MEST,
        "nl_order":             NL_ORDER,
    }
    with open("kong_v4_stats.json", "w") as f:
        json.dump(stats_final, f, indent=2)

    # checkpoint 清理（跑完就不需要了）
    for ckpt in ["kong_dataset_v4_train_ckpt.pt", "kong_dataset_v4_val_ckpt.pt"]:
        if Path(ckpt).exists():
            Path(ckpt).unlink()

    print(f"\n{'='*60}")
    print(f"✅ 全部完成")
    print(f"   kong_dataset_v4_train.pt  ({len(train_chunks)} chunks)")
    print(f"   kong_dataset_v4_val.pt    ({len(val_chunks)} chunks)")
    print(f"   global_nl_std_mean = {global_std:.6f}")
    print(f"   kong_v4_stats.json")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()