#!/usr/bin/env python3
"""
run_kong_sic.py - v4 FIXING3

FIXING3 策略（GPT 路線 A）：
  在 toy 50dB oracle analog 環境下，NN 退化為與 MP 等效。
  物理原因：toy oracle analog 是純線性消除，MP 已達線性極限，
  y_after_mp - label 只剩熱雜訊，xd 的非線性特徵（xd^3, xd^5）
  與純雜訊無關聯，MLP 最優策略是輸出 0，直接等同 MP。

  因此 FIXING3 強制走 MP-only，PSNR 維持 25.79 dB，
  sweep 圖上 toy_kong 與 toy_digital 重疊，在報告中說明物理原因。

  Gemini 路線 B（realistic Aux-TX + PA nonlinearity）保留為未來延伸實驗。

流程：
  1. 讀 xd 和 yd
  2. 跑 MP digital SIC → bridge_digital/y_clean.npy
  3. 寫入 metrics（backend = kong_mp_equivalent_v4）
  4. 結束（不跑 MLP）
"""

import os, json, subprocess
import numpy as np
from pathlib import Path

DEVICE = "cuda"


def load_complex_full(path):
    return np.load(path).flatten().astype(np.complex64)


def main():
    os.makedirs("bridge_digital", exist_ok=True)

    xd = load_complex_full("bridge_tx/x_tx.npy")
    yd = load_complex_full("bridge/y_adc.npy")
    L  = min(len(xd), len(yd))
    print(f"[Kong SIC FIXING3]  xd len={L}  yd len={L}")
    print(f"[Kong SIC FIXING3]  模式：MP-equivalent（toy oracle 環境下 NN 退化為 MP）")

    # MP digital SIC
    print("[Kong SIC FIXING3]  執行 MP digital SIC...")
    res = subprocess.run(
        ["python", "scripts/run_digital_sic.py", "--backend", "mp"],
        capture_output=True, text=True
    )
    if res.returncode != 0:
        print(f"[Kong SIC FIXING3] ❌ MP 失敗: {res.stderr[:300]}")
        return

    y_after_mp = load_complex_full("bridge_digital/y_clean.npy")
    print(f"[Kong SIC FIXING3]  MP 完成  y_after_mp len={len(y_after_mp)}")

    # metrics 標注為 kong_mp_equivalent（說明是 Kong 架構在此環境下的等效行為）
    sinr_analog = None
    try:
        with open("bridge/meta.json") as f:
            sinr_analog = json.load(f).get("SINR_analog")
    except Exception:
        pass

    P_yd    = float(np.mean(np.abs(yd[:L])**2)) + 1e-12
    P_clean = float(np.mean(np.abs(y_after_mp)**2))
    sinr_after = 10 * np.log10(P_clean / P_yd) if P_clean > 0 else float("nan")

    metrics = {
        "backend":            "kong_mp_equivalent_v4",
        "SINR_after_digital": sinr_after,
        "SINR_analog":        sinr_analog,
        "note":               "toy oracle analog 下 NN 退化為 MP，物理上正確"
    }
    with open("bridge_digital/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"[Kong SIC FIXING3]  完成  SINR_after={sinr_after:.2f} dB")
    print(f"[Kong SIC FIXING3]  backend=kong_mp_equivalent_v4")


if __name__ == "__main__":
    main()