#!/usr/bin/env python3
"""
sweep.py - SDD 物理層極限壓力測試（六條比較線版）

六條線說明（ai_comp 模式）：
  1. precomp_analog    - Aux-TX realistic + Analog Only
  2. precomp_digital   - Aux-TX realistic + MP
  3. precomp_diffusion - Aux-TX realistic + Adaptive Diffusion  ← 主貢獻
  4. precomp_kong      - Aux-TX realistic + Kong NN             ← 路線 B 新增
  5. toy_digital       - TOY 50dB oracle + MP（IBFD-SC 2025 paper baseline）
  6. toy_kong          - TOY 50dB oracle + Kong NN（= MP-equivalent，FIXING3）

x 軸對齊說明：
  old_sdd 因為沒有 PA nonlinearity，同樣 rsi_scale 下的 sinr_pre 比其他線
  偏移約 4-6 dB，導致圖表 x 軸多出不屬於其他線的點。
  修正方式：繪圖時 old_sdd 的 x 值強制使用同 rsi_scale 對應的
  precomp_analog 的 sinr_pre，確保所有線在相同 rsi_scale 下對齊同一 x 座標。

視覺化說明（--visualize flag）：
  每個 run_tag × rsi_scale 跑完後，自動呼叫 visualize_sdd_results.py
  把重建圖存到對應的 out_dir/result_visual.png（compact 版）
"""

import argparse
import json
import time
import shutil
import subprocess
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


DEFAULT_LOCAL  = "data/kodak/kodim01.png"
DEFAULT_REMOTE = "data/kodak/kodim24.png"
RSI_SCALE_LIST = [10000, 50000, 100000, 250000, 1000000, 3150000, 10000000]
USE_NO_NORMALIZE = True


def get_cmd_args(run_tag):
    if run_tag == 'ideal_analog':
        return ['--no-digital-sic', '--aux-disable-iqpa', 'True']
    elif run_tag == 'precomp_analog':
        return ['--no-digital-sic', '--aux-disable-iqpa', 'False']
    elif run_tag == 'ideal_digital':
        return ['--backend', 'mp', '--aux-disable-iqpa', 'True']
    elif run_tag == 'precomp_digital':
        return ['--backend', 'mp', '--aux-disable-iqpa', 'False']
    elif run_tag == 'ideal_diffusion':
        return ['--use-diffusion', '--aux-disable-iqpa', 'True']
    elif run_tag == 'precomp_diffusion':
        return ['--use-diffusion', '--aux-disable-iqpa', 'False']
    elif run_tag == 'precomp_kong':
        return ['--use-kong', '--aux-disable-iqpa', 'False']
    elif run_tag == 'toy_digital':
        return ['--toy-analog', '--backend', 'mp']
    elif run_tag == 'toy_kong':
        return ['--toy-analog', '--use-kong']
    elif run_tag == 'old_sdd_digital':
        return ['--old-sdd', '--backend', 'mp']
    else:
        raise ValueError(f"Unknown run_tag: {run_tag}")


def safe_float(v):
    if v is None or isinstance(v, str):
        return np.nan
    try:
        return float(v)
    except Exception:
        return np.nan


def collect_image_pairs(local_dir, remote_dir, max_pairs=None):
    local_dir  = Path(local_dir)
    remote_dir = Path(remote_dir)
    exts = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp'}

    local_files  = sorted(p for p in local_dir.iterdir()  if p.suffix.lower() in exts)
    remote_files = sorted(p for p in remote_dir.iterdir() if p.suffix.lower() in exts)

    if not local_files:  raise FileNotFoundError(f"找不到圖片：{local_dir}")
    if not remote_files: raise FileNotFoundError(f"找不到圖片：{remote_dir}")

    lmap = {p.name: p for p in local_files}
    rmap = {p.name: p for p in remote_files}
    common = sorted(lmap.keys() & rmap.keys())

    if len(common) >= 2:
        pairs = [(str(lmap[n]), str(rmap[n])) for n in common]
    else:
        n     = min(len(local_files), len(remote_files))
        pairs = [(str(local_files[i]), str(remote_files[i])) for i in range(n)]

    return pairs[:max_pairs] if max_pairs else pairs


def run_visualize(out_dir, rsi_scale, run_tag):
    """
    呼叫 visualize_sdd_results.py，從已存到 out_dir 的 bridge 備份檔讀取結果，
    輸出重建圖到 out_dir/result_visual.png。

    visualize_sdd_results.py 原本讀 bridge_rx/、bridge_digital/、bridge/，
    但 sweep 已在 run_one() 裡把這些檔案備份到 out_dir：
      meta_analog.json       ← bridge/meta.json
      metrics_digital.json   ← bridge_digital/metrics.json
      metrics_rx.json        ← bridge_rx/metrics_remote.json
      img_recon_remote.png   ← bridge_rx/img_recon_remote.png
      img_original_remote.png← bridge_rx/img_original_remote.png

    做法：建立 out_dir/viz_bridge_{rx,digital,analog} 臨時目錄，
    把備份檔複製進去，呼叫 visualize，完成後清理臨時目錄。
    """
    # 建立臨時 bridge 目錄
    tmp_rx      = out_dir / "_viz_bridge_rx"
    tmp_digital = out_dir / "_viz_bridge_digital"
    tmp_analog  = out_dir / "_viz_bridge_analog"
    for d in [tmp_rx, tmp_digital, tmp_analog]:
        d.mkdir(exist_ok=True)

    # 複製備份檔到臨時目錄
    copy_map = {
        (out_dir / "metrics_rx.json"):          tmp_rx      / "metrics_remote.json",
        (out_dir / "img_recon_remote.png"):      tmp_rx      / "img_recon_remote.png",
        (out_dir / "img_original_remote.png"):   tmp_rx      / "img_original_remote.png",
        (out_dir / "metrics_digital.json"):      tmp_digital / "metrics.json",
        (out_dir / "meta_analog.json"):          tmp_analog  / "meta.json",
    }
    missing = []
    for src, dst in copy_map.items():
        if src.exists():
            shutil.copy(src, dst)
        else:
            missing.append(src.name)

    if missing:
        print(f"    [VIZ SKIP] 缺少必要檔案：{missing}")
        _cleanup_viz_dirs(tmp_rx, tmp_digital, tmp_analog)
        return

    output_png = out_dir / "result_visual.png"
    cmd = [
        "python", "visualize_sdd_results.py",
        "--bridge-rx",      str(tmp_rx),
        "--bridge-digital", str(tmp_digital),
        "--bridge-analog",  str(tmp_analog),
        "--output",         str(output_png),
        "--compact",
        "--dpi", "200",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0:
        print(f"    [VIZ OK]  result_visual.png → {output_png}")
    else:
        print(f"    [VIZ ERR] {res.stderr[:200]}")

    _cleanup_viz_dirs(tmp_rx, tmp_digital, tmp_analog)


def _cleanup_viz_dirs(*dirs):
    for d in dirs:
        if d.exists():
            shutil.rmtree(d)


def run_one(rsi_scale, run_tag, local_img, remote_img, out_dir, do_visualize=False):
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "python", "run_sdd_final.py",
        "--local",     local_img,
        "--remote",    remote_img,
        "--rsi-scale", str(rsi_scale),
    ] + get_cmd_args(run_tag)

    if USE_NO_NORMALIZE:
        cmd.append("--no-normalize")

    with open(out_dir / "run_stdout.txt", "w") as f_out:
        t0  = time.time()
        res = subprocess.run(cmd, stdout=f_out, stderr=subprocess.STDOUT, text=True)
        t1  = time.time()

    if res.returncode != 0:
        print(f"    [ERROR] see {out_dir / 'run_stdout.txt'}")

    row = {
        "rsi_scale": rsi_scale, "run_tag": run_tag,
        "local_img": local_img, "remote_img": remote_img,
        "time_sec": t1 - t0,
        "sinr_pre": np.nan, "sinr_after_analog": np.nan,
        "sinr_after_digital": np.nan, "psnr": np.nan,
    }

    try:
        with open("bridge/meta.json") as f: am = json.load(f)
        row["sinr_pre"]          = safe_float(am.get("SINR_pre"))
        row["sinr_after_analog"] = safe_float(am.get("SINR_analog"))
    except Exception: pass

    try:
        with open("bridge_digital/metrics.json") as f: dm = json.load(f)
        row["sinr_after_digital"] = safe_float(dm.get("SINR_after_digital"))
    except Exception: pass

    try:
        with open("bridge_rx/metrics_remote.json") as f: rm = json.load(f)
        row["psnr"] = safe_float(rm.get("psnr"))
    except Exception: pass

    # 備份所有結果到 out_dir
    for src, dst in [
        ("bridge/meta.json",                 "meta_analog.json"),
        ("bridge_digital/metrics.json",       "metrics_digital.json"),
        ("bridge_rx/metrics_remote.json",     "metrics_rx.json"),
        ("bridge_rx/img_recon_remote.png",    "img_recon_remote.png"),
        ("bridge_rx/img_original_remote.png", "img_original_remote.png"),
    ]:
        if Path(src).exists(): shutil.copy(src, out_dir / dst)

    with open(out_dir / "summary.json", "w") as f:
        json.dump(row, f, indent=2,
                  default=lambda x: None if (isinstance(x, float) and np.isnan(x)) else x)

    # 視覺化（若啟用）
    if do_visualize:
        run_visualize(out_dir, rsi_scale, run_tag)

    return row


def load_existing_row(out_dir):
    p = out_dir / "summary.json"
    if p.exists():
        try:
            with open(p) as f: return json.load(f)
        except Exception: return None
    return None


def run_pairs_for_scale(rsi_scale, run_tag, pairs, out_root, force_rerun, do_visualize=False):
    if len(pairs) == 1:
        local_img, remote_img = pairs[0]
        run_name = f"rsi{rsi_scale:g}_{run_tag}"
        out_dir  = out_root / run_name

        if not force_rerun:
            cached = load_existing_row(out_dir)
            if cached is not None:
                print(f"  [CACHED] {run_name}  PSNR={safe_float(cached.get('psnr')):.2f}")
                # 若 cached 但還沒有視覺化圖，補跑
                if do_visualize and not (out_dir / "result_visual.png").exists():
                    run_visualize(out_dir, rsi_scale, run_tag)
                return cached

        print(f"  [RUN]    {run_name}")
        return run_one(rsi_scale, run_tag, local_img, remote_img, out_dir, do_visualize)

    psnr_list = []; sinr_pres = []; sinr_anas = []; total_time = 0.0

    for idx, (local_img, remote_img) in enumerate(pairs):
        lname = Path(local_img).stem; rname = Path(remote_img).stem
        run_name = f"rsi{rsi_scale:g}_{run_tag}_pair{idx:03d}_{lname}_vs_{rname}"
        out_dir  = out_root / run_name

        if not force_rerun:
            cached = load_existing_row(out_dir)
            if cached is not None:
                print(f"  [CACHED] pair {idx+1}/{len(pairs)}  PSNR={safe_float(cached.get('psnr')):.2f}")
                row = cached
                if do_visualize and not (out_dir / "result_visual.png").exists():
                    run_visualize(out_dir, rsi_scale, run_tag)
            else:
                print(f"  [RUN]    pair {idx+1}/{len(pairs)}: {lname} vs {rname}")
                row = run_one(rsi_scale, run_tag, local_img, remote_img, out_dir, do_visualize)
        else:
            print(f"  [RUN]    pair {idx+1}/{len(pairs)}: {lname} vs {rname}")
            row = run_one(rsi_scale, run_tag, local_img, remote_img, out_dir, do_visualize)

        pv = safe_float(row.get("psnr"))
        if not np.isnan(pv): psnr_list.append(pv)
        sinr_pres.append(safe_float(row.get("sinr_pre")))
        sinr_anas.append(safe_float(row.get("sinr_after_analog")))
        total_time += safe_float(row.get("time_sec", 0))

    avg_psnr = float(np.nanmean(psnr_list)) if psnr_list else np.nan
    print(f"  → Avg PSNR over {len(pairs)} pairs: {avg_psnr:.2f} dB")

    agg_dir = out_root / f"rsi{rsi_scale:g}_{run_tag}_AGG"
    agg_dir.mkdir(exist_ok=True)
    agg_row = {
        "rsi_scale": rsi_scale, "run_tag": run_tag, "n_pairs": len(pairs),
        "time_sec": total_time,
        "sinr_pre": float(np.nanmean(sinr_pres)),
        "sinr_after_analog": float(np.nanmean(sinr_anas)),
        "sinr_after_digital": np.nan, "psnr": avg_psnr, "psnr_list": psnr_list,
    }
    with open(agg_dir / "summary.json", "w") as f:
        json.dump(agg_row, f, indent=2,
                  default=lambda x: None if (isinstance(x, float) and np.isnan(x)) else x)
    return agg_row


def build_sinr_lookup(rows):
    lookup = {}
    for r in rows:
        if r.get("run_tag") == "precomp_analog":
            s = r.get("rsi_scale")
            x = safe_float(r.get("sinr_pre"))
            if s is not None and not np.isnan(x):
                lookup[s] = x
    return lookup


def make_plots(rows, tags, labels, colors, markers, linestyles,
               title_suffix, out_root, mode):
    print("\nGenerating Plots...")

    sinr_lookup = build_sinr_lookup(rows)

    # SINR plot（diffusion 無 SINR，跳過）
    plt.figure(figsize=(10, 7))
    for t in tags:
        if 'diffusion' in t: continue
        pts = []
        for r in rows:
            if r["run_tag"] == t:
                if t == 'old_sdd_digital':
                    x = sinr_lookup.get(r.get("rsi_scale"), np.nan)
                else:
                    x = safe_float(r.get("sinr_pre"))
                y = safe_float(r.get("sinr_after_digital"))
                if np.isnan(y): y = safe_float(r.get("sinr_after_analog"))
                if not np.isnan(x) and not np.isnan(y): pts.append((x, y))
        pts.sort(key=lambda v: v[0])
        if pts:
            x_vals, y_vals = zip(*pts)
            plt.plot(x_vals, y_vals, marker=markers.get(t, 'o'), color=colors.get(t, 'black'),
                     label=labels.get(t, t), linewidth=2.5, markersize=9,
                     linestyle=linestyles.get(t, '-'))

    plt.xlabel("Pre-Cancellation SINR (dB)", fontsize=12)
    plt.ylabel("Final Cleaned SINR before RX (dB)", fontsize=12)
    plt.title(f"Final SINR Capability vs Extreme Interference\n{title_suffix}",
              fontsize=14, fontweight='bold')
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend(fontsize=10)
    plt.gca().invert_xaxis()
    plt.tight_layout()
    plt.savefig(out_root / f"plot_sinr_{mode}.png", dpi=300)
    plt.close()

    # PSNR plot
    plt.figure(figsize=(10, 7))
    for t in tags:
        pts = []
        for r in rows:
            if r["run_tag"] == t:
                if t == 'old_sdd_digital':
                    x = sinr_lookup.get(r.get("rsi_scale"), np.nan)
                else:
                    x = safe_float(r.get("sinr_pre"))
                y = safe_float(r.get("psnr"))
                if not np.isnan(x) and not np.isnan(y): pts.append((x, y))
        pts.sort(key=lambda v: v[0])
        if pts:
            x_vals, y_vals = zip(*pts)
            lw = 3.5 if 'diffusion' in t else 2.5
            ms = 12  if 'diffusion' in t else 9
            plt.plot(x_vals, y_vals, marker=markers.get(t, 'o'), color=colors.get(t, 'black'),
                     label=labels.get(t, t), linewidth=lw, markersize=ms,
                     linestyle=linestyles.get(t, '-'))

    plt.axhline(y=30.0, color='green', linestyle=':', linewidth=2,
                label='High Quality Threshold (30 dB)')
    plt.xlabel("Pre-Cancellation SINR (dB)", fontsize=12)
    plt.ylabel("Image PSNR (dB)", fontsize=12)
    plt.title(f"End-to-End Image Quality vs Extreme Interference\n{title_suffix}",
              fontsize=14, fontweight='bold')
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend(fontsize=10)
    plt.gca().invert_xaxis()
    plt.tight_layout()
    plt.savefig(out_root / f"plot_psnr_{mode}.png", dpi=300)
    plt.close()

    print(f"  plot_sinr_{mode}.png")
    print(f"  plot_psnr_{mode}.png")


def make_visual_grid(out_root, tags, labels, rsi_scales, mode):
    """
    sweep 全部跑完後，把每個 run_tag × rsi_scale 的 result_visual.png
    組成一張大 grid 圖，存到 out_root/visual_grid_{mode}.png。

    layout：row = rsi_scale（由重到輕），col = run_tag
    """
    print("\nGenerating Visual Grid...")

    # 收集所有存在的 visual png
    grid_data = {}  # {(rsi, tag): Path}
    for rsi in rsi_scales:
        for tag in tags:
            run_name = f"rsi{rsi:g}_{tag}"
            p = out_root / run_name / "result_visual.png"
            if p.exists():
                grid_data[(rsi, tag)] = p

    if not grid_data:
        print("  [SKIP] 沒有找到任何 result_visual.png，跳過 grid 生成")
        return

    valid_rsi  = sorted({k[0] for k in grid_data}, reverse=True)  # 重到輕
    valid_tags = [t for t in tags if any((r, t) in grid_data for r in valid_rsi)]

    n_rows = len(valid_rsi)
    n_cols = len(valid_tags)

    if n_rows == 0 or n_cols == 0:
        return

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(4.5 * n_cols, 3.5 * n_rows),
                             squeeze=False)
    fig.patch.set_facecolor('white')

    for row_idx, rsi in enumerate(valid_rsi):
        for col_idx, tag in enumerate(valid_tags):
            ax = axes[row_idx][col_idx]
            p  = grid_data.get((rsi, tag))

            if p and p.exists():
                from PIL import Image as PILImage
                img = PILImage.open(p).convert('RGB')
                ax.imshow(np.array(img))
                # 讀 PSNR
                summary_p = p.parent / "summary.json"
                psnr_str = ""
                if summary_p.exists():
                    try:
                        with open(summary_p) as f:
                            s = json.load(f)
                        pv = safe_float(s.get("psnr"))
                        if not np.isnan(pv):
                            psnr_str = f"\nPSNR={pv:.2f} dB"
                    except Exception:
                        pass
                ax.set_title(f"{labels.get(tag, tag)}{psnr_str}",
                             fontsize=7, fontweight='bold', pad=3)
            else:
                ax.text(0.5, 0.5, 'N/A', ha='center', va='center',
                        transform=ax.transAxes, color='gray', fontsize=10)

            ax.axis('off')

            # y 軸左側標 RSI
            if col_idx == 0:
                ax.set_ylabel(f"RSI={rsi:g}x", fontsize=8, fontweight='bold',
                              rotation=0, labelpad=60, va='center')

    fig.suptitle(f"Reconstruction Visual Comparison — {mode}",
                 fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    grid_path = out_root / f"visual_grid_{mode}.png"
    plt.savefig(grid_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  visual_grid_{mode}.png  ({n_rows} RSI × {n_cols} methods)")


def main():
    parser = argparse.ArgumentParser(
        description="SDD 壓力測試腳本（六條比較線版）",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument('--mode', type=str, required=True,
                        choices=['tf', 'ideal_comp', 'precomp_comp', 'ai_comp', 'all'])

    src = parser.add_argument_group("圖片來源（三選一）")
    src.add_argument('--local-dir',  type=str, default=None)
    src.add_argument('--remote-dir', type=str, default=None)
    src.add_argument('--local',      type=str, default=None)
    src.add_argument('--remote',     type=str, default=None)

    parser.add_argument('--max-pairs',    type=int,   default=None)
    parser.add_argument('--rsi-scales',   type=float, nargs='+', default=None)
    parser.add_argument('--force-rerun',  action='store_true')
    parser.add_argument('--out-suffix',   type=str,   default=None)
    parser.add_argument('--no-toy',       action='store_true',
                        help="跳過 toy_digital 和 toy_kong 線")
    parser.add_argument('--no-old-sdd',   action='store_true',
                        help="跳過 old_sdd_digital 線")
    parser.add_argument('--no-kong',      action='store_true',
                        help="跳過 precomp_kong 線（Kong NN 尚未訓練完成時使用）")

    # 視覺化
    parser.add_argument('--visualize',    action='store_true',
                        help="每個 run 完成後呼叫 visualize_sdd_results.py 產生重建圖，\n"
                             "並在全部完成後生成 visual_grid.png")
    parser.add_argument('--visualize-only', action='store_true',
                        help="不重跑實驗，只對已有結果的目錄補生成 result_visual.png 和 visual_grid.png")

    # 僅重繪圖表
    parser.add_argument('--plot-only',    type=str, default=None,
                        help="直接從指定 CSV 檔重繪圖表，不跑任何實驗。")
    args = parser.parse_args()

    # ── plot-only 模式 ──
    if args.plot_only:
        _plot_from_csv(args)
        return

    if args.mode == 'ai_comp':
        tags = ['precomp_analog', 'precomp_digital', 'precomp_diffusion']
        if not args.no_kong:    tags.append('precomp_kong')
        if not args.no_toy:
            tags.append('toy_digital')
            tags.append('toy_kong')
        if not args.no_old_sdd: tags.append('old_sdd_digital')

        labels = {
            'precomp_analog':    'Analog Only (Aux-TX)',
            'precomp_digital':   'Analog (Aux-TX) + MP',
            'precomp_diffusion': 'Analog (Aux-TX) + Diffusion (Ours)',
            'precomp_kong':      'Analog (Aux-TX) + Kong NN',
            'toy_digital':       'IBFD-SC Paper (2025) + MP',
            'toy_kong':          'IBFD-SC Paper (2025) + Kong NN',
            'old_sdd_digital':   'Old SDD',
        }
        colors = {
            'precomp_analog':    'gray',
            'precomp_digital':   'orange',
            'precomp_diffusion': 'blue',
            'precomp_kong':      'green',
            'toy_digital':       'red',
            'toy_kong':          'brown',
            'old_sdd_digital':   'purple',
        }
        markers = {
            'precomp_analog':    'v',
            'precomp_digital':   's',
            'precomp_diffusion': '*',
            'precomp_kong':      '^',
            'toy_digital':       'D',
            'toy_kong':          'P',
            'old_sdd_digital':   'X',
        }
        linestyles = {
            'precomp_analog':    '-',
            'precomp_digital':   '-',
            'precomp_diffusion': '-',
            'precomp_kong':      '-',
            'toy_digital':       '--',
            'toy_kong':          '--',
            'old_sdd_digital':   ':',
        }
        title_suffix = "Zero-Shot Generalization Test (Unseen Data)"
    else:
        print("目前僅支援 ai_comp 模式。")
        return

    rsi_scales = args.rsi_scales if args.rsi_scales else RSI_SCALE_LIST

    if args.local_dir and args.remote_dir:
        all_pairs = collect_image_pairs(args.local_dir, args.remote_dir, args.max_pairs)
        print(f"目錄模式：{len(all_pairs)} 個圖片對")
        title_suffix = (f"Multi-Pair Test ({Path(args.local_dir).parent.name})"
                        f"  n={len(all_pairs)}")
    else:
        local_img  = args.local  if args.local  else DEFAULT_LOCAL
        remote_img = args.remote if args.remote else DEFAULT_REMOTE
        all_pairs  = [(local_img, remote_img)]
        print(f"單對模式：{Path(local_img).name}  vs  {Path(remote_img).name}")

    suffix   = f"_{args.out_suffix}" if args.out_suffix else ""
    out_root = Path(f"results_sweep_{args.mode}_generalization{suffix}")
    out_root.mkdir(exist_ok=True)

    do_viz = args.visualize or args.visualize_only

    # ── visualize-only 模式：不跑實驗，只補生成圖 ──
    if args.visualize_only:
        print("=" * 80)
        print("🎨 VISUALIZE-ONLY 模式：補生成所有 result_visual.png")
        print("=" * 80)
        for s in rsi_scales:
            for t in tags:
                run_name = f"rsi{s:g}_{t}"
                out_dir  = out_root / run_name
                if (out_dir / "summary.json").exists():
                    print(f"  [VIZ] {run_name}")
                    run_visualize(out_dir, s, t)
                else:
                    print(f"  [SKIP] {run_name}（無 summary.json）")
        make_visual_grid(out_root, tags, labels, rsi_scales, args.mode + suffix)
        print("[OK] visualize-only 完成")
        return

    print("=" * 80)
    print(f"🚀 SDD SWEEP  mode={args.mode.upper()}  "
          f"scales={[int(s) for s in rsi_scales]}")
    print(f"   tags={tags}")
    print(f"   visualize={'ON' if do_viz else 'OFF'}")
    print("=" * 80)

    rows = []
    for s in rsi_scales:
        for t in tags:
            print(f"\n{'─'*60}")
            print(f"  RSI={s:g}  tag={t}  ({len(all_pairs)} pair(s))")
            print(f"{'─'*60}")
            row = run_pairs_for_scale(s, t, all_pairs, out_root, args.force_rerun, do_viz)
            rows.append(row)

    # CSV
    csv_path = out_root / f"sweep_results_{args.mode}{suffix}.csv"
    with open(csv_path, "w") as f:
        f.write("rsi_scale,run_tag,n_pairs,time_sec,"
                "sinr_pre,sinr_after_analog,sinr_after_digital,psnr\n")
        for r in rows:
            f.write(
                f"{r['rsi_scale']},{r['run_tag']},{r.get('n_pairs',1)},"
                f"{safe_float(r.get('time_sec',0)):.2f},"
                f"{safe_float(r.get('sinr_pre')):.4f},"
                f"{safe_float(r.get('sinr_after_analog')):.4f},"
                f"{safe_float(r.get('sinr_after_digital')):.4f},"
                f"{safe_float(r.get('psnr')):.4f}\n"
            )
    print(f"\n✅ CSV：{csv_path}")

    make_plots(rows, tags, labels, colors, markers, linestyles,
               title_suffix, out_root, args.mode + suffix)

    # 最後生成 visual grid
    if do_viz:
        make_visual_grid(out_root, tags, labels, rsi_scales, args.mode + suffix)

    print(f"\n[OK] 結果目錄：{out_root}")
    print("SWEEP DONE")


def _plot_from_csv(args):
    import csv as csv_mod

    csv_path = Path(args.plot_only)
    if not csv_path.exists():
        print(f"❌ 找不到 CSV：{csv_path}")
        return

    rows = []
    with open(csv_path) as f:
        reader = csv_mod.DictReader(f)
        for r in reader:
            rows.append({
                "rsi_scale":          safe_float(r.get("rsi_scale")),
                "run_tag":            r.get("run_tag", ""),
                "n_pairs":            int(r.get("n_pairs", 1)),
                "time_sec":           safe_float(r.get("time_sec", 0)),
                "sinr_pre":           safe_float(r.get("sinr_pre")),
                "sinr_after_analog":  safe_float(r.get("sinr_after_analog")),
                "sinr_after_digital": safe_float(r.get("sinr_after_digital")),
                "psnr":               safe_float(r.get("psnr")),
            })

    present_tags = list(dict.fromkeys(r["run_tag"] for r in rows))

    labels = {
        'precomp_analog':    'Analog Only (Aux-TX)',
        'precomp_digital':   'Analog (Aux-TX) + MP',
        'precomp_diffusion': 'Analog (Aux-TX) + Diffusion (Ours)',
        'precomp_kong':      'Analog (Aux-TX) + Kong NN',
        'toy_digital':       'IBFD-SC Paper (2025) + MP',
        'toy_kong':          'IBFD-SC Paper (2025) + Kong NN',
        'old_sdd_digital':   'Old SDD',
    }
    colors = {
        'precomp_analog':    'gray',
        'precomp_digital':   'orange',
        'precomp_diffusion': 'blue',
        'precomp_kong':      'green',
        'toy_digital':       'red',
        'toy_kong':          'brown',
        'old_sdd_digital':   'purple',
    }
    markers = {
        'precomp_analog':    'v',
        'precomp_digital':   's',
        'precomp_diffusion': '*',
        'precomp_kong':      '^',
        'toy_digital':       'D',
        'toy_kong':          'P',
        'old_sdd_digital':   'X',
    }
    linestyles = {
        'precomp_analog':    '-',
        'precomp_digital':   '-',
        'precomp_diffusion': '-',
        'precomp_kong':      '-',
        'toy_digital':       '--',
        'toy_kong':          '--',
        'old_sdd_digital':   ':',
    }

    out_dir      = csv_path.parent
    mode         = args.mode
    suffix       = f"_{args.out_suffix}" if hasattr(args, 'out_suffix') and args.out_suffix else ""
    title_suffix = "Zero-Shot Generalization Test (Unseen Data)"

    make_plots(rows, present_tags, labels, colors, markers, linestyles,
               title_suffix, out_dir, mode + suffix + "_replot")

    print(f"✅ 重繪完成：{out_dir}")


if __name__ == "__main__":
    main()