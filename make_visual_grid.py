#!/usr/bin/env python3
"""
make_visual_grid.py
SDD paper Fig.5 style visual grid

Layout (paper-correct orientation):
  row    = method
  col    = SINR level, heavy → light (left → right)
  extras:
    col 0          = row label (method name, colored)
    row 0          = column header (SINR dB value)
    last col       = Original image (once per row, same image)
    [0, last col]  = "Original" header

Usage:
  python make_visual_grid.py
  python make_visual_grid.py --tags precomp_analog precomp_digital precomp_diffusion toy_digital
  python make_visual_grid.py --rsi-scales 10000000 3150000 1000000 250000
  python make_visual_grid.py --output my_grid.png --dpi 300
"""

import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from pathlib import Path
from PIL import Image


DEFAULT_RESULTS_DIR = "results_sweep_ai_comp_generalization"
DEFAULT_OUTPUT      = "visual_grid_paper_style.png"
RSI_SCALE_LIST      = [10000000, 3150000, 1000000, 250000, 100000, 50000, 10000]  # heavy → light

ALL_TAGS = [
    'precomp_analog',
    'precomp_digital',
    'precomp_diffusion',
    'precomp_kong',
    'toy_digital',
    'toy_kong',
]

METHOD_LABELS = {
    'precomp_analog':    'Analog Only\n(Aux-TX)',
    'precomp_digital':   'Aux-TX\n+ MP',
    'precomp_diffusion': 'Aux-TX\n+ Diffusion\n(Ours)',
    'precomp_kong':      'Aux-TX\n+ Kong NN',
    'toy_digital':       'IBFD-SC\n+ MP',
    'toy_kong':          'IBFD-SC\n+ Kong NN',
}

METHOD_COLORS = {
    'precomp_analog':    '#777777',
    'precomp_digital':   '#d4720a',
    'precomp_diffusion': '#1a6bb5',
    'precomp_kong':      '#217a3c',
    'toy_digital':       '#b03020',
    'toy_kong':          '#6b2d8a',
}


def safe_float(v):
    try:
        return float(v)
    except Exception:
        return np.nan


def load_run_data(results_dir, rsi, tag):
    run_name  = f"rsi{rsi:g}_{tag}"
    d         = Path(results_dir) / run_name
    summary_p = d / "summary.json"
    if not d.exists() or not summary_p.exists():
        return None
    try:
        with open(summary_p) as f:
            s = json.load(f)
    except Exception:
        return None

    img_recon = None
    recon_p   = d / "img_recon_remote.png"
    if recon_p.exists():
        img_recon = np.array(Image.open(recon_p).convert("RGB"))

    img_orig = None
    orig_p   = d / "img_original_remote.png"
    if orig_p.exists():
        img_orig = np.array(Image.open(orig_p).convert("RGB"))

    return {
        "img_recon": img_recon,
        "img_orig":  img_orig,
        "psnr":      safe_float(s.get("psnr")),
        "sinr_pre":  safe_float(s.get("sinr_pre")),
    }


def make_grid(results_dir, tags, rsi_scales, output_path, dpi=200):
    # ── 收集資料 ──────────────────────────────────────────────────────────
    data      = {}
    orig_img  = None
    valid_rsi = []

    for rsi in rsi_scales:
        has_any = False
        for tag in tags:
            d = load_run_data(results_dir, rsi, tag)
            if d is not None:
                data[(rsi, tag)] = d
                has_any = True
                if orig_img is None and d["img_orig"] is not None:
                    orig_img = d["img_orig"]
        if has_any:
            valid_rsi.append(rsi)

    if not valid_rsi:
        print(f"❌ 在 {results_dir} 裡找不到任何有效結果")
        return

    valid_tags = [t for t in tags if any((r, t) in data for r in valid_rsi)]
    n_methods  = len(valid_tags)
    n_rsi      = len(valid_rsi)
    print(f"  Grid: {n_methods} methods (rows) × {n_rsi} RSI levels (cols) + Original col")

    # ── 版面 ──────────────────────────────────────────────────────────────
    # cols: [label_col] [rsi_0 .. rsi_N-1] [orig_col]
    # rows: [header_row] [method_0 .. method_M-1]

    label_w  = 1.10   # 左側方法名欄寬
    cell_w   = 1.55   # 每個 SINR 欄寬
    orig_w   = 1.55   # 最右原圖欄寬
    header_h = 0.50   # 頂部 SINR header 列高
    cell_h   = 1.55   # 每個方法列高

    n_cols_data = n_rsi  # SINR 欄數
    fig_w = label_w + n_cols_data * cell_w + orig_w
    fig_h = header_h + n_methods * cell_h + 0.25

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi, facecolor='white')

    # GridSpec: rows = 1+n_methods, cols = 1+n_rsi+1
    gs = GridSpec(
        1 + n_methods, 1 + n_rsi + 1,
        figure=fig,
        height_ratios=[header_h] + [cell_h] * n_methods,
        width_ratios=[label_w]   + [cell_w] * n_rsi + [orig_w],
        hspace=0.06,
        wspace=0.04,
        left=0.01, right=0.995,
        top=0.955, bottom=0.02,
    )

    # ── [0, 0]：空白左上角 ────────────────────────────────────────────────
    ax00 = fig.add_subplot(gs[0, 0])
    ax00.axis('off')

    # ── Row 0, col 1..N：SINR header ─────────────────────────────────────
    for ci, rsi in enumerate(valid_rsi):
        ax_hdr = fig.add_subplot(gs[0, ci + 1])
        ax_hdr.set_facecolor('#2c2c2c')
        for spine in ax_hdr.spines.values():
            spine.set_visible(False)
        ax_hdr.tick_params(left=False, bottom=False,
                           labelleft=False, labelbottom=False)

        # sinr_pre 值（從任意一個有效 tag 讀）
        sinr_val = np.nan
        for tag in valid_tags:
            d = data.get((rsi, tag))
            if d and not np.isnan(d["sinr_pre"]):
                sinr_val = d["sinr_pre"]
                break

        sinr_str = f"{sinr_val:.1f} dB" if not np.isnan(sinr_val) else f"RSI={rsi:g}"
        ax_hdr.text(0.5, 0.5, sinr_str,
                    ha='center', va='center',
                    fontsize=7.5, fontweight='bold', color='white',
                    transform=ax_hdr.transAxes)


    # ── [0, last]：Original header ────────────────────────────────────────
    ax_orig_hdr = fig.add_subplot(gs[0, n_rsi + 1])
    ax_orig_hdr.set_facecolor('#1a1a4a')
    for spine in ax_orig_hdr.spines.values():
        spine.set_visible(False)
    ax_orig_hdr.tick_params(left=False, bottom=False,
                            labelleft=False, labelbottom=False)
    ax_orig_hdr.text(0.5, 0.5, "Original",
                     ha='center', va='center',
                     fontsize=7.5, fontweight='bold', color='white',
                     transform=ax_orig_hdr.transAxes)

    # ── Rows 1..M：各方法列 ───────────────────────────────────────────────
    for ri, tag in enumerate(valid_tags):
        color = METHOD_COLORS.get(tag, '#555555')
        label = METHOD_LABELS.get(tag, tag)

        # col 0：方法名 label
        ax_label = fig.add_subplot(gs[ri + 1, 0])
        ax_label.set_facecolor(color)
        for spine in ax_label.spines.values():
            spine.set_visible(False)
        ax_label.tick_params(left=False, bottom=False,
                             labelleft=False, labelbottom=False)
        ax_label.text(0.5, 0.5, label,
                      ha='center', va='center',
                      fontsize=6.5, fontweight='bold', color='white',
                      transform=ax_label.transAxes, linespacing=1.5)

        # col 1..N：重建圖
        for ci, rsi in enumerate(valid_rsi):
            ax = fig.add_subplot(gs[ri + 1, ci + 1])
            ax.axis('off')
            d = data.get((rsi, tag))

            if d and d["img_recon"] is not None:
                ax.imshow(d["img_recon"])
                psnr = d["psnr"]
                if not np.isnan(psnr):
                    bg = '#00883a' if psnr >= 30 else ('#c86000' if psnr >= 26 else '#bb1111')
                    ax.text(0.5, 0.03, f"{psnr:.2f} dB",
                            ha='center', va='bottom',
                            fontsize=6.5, fontweight='bold', color='white',
                            transform=ax.transAxes,
                            bbox=dict(boxstyle='round,pad=0.22',
                                      facecolor=bg, alpha=0.88,
                                      edgecolor='none'))
            else:
                ax.set_facecolor('#eeeeee')
                ax.text(0.5, 0.5, 'N/A', ha='center', va='center',
                        fontsize=7, color='#aaaaaa',
                        transform=ax.transAxes)

            # 左側細色條（方法色）
            rect = mpatches.Rectangle(
                (0, 0), 0.018, 1,
                transform=ax.transAxes,
                clip_on=True,
                facecolor=color,
                edgecolor='none',
            )
            ax.add_patch(rect)

        # last col：原圖
        ax_orig = fig.add_subplot(gs[ri + 1, n_rsi + 1])
        ax_orig.axis('off')
        if orig_img is not None:
            ax_orig.imshow(orig_img)
        # 左側色條
        rect = mpatches.Rectangle(
            (0, 0), 0.018, 1,
            transform=ax_orig.transAxes,
            clip_on=True,
            facecolor=color,
            edgecolor='none',
        )
        ax_orig.add_patch(rect)

    # ── x 軸方向說明（在 header 列上方） ─────────────────────────────────
    # ── 總標題 ────────────────────────────────────────────────────────────
    fig.text(0.5, 0.998,
             "Reconstruction Quality Comparison — SDD End-to-End System",
             ha='center', va='top',
             fontsize=9.5, fontweight='bold', color='#111111')

    plt.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✅ 儲存：{output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="SDD paper Fig.5 style visual grid (rows=methods, cols=SINR)",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument('--results-dir', type=str, default=DEFAULT_RESULTS_DIR)
    parser.add_argument('--output',      type=str, default=DEFAULT_OUTPUT)
    parser.add_argument('--dpi',         type=int, default=200)
    parser.add_argument('--tags',        type=str, nargs='+', default=None,
                        help="方法順序（由上到下）\n例：--tags precomp_analog precomp_digital precomp_diffusion toy_digital")
    parser.add_argument('--rsi-scales',  type=float, nargs='+', default=None,
                        help="SINR 順序（由重到輕，即左到右）\n例：--rsi-scales 10000000 3150000 1000000 250000")
    args = parser.parse_args()

    tags       = args.tags       or ALL_TAGS
    rsi_scales = args.rsi_scales or RSI_SCALE_LIST

    print("=" * 60)
    print("SDD Visual Grid — Paper Fig.5 Style")
    print(f"  results_dir : {args.results_dir}")
    print(f"  output      : {args.output}")
    print(f"  tags (rows) : {tags}")
    print(f"  rsi  (cols) : {[int(r) for r in rsi_scales]}")
    print("=" * 60)

    make_grid(results_dir=args.results_dir, tags=tags,
              rsi_scales=rsi_scales, output_path=args.output, dpi=args.dpi)


if __name__ == "__main__":
    main()