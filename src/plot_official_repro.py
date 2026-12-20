"""
2000 轮原版 EEG Conformer 复现（BCI IV 2a）科研对比图与统计检验脚本。

输入：
- results/official_repro/official_repro_ep2000_seed42.csv
- results/official_repro/S01_ep2000_seed42/metrics.csv

输出：
- figures/fig_official_repro_2000ep.pdf
- figures/evidence/fig_official_repro_2000ep.png
"""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 原论文 Song et al. (IEEE TNSRE 2023) Table II — BCI IV 2a Conformer 逐被试准确率 (%)
PAPER_TABLE_II = [88.19, 61.46, 93.40, 78.13, 52.08, 65.28, 92.36, 88.19, 88.89]
PAPER_MEAN = 78.66
PAPER_KAPPA = 0.7155

PALETTE = {
    "red": "#C84B31",      # 砖红（复现 bestAcc / 极值）
    "green": "#2A9D8F",    # 青绿（averAcc）
    "blue": "#3B6EA5",     # 深蓝（原论文 Table II / Train）
    "orange": "#E08E45",   # 暖琥珀（lastAcc）
    "gray": "#6C7A89",     # 灰蓝
    "dark": "#263238",     # 深炭灰
}


def setup_plot_style():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["axes.linewidth"] = 0.9
    plt.rcParams["xtick.major.width"] = 0.85
    plt.rcParams["ytick.major.width"] = 0.85


def style_axes(ax: plt.Axes, grid_axis: str = "y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", alpha=0.30, linewidth=0.7)
        ax.set_axisbelow(True)


def main():
    setup_plot_style()

    csv_path = PROJECT_ROOT / "results" / "official_repro" / "official_repro_ep2000_seed42.csv"
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    subjects = [r["subject"] for r in rows]
    best = np.array([float(r["best_acc"]) * 100 for r in rows])
    aver = np.array([float(r["aver_acc"]) * 100 for r in rows])
    last = np.array([float(r["last_acc"]) * 100 for r in rows])
    paper = np.array(PAPER_TABLE_II)
    best_eps = [int(r["best_epoch"]) for r in rows]
    kappas = np.array([float(r["kappa_at_best"]) for r in rows])

    # 读取 A01 的 2000 轮逐轮轨迹
    a01_csv = PROJECT_ROOT / "results" / "official_repro" / "S01_ep2000_seed42" / "metrics.csv"
    ep_list, tr_acc, te_acc = [], [], []
    with open(a01_csv, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ep_list.append(int(r["epoch"]))
            tr_acc.append(float(r["train_acc"]) * 100)
            te_acc.append(float(r["test_acc"]) * 100)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.6), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # --- (a) 9 被试 + 均值：原论文 Table II vs 复现 bestAcc vs lastAcc vs averAcc ---
    labels = subjects + ["Mean"]
    x = np.arange(len(labels))
    w = 0.21

    vals_paper = np.append(paper, PAPER_MEAN)
    vals_best = np.append(best, best.mean())
    vals_last = np.append(last, last.mean())
    vals_aver = np.append(aver, aver.mean())

    b1 = ax1.bar(x - 1.5 * w, vals_paper, width=w, color=PALETTE["blue"], alpha=0.88, label=f"原论文 Table II ({PAPER_MEAN:.2f}%)")
    b2 = ax1.bar(x - 0.5 * w, vals_best, width=w, color=PALETTE["red"], alpha=0.90, label=f"原版复现 bestAcc ({best.mean():.2f}%)")
    b3 = ax1.bar(x + 0.5 * w, vals_last, width=w, color=PALETTE["orange"], alpha=0.88, label=f"同次复现 lastAcc ({last.mean():.2f}%)")
    b4 = ax1.bar(x + 1.5 * w, vals_aver, width=w, color=PALETTE["green"], alpha=0.88, label=f"同次复现 averAcc ({aver.mean():.2f}%)")

    ax1.axvline(8.5, color=PALETTE["gray"], linestyle=":", linewidth=1.0, alpha=0.8)
    ax1.axhline(25.0, color=PALETTE["gray"], linestyle="--", linewidth=0.9, alpha=0.7)
    ax1.text(
        4.0, 26.8, "随机基线 25%", fontsize=7.8, color=PALETTE["dark"],
        ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.82),
    )

    # 在 Mean 柱顶标注数值（错开前两根避免重叠）
    mean_specs = [
        (b1[-1], vals_paper[-1], 3.8, "right", 0.02),
        (b2[-1], vals_best[-1], 1.2, "left", -0.02),
        (b3[-1], vals_last[-1], 1.2, "center", 0.0),
        (b4[-1], vals_aver[-1], 1.2, "center", 0.0),
    ]
    for bar, val, dy, ha, dx in mean_specs:
        ax1.text(
            bar.get_x() + bar.get_width() / 2 + dx, val + dy, f"{val:.1f}",
            ha=ha, va="bottom", fontsize=7.5, fontweight="bold", color=PALETTE["dark"],
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylabel("测试集 Session E 准确率 (%)", fontsize=10)
    ax1.set_ylim(0, 108)
    ax1.set_title("(a) 原版 2000 轮复现与原论文 Table II 逐被试对比", fontsize=10.5, fontweight="bold", pad=10)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=8, ncol=2, loc="upper left")
    style_axes(ax1, "y")

    # --- (b) A01 2000 轮逐轮轨迹与极值拾取 ---
    ep_arr = np.array(ep_list)
    ax2.plot(ep_arr, tr_acc, color=PALETTE["blue"], alpha=0.38, linewidth=0.8, label="Train Acc (288 条)")
    ax2.plot(ep_arr, te_acc, color=PALETTE["gray"], alpha=0.70, linewidth=0.75, label="Session E 逐轮 Acc")
    ax2.axhline(best[0], color=PALETTE["red"], linestyle="--", linewidth=1.2, label=f"bestAcc = {best[0]:.2f}% (ep {best_eps[0]})")
    ax2.axhline(aver[0], color=PALETTE["green"], linestyle="-.", linewidth=1.2, label=f"averAcc = {aver[0]:.2f}%")
    ax2.axhline(last[0], color=PALETTE["orange"], linestyle=":", linewidth=1.3, label=f"lastAcc = {last[0]:.2f}% (ep 2000)")
    ax2.scatter([best_eps[0]], [best[0]], color=PALETTE["red"], s=45, zorder=6, edgecolor="white", linewidth=0.8)

    # 标注极值偏差箭头
    ax2.annotate(
        f"+{best[0]-last[0]:.2f}% (极值拾取)",
        xy=(best_eps[0], best[0]),
        xytext=(1080, 93.2),
        fontsize=8.2,
        fontweight="bold",
        color=PALETTE["red"],
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=PALETTE["red"], alpha=0.92, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=PALETTE["red"], lw=1.1),
    )

    ax2.set_xlabel("训练轮次 (Epoch)", fontsize=10)
    ax2.set_ylabel("准确率 (%)", fontsize=10)
    ax2.set_xlim(0, 2040)
    ax2.set_ylim(20, 105)
    ax2.set_title("(b) A01 原版 2000 轮轨迹与测试集极值拾取现象", fontsize=10.5, fontweight="bold", pad=10)
    ax2.legend(frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=7.8, loc="lower right")
    style_axes(ax2, "both")

    fig.tight_layout(w_pad=2.2)

    pdf_path = PROJECT_ROOT / "figures" / "fig_official_repro_2000ep.pdf"
    png_path = PROJECT_ROOT / "figures" / "evidence" / "fig_official_repro_2000ep.png"
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"[OK] Saved {pdf_path}")
    print(f"[OK] Saved {png_path}")
    print(
        f"[STATS] Repro bestAcc={best.mean():.2f}%±{best.std(ddof=1):.2f}% (Paper={PAPER_MEAN:.2f}%, diff={best.mean()-PAPER_MEAN:+.2f}%, MAE={np.abs(best-paper).mean():.2f}%) | "
        f"Kappa={kappas.mean():.4f} (Paper={PAPER_KAPPA:.4f}) | "
        f"best-aver=+{(best-aver).mean():.2f}%±{(best-aver).std(ddof=1):.2f}% | "
        f"best-last=+{(best-last).mean():.2f}%±{(best-last).std(ddof=1):.2f}%"
    )


if __name__ == "__main__":
    main()
