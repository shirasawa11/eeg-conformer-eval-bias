"""
绘制官方 Chebyshev II 滤波器与标称 4-40 Hz 带通滤波器的频响对比图。

产出：
1. figures/fig_filter_response.pdf            (论文用矢量图)
2. figures/evidence/fig_filter_response.png   (预览与过程留痕图)
3. results/preprocessing/*_filter_response_report.json (精确 -3/-6/-20 dB 频带留痕)
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, cheby2, sosfreqz

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from utils.logger import save_standalone_report

FS = 250


def find_cutoff_band(freqs: np.ndarray, db: np.ndarray, threshold_db: float):
    """找到幅频响应 >= threshold_db 的最低频率和最高频率。"""
    mask = db >= threshold_db
    if not np.any(mask):
        return None, None
    idx = np.where(mask)[0]
    return float(freqs[idx[0]]), float(freqs[idx[-1]])


def main():
    # Windows 中文字体与负号兼容
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    # 1. 构建官方 cheby2(6, 60, [4, 40], fs=250) 与标准 4-40 Hz Butterworth 参照
    sos_official = cheby2(N=6, rs=60, Wn=[4, 40], btype="bandpass", fs=FS, output="sos")
    sos_butter = butter(N=4, Wn=[4, 40], btype="bandpass", fs=FS, output="sos")

    # 2. 计算高分辨率频率响应（0 ~ 60 Hz）
    freqs, h_off = sosfreqz(sos_official, worN=16384, fs=FS)
    _, h_but = sosfreqz(sos_butter, worN=16384, fs=FS)

    # 单向滤波幅值 (dB) 与零相位 filtfilt 等效幅值 (|H|^2 -> dB 翻倍)
    eps = 1e-12
    db_off_single = 20.0 * np.log10(np.maximum(np.abs(h_off), eps))
    db_off_filtfilt = 20.0 * np.log10(np.maximum(np.abs(h_off) ** 2, eps))
    db_but_filtfilt = 20.0 * np.log10(np.maximum(np.abs(h_but) ** 2, eps))

    # 3. 精确测量 -3 dB / -6 dB / -20 dB 实际带宽
    band_single_3 = find_cutoff_band(freqs, db_off_single, -3.0)
    band_ff_3 = find_cutoff_band(freqs, db_off_filtfilt, -3.0)
    band_ff_6 = find_cutoff_band(freqs, db_off_filtfilt, -6.0)
    band_ff_20 = find_cutoff_band(freqs, db_off_filtfilt, -20.0)
    band_but_3 = find_cutoff_band(freqs, db_but_filtfilt, -3.0)

    print("=== 官方 cheby2(6, 60, [4, 40], fs=250) 实测通带 ===")
    print(f"单向滤波  -3 dB 通带: {band_single_3[0]:.2f} – {band_single_3[1]:.2f} Hz")
    print(f"零相位filtfilt -3 dB 通带: {band_ff_3[0]:.2f} – {band_ff_3[1]:.2f} Hz")
    print(f"零相位filtfilt -6 dB 通带: {band_ff_6[0]:.2f} – {band_ff_6[1]:.2f} Hz")
    print(f"零相位filtfilt -20 dB 带宽: {band_ff_20[0]:.2f} – {band_ff_20[1]:.2f} Hz")
    print(f"对照 Butter(4) 零相位 -3 dB: {band_but_3[0]:.2f} – {band_but_3[1]:.2f} Hz")

    # 4. 绘图（顶刊学术风格：去上右边框、柔和配色、无文字遮挡）
    fig, ax = plt.subplots(figsize=(8.4, 4.7))

    # 标出标称 4-40 Hz 区域与实际 -3 dB 通带
    ax.axvspan(4, 40, color="#DCE9F5", alpha=0.55, label="注释标称范围 (4–40 Hz)")
    ax.axvspan(
        band_ff_3[0],
        band_ff_3[1],
        color="#FCE5CD",
        alpha=0.72,
        label=f"官方零相位实际 -3 dB 通带 ({band_ff_3[0]:.2f}–{band_ff_3[1]:.2f} Hz)",
    )

    ax.plot(
        freqs,
        db_but_filtfilt,
        linestyle="--",
        linewidth=1.9,
        color="#3B6EA5",
        label="标准 4–40 Hz Butterworth（零相位对照）",
    )
    ax.plot(
        freqs,
        db_off_filtfilt,
        linewidth=2.3,
        color="#C84B31",
        label="官方 cheby2(6, 60, [4, 40]) + filtfilt",
    )

    # 参考衰减线（文字避开曲线）
    ax.axhline(-3.0, color="#555555", linestyle=":", linewidth=1.1)
    ax.text(49.5, -1.6, "-3 dB", fontsize=9, color="#444444", ha="right")
    ax.axhline(-20.0, color="#888888", linestyle=":", linewidth=1.0)
    ax.text(1.0, -18.5, "-20 dB", fontsize=9, color="#666666", ha="left")

    # 标出实际 -3 dB 边界点（箭头与文字完全避开曲线）
    ax.scatter([band_ff_3[0], band_ff_3[1]], [-3.0, -3.0], color="#C84B31", edgecolor="white", linewidth=0.8, zorder=5, s=48)
    ax.annotate(
        f"{band_ff_3[0]:.2f} Hz",
        xy=(band_ff_3[0], -3.0),
        xytext=(band_ff_3[0] + 2.8, -13.5),
        arrowprops=dict(arrowstyle="->", color="#C84B31", lw=1.1),
        fontsize=9.5,
        color="#922B21",
        fontweight="bold",
    )
    ax.annotate(
        f"{band_ff_3[1]:.2f} Hz",
        xy=(band_ff_3[1], -3.0),
        xytext=(band_ff_3[1] + 4.8, -10.5),
        arrowprops=dict(arrowstyle="->", color="#C84B31", lw=1.1),
        fontsize=9.5,
        color="#922B21",
        fontweight="bold",
    )

    ax.set_xlim(0, 51)
    ax.set_ylim(-65, 4)
    ax.set_xlabel("频率 (Hz)", fontsize=11)
    ax.set_ylabel("幅频响应 (dB)", fontsize=11)
    ax.set_title("官方 Chebyshev II 滤波器实际频响 vs 标称 4–40 Hz 带通滤波", fontsize=12, fontweight="bold", pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.grid(True, linestyle="--", alpha=0.30, linewidth=0.7)
    ax.legend(loc="lower center", fontsize=8.8, frameon=True, facecolor="white", edgecolor="#DDDDDD", framealpha=0.92)

    plt.tight_layout()

    pdf_path = PROJECT_ROOT / "figures" / "fig_filter_response.pdf"
    png_path = PROJECT_ROOT / "figures" / "evidence" / "fig_filter_response.png"
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(pdf_path, dpi=300)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)

    print(f"[OK] 论文矢量图已保存: {pdf_path}")
    print(f"[OK] 预览留痕图已保存: {png_path}")

    # 5. 保存数值留痕报告
    report = {
        "fs": FS,
        "official_filter": "cheby2(N=6, rs=60, Wn=[4, 40], btype='bandpass', fs=250) + sosfiltfilt",
        "single_pass_minus3db_hz": [round(band_single_3[0], 2), round(band_single_3[1], 2)],
        "filtfilt_minus3db_hz": [round(band_ff_3[0], 2), round(band_ff_3[1], 2)],
        "filtfilt_minus6db_hz": [round(band_ff_6[0], 2), round(band_ff_6[1], 2)],
        "filtfilt_minus20db_hz": [round(band_ff_20[0], 2), round(band_ff_20[1], 2)],
        "butter4_filtfilt_minus3db_hz": [round(band_but_3[0], 2), round(band_but_3[1], 2)],
        "figures": [
            str(pdf_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            str(png_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        ],
    }
    report_path = save_standalone_report(
        PROJECT_ROOT / "results" / "preprocessing", "filter_response_report", report
    )
    print(f"[LOG] 滤波频响留痕报告已保存: {report_path}")


if __name__ == "__main__":
    main()
