"""
BCI Competition IV 2a 精确预处理脚本（MNE + SciPy 复刻官方 BCIIV2a.m）

功能：
1. 读取 data/raw/A0x{T,E}.gdf 与 data/labels/A0x{T,E}.mat
2. 按事件 '768' 后偏移 500 点（2.0 s）截取 1000 点（4.0 s）运动想象窗口，保留前 22 个 EEG 通道
3. 将 NaN 置 0，并使用 6 阶 Chebyshev II 零相位带通滤波（严格对齐 MATLAB cheby2(6, 60, [4*2 40*2]/250)）
4. 保存为 data/processed/A0x{T,E}_X.npy 与 _y.npy（此处不做标准化，防止数据泄露）
5. 自动输出 meta.json 与带时间戳的预处理留痕报告至 results/preprocessing/
"""

import argparse
import json
import sys
from pathlib import Path

import mne
import numpy as np
import scipy.io as sio
from scipy.signal import cheby2, sosfiltfilt

# 允许导入 src/utils/logger.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.logger import save_standalone_report

FS = 250               # 采样率 250 Hz
OFFSET_SAMPLES = 500   # 事件 '768' 后偏移 500 点 = 2.0 s（cue 提示出现时刻）
WINDOW_SAMPLES = 1000  # 截取 1000 点 = 4.0 s（运动想象持续窗口）
N_EEG_CHANNELS = 22    # 前 22 个通道为脑电，后 3 个为眼电（EOG）


def build_official_filter() -> np.ndarray:
    """
    复刻官方 MATLAB 代码：
        fc = 250; Wl = 4; Wh = 40;
        Wn = [Wl*2 Wh*2] / fc;      % = [8/250, 80/250] = [4/125, 40/125]（按 Nyquist=125Hz 归一化）
        [b, a] = cheby2(6, 60, Wn);

    在 SciPy 中直接传 fs=250 和 Wn=[4, 40]，与 MATLAB 完全等价，且不易算错归一化分母。
    使用 output='sos'（二阶节）+ sosfiltfilt 数值稳定性优于 (b, a) + filtfilt。
    """
    sos = cheby2(N=6, rs=60, Wn=[4, 40], btype="bandpass", fs=FS, output="sos")
    return sos


def process_session(
    subject: int,
    session: str,
    raw_dir: Path,
    label_dir: Path,
    sos: np.ndarray,
):
    gdf_path = raw_dir / f"A{subject:02d}{session}.gdf"
    mat_path = label_dir / f"A{subject:02d}{session}.mat"

    # 1. 读取连续脑电信号与事件标记
    raw = mne.io.read_raw_gdf(str(gdf_path), preload=True, verbose="ERROR")
    events, event_id = mne.events_from_annotations(raw, verbose="ERROR")

    # 取前 22 个 EEG 通道，并从伏特 (V) 转为微伏 (uV)，与 MATLAB sload 量纲一致
    eeg = raw.get_data()[:N_EEG_CHANNELS, :] * 1e6  # shape: (22, T_total)

    # 2. 定位所有试次起点（事件 '768'）并切窗
    code_768 = event_id["768"]
    # events 每一行格式为 [采样点索引, 0, 事件内部编号]
    pos_768 = events[events[:, 2] == code_768, 0]

    trials_list = []
    for pos in pos_768:
        start = int(pos) + OFFSET_SAMPLES
        end = start + WINDOW_SAMPLES
        seg = eeg[:, start:end]  # shape: (22, 1000)
        trials_list.append(seg)

    trials = np.stack(trials_list, axis=0)  # shape: (288, 22, 1000)

    # 与官方 BCIIV2a.m 第 36/66 行一致：将缺失值 NaN 置 0
    nan_count = int(np.isnan(trials).sum())
    if nan_count > 0:
        trials = np.nan_to_num(trials, nan=0.0)

    # 3. 零相位滤波（沿最后一个轴即时间轴 axis=-1 对每个试次独立滤波）
    trials_filt = sosfiltfilt(sos, trials, axis=-1).astype(np.float32)

    # 4. 读取官方 .mat 真实标签，将 1..4 映射为 PyTorch 要求的 0..3
    mat = sio.loadmat(str(mat_path))
    labels = mat["classlabel"].reshape(-1).astype(np.int64) - 1  # shape: (288,)

    # 5. 完整性硬性断言（任何一项不满足立刻报错，绝不静默放行）
    assert trials_filt.shape == (288, 22, 1000), f"形状错误: {trials_filt.shape}"
    assert labels.shape == (288,), f"标签形状错误: {labels.shape}"
    assert not np.isnan(trials_filt).any() and not np.isinf(trials_filt).any(), "滤波后存在 NaN/Inf!"
    assert set(np.unique(labels).tolist()) == {0, 1, 2, 3}, f"标签取值异常: {np.unique(labels)}"

    _, counts = np.unique(labels, return_counts=True)
    stats = {
        "subject": subject,
        "session": session,
        "shape": list(trials_filt.shape),
        "nan_replaced_count": nan_count,
        "label_counts_0_to_3": [int(c) for c in counts],
        "mean_uV": round(float(np.mean(trials_filt)), 4),
        "std_uV": round(float(np.std(trials_filt)), 4),
        "min_uV": round(float(np.min(trials_filt)), 4),
        "max_uV": round(float(np.max(trials_filt)), 4),
        "ch_names": raw.ch_names[:N_EEG_CHANNELS],
    }
    return trials_filt, labels, stats


def main():
    parser = argparse.ArgumentParser(description="Preprocess BCI IV 2a GDF files.")
    parser.add_argument(
        "--subjects",
        type=int,
        nargs="+",
        default=[1],
        help="要处理的被试编号，例如 --subjects 1 或 --subjects 1 2 3 4 5 6 7 8 9",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    raw_dir = project_root / "data" / "raw"
    label_dir = project_root / "data" / "labels"
    out_dir = project_root / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    sos = build_official_filter()
    all_stats = []

    for subj in args.subjects:
        for sess in ("T", "E"):
            X, y, stats = process_session(subj, sess, raw_dir, label_dir, sos)
            np.save(out_dir / f"A{subj:02d}{sess}_X.npy", X)
            np.save(out_dir / f"A{subj:02d}{sess}_y.npy", y)
            all_stats.append(stats)
            print(
                f"[OK] A{subj:02d}{sess}: shape={X.shape}, "
                f"counts={stats['label_counts_0_to_3']}, "
                f"nan_fixed={stats['nan_replaced_count']}, "
                f"std={stats['std_uV']:.2f} uV"
            )

    meta = {
        "fs": FS,
        "offset_samples": OFFSET_SAMPLES,
        "window_samples": WINDOW_SAMPLES,
        "n_eeg_channels": N_EEG_CHANNELS,
        "filter": "scipy.signal.cheby2(N=6, rs=60, Wn=[4, 40], btype='bandpass', fs=250, output='sos') + sosfiltfilt",
        "unit": "uV",
        "sessions": all_stats,
    }
    with (out_dir / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    report_path = save_standalone_report(project_root / "results" / "preprocessing", "preprocess_report", meta)
    print(f"[LOG] Preprocessing report saved to {report_path}")


if __name__ == "__main__":
    main()
