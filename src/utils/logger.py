"""
Unified experiment logger for full traceability.

Each experiment run creates a unique directory:
    results/<exp_group>/<run_id>/
        - config.json       : hyperparameters, CLI args, environment & git snapshot
        - run.log           : timestamped text logs
        - metrics.csv       : per-epoch metrics (train/val/passive-E)
        - summary.json      : final metrics summary & artifact paths

And appends one summary row to:
    results/run_registry.csv
"""

from __future__ import annotations

import csv
import datetime
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


def _get_git_info(repo_dir: Path) -> Dict[str, Any]:
    """Best-effort capture of git commit hash and dirty state."""
    info: Dict[str, Any] = {"commit": None, "dirty": None}
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_dir),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=str(repo_dir),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        info["commit"] = commit
        info["dirty"] = bool(status)
    except Exception:
        pass
    return info


def _get_env_snapshot() -> Dict[str, Any]:
    """Capture Python / PyTorch / CUDA / key library versions."""
    snapshot: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "argv": sys.argv,
    }
    for pkg in ("torch", "numpy", "scipy", "mne", "sklearn"):
        try:
            mod = __import__(pkg)
            snapshot[pkg] = getattr(mod, "__version__", "unknown")
        except ImportError:
            snapshot[pkg] = None

    try:
        import torch

        snapshot["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            snapshot["gpu_name"] = torch.cuda.get_device_name(0)
            snapshot["gpu_total_mem_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / (1024**3), 2
            )
    except Exception:
        snapshot["cuda_available"] = False

    return snapshot


class ExperimentLogger:
    """Handles directory creation, config snapshotting, epoch CSV, and global registry."""

    REGISTRY_FIELDS: List[str] = [
        "timestamp",
        "exp_group",
        "run_id",
        "model",
        "subject",
        "seed",
        "protocol",
        "acc_by_val",
        "acc_best_on_E",
        "acc_last",
        "delta_leak",
        "kappa_by_val",
        "macro_f1_by_val",
        "best_val_epoch",
        "total_epochs",
        "avg_epoch_sec",
        "run_dir",
    ]

    def __init__(
        self,
        exp_group: str,
        model_name: str,
        subject: int,
        seed: int,
        config: Dict[str, Any],
        results_root: str | Path = "results",
        protocol: str = "main",
    ) -> None:
        self.project_root = Path(__file__).resolve().parent.parent.parent
        res_path = Path(results_root)
        self.results_root = res_path if res_path.is_absolute() else (self.project_root / res_path)
        self.exp_group = exp_group
        self.model_name = model_name
        self.subject = subject
        self.seed = seed
        self.protocol = protocol

        now = datetime.datetime.now()
        self.timestamp = now.strftime("%Y-%m-%d %H:%M:%S")
        ts_compact = now.strftime("%Y%m%d_%H%M%S")
        self.run_id = f"{model_name}_S{subject:02d}_seed{seed}_{ts_compact}"

        self.run_dir = self.results_root / exp_group / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.log_path = self.run_dir / "run.log"
        self.config_path = self.run_dir / "config.json"
        self.metrics_path = self.run_dir / "metrics.csv"
        self.summary_path = self.run_dir / "summary.json"
        self.registry_path = self.results_root / "run_registry.csv"

        self._metrics_header_written = False

        # Save config + environment snapshot immediately
        full_config = {
            "run_id": self.run_id,
            "timestamp": self.timestamp,
            "exp_group": exp_group,
            "model": model_name,
            "subject": subject,
            "seed": seed,
            "protocol": protocol,
            "config": config,
            "environment": _get_env_snapshot(),
            "git": _get_git_info(self.project_root),
        }
        self._write_json(self.config_path, full_config)
        self.log(f"Initialized run: {self.run_id} -> {self.run_dir}")

    @staticmethod
    def _write_json(path: Path, data: Dict[str, Any]) -> None:
        with path.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def log(self, message: str) -> None:
        """Print to stdout and append timestamped line to run.log."""
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {message}"
        print(line, flush=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def log_epoch(self, row: Dict[str, Any]) -> None:
        """Append one epoch's metrics dict to metrics.csv."""
        fieldnames = list(row.keys())
        write_header = not self._metrics_header_written and not self.metrics_path.exists()
        with self.metrics_path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
                self._metrics_header_written = True
            writer.writerow(row)

    def finalize(self, summary: Dict[str, Any]) -> None:
        """Save summary.json and append one row to results/run_registry.csv."""
        payload = {
            "run_id": self.run_id,
            "timestamp": self.timestamp,
            "exp_group": self.exp_group,
            "model": self.model_name,
            "subject": self.subject,
            "seed": self.seed,
            "protocol": self.protocol,
            **summary,
        }
        self._write_json(self.summary_path, payload)

        # Append to global registry
        self.results_root.mkdir(parents=True, exist_ok=True)
        write_header = not self.registry_path.exists()
        reg_row = {
            "timestamp": self.timestamp,
            "exp_group": self.exp_group,
            "run_id": self.run_id,
            "model": self.model_name,
            "subject": self.subject,
            "seed": self.seed,
            "protocol": self.protocol,
            "acc_by_val": summary.get("acc_by_val"),
            "acc_best_on_E": summary.get("acc_best_on_E"),
            "acc_last": summary.get("acc_last"),
            "delta_leak": summary.get("delta_leak"),
            "kappa_by_val": summary.get("kappa_by_val"),
            "macro_f1_by_val": summary.get("macro_f1_by_val"),
            "best_val_epoch": summary.get("best_val_epoch"),
            "total_epochs": summary.get("total_epochs"),
            "avg_epoch_sec": summary.get("avg_epoch_sec"),
            "run_dir": str(self.run_dir).replace("\\", "/"),
        }
        with self.registry_path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.REGISTRY_FIELDS)
            if write_header:
                writer.writeheader()
            writer.writerow(reg_row)

        self.log(f"Finalized run. Summary saved to {self.summary_path}")


def save_standalone_report(
    report_dir: str | Path, prefix: str, data: Dict[str, Any]
) -> Path:
    """Save a timestamped JSON report (e.g., preprocessing or analysis report)."""
    out_dir = Path(report_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"{ts}_{prefix}.json"
    payload = {
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "environment": _get_env_snapshot(),
        **data,
    }
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return out_path
