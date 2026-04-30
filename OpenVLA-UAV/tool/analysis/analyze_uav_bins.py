"""
功能说明：
1. 用于统计 UAV 数据集中的动作分布和离散化 bin 分布。
2. 支持分析 train-data 与 sim-train-data 两类数据，并显式处理长度单位差异。
3. 会先根据 raw_logs 计算相邻帧的局部动作，再按当前项目使用的动作范围离散化为 bins。
4. 输出 summary.json、原始动作直方图、bin 直方图和 bin 热力图到固定分析目录。
5. 适合用来检查当前数据是否存在动作分布偏斜、中心 bin 过多、real/sim 单位不一致等问题。
"""

import argparse
import json
import math
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple


REPO_ROOT = Path(__file__).resolve().parents[3]
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "analysis" / "action_bins"

AXIS_NAMES = ["x", "y", "z", "yaw"]
ACTION_MIN = [-1.0, -0.5, -0.2, -0.3]
ACTION_MAX = [1.0, 0.5, 0.2, 0.3]
BIN_MAX = 19


def require_numpy():
    import numpy as np

    return np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze UAV action/bin distributions for train or sim datasets.")
    parser.add_argument("--data-root", type=Path, help="Dataset root directory containing episode subfolders")
    parser.add_argument("--dataset-name", type=str, choices=["train", "sim"], required=True, help="Dataset split name")
    parser.add_argument("--unit", type=str, choices=["m", "cm"], help="Position unit used by raw_logs")
    parser.add_argument("--convert-to", type=str, choices=["m", "cm"], default="m", help="Target position unit")
    parser.add_argument("--drop-last-zero", action="store_true", help="Drop the synthetic zero action per episode")
    parser.add_argument("--output-dir", type=Path, help="Optional explicit output directory")
    return parser.parse_args()


def default_data_root(dataset_name: str) -> Path:
    if dataset_name == "train":
        return REPO_ROOT / "dataset" / "train-data"
    return REPO_ROOT / "dataset" / "sim-train-data"


def default_unit(dataset_name: str) -> str:
    return "m" if dataset_name == "train" else "cm"


def position_scale(unit: str, convert_to: str) -> float:
    scale_table = {
        ("m", "m"): 1.0,
        ("cm", "cm"): 1.0,
        ("m", "cm"): 100.0,
        ("cm", "m"): 0.01,
    }
    return scale_table[(unit, convert_to)]


def transform_to_local_frame(current_pose: Any, next_pose: Any):
    np = require_numpy()
    current_pos = current_pose[:3]
    current_yaw = current_pose[3]

    next_pos = next_pose[:3]
    next_yaw = next_pose[3]

    cos_yaw = np.cos(current_yaw)
    sin_yaw = np.sin(current_yaw)
    rotation = np.array(
        [
            [cos_yaw, -sin_yaw, 0.0],
            [sin_yaw, cos_yaw, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )

    relative_pos = next_pos - current_pos
    local_pos = np.linalg.inv(rotation) @ relative_pos

    relative_yaw = next_yaw - current_yaw
    relative_yaw = (relative_yaw + np.pi) % (2 * np.pi) - np.pi

    return np.array([local_pos[0], local_pos[1], local_pos[2], relative_yaw], dtype=np.float32)


def discretize_action(action: Any):
    np = require_numpy()
    action = action.astype(np.float32).copy()
    action_min = np.array(ACTION_MIN, dtype=np.float32)
    action_max = np.array(ACTION_MAX, dtype=np.float32)
    action = np.clip(action, action_min, action_max)
    normalized = (action - action_min) / (action_max - action_min)
    return np.round(normalized * BIN_MAX).astype(np.int64)


def build_actions_from_pose_sequence(poses: Any):
    np = require_numpy()
    if poses.ndim != 2 or poses.shape[1] != 4:
        raise ValueError(f"Expected poses with shape [T, 4], got {poses.shape}")
    if poses.shape[0] == 0:
        raise ValueError("Empty pose sequence")

    actions = np.zeros((len(poses), 4), dtype=np.float32)
    for idx in range(len(poses) - 1):
        actions[idx] = transform_to_local_frame(poses[idx], poses[idx + 1])

    actions[-1] = np.zeros(4, dtype=np.float32)
    return actions


def load_episode_actions(log_path: Path, scale: float):
    np = require_numpy()
    with log_path.open("r", encoding="utf-8") as f:
        episode = json.load(f)

    raw_logs = np.array(episode["raw_logs"], dtype=np.float32)
    if raw_logs.ndim != 2 or raw_logs.shape[0] == 0:
        raise ValueError(f"Invalid raw_logs in {log_path}")

    poses = raw_logs[:, [0, 1, 2, 4]].astype(np.float32)
    poses[:, :3] *= scale
    poses[:, 3] = np.deg2rad(poses[:, 3])
    return build_actions_from_pose_sequence(poses)


def collect_actions(data_root: Path, scale: float):
    np = require_numpy()
    all_actions: List[Any] = []
    used_logs: List[str] = []
    for log_path in sorted(data_root.glob("*/log.json")):
        try:
            episode_actions = load_episode_actions(log_path, scale=scale)
        except Exception:
            continue
        if episode_actions.shape[0] == 0:
            continue
        all_actions.append(episode_actions)
        used_logs.append(str(log_path))

    if not all_actions:
        raise RuntimeError(f"No valid log.json files found under {data_root}")
    return np.concatenate(all_actions, axis=0), used_logs


def summarize(actions: Any, action_bins: Any) -> Dict[str, object]:
    summary: Dict[str, object] = {"num_samples": int(actions.shape[0]), "per_dim": {}}
    for dim_idx, axis_name in enumerate(AXIS_NAMES):
        raw_values = actions[:, dim_idx]
        bin_values = action_bins[:, dim_idx]
        bin_counter = Counter(bin_values.tolist())
        summary["per_dim"][axis_name] = {
            "raw_min": float(raw_values.min()),
            "raw_max": float(raw_values.max()),
            "raw_mean": float(raw_values.mean()),
            "raw_std": float(raw_values.std()),
            "bin_min": int(bin_values.min()),
            "bin_max": int(bin_values.max()),
            "bin_mean": float(bin_values.mean()),
            "bin_std": float(bin_values.std()),
            "top_bins": [{"bin": int(bin_id), "count": int(count)} for bin_id, count in bin_counter.most_common(10)],
        }
    return summary


def plot_raw_histograms(actions: Any, output_path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(14, 8), constrained_layout=True)
    axes = axes.flatten()
    for dim_idx, axis_name in enumerate(AXIS_NAMES):
        ax = axes[dim_idx]
        ax.hist(actions[:, dim_idx], bins=80, color="#4C78A8", edgecolor="black", linewidth=0.3)
        ax.set_title(f"{axis_name} raw action distribution")
        ax.set_xlabel(axis_name)
        ax.set_ylabel("count")
        ax.axvline(0.0, color="#E45756", linestyle="--", linewidth=1.0)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_bin_histograms(action_bins: Any, output_path: Path) -> None:
    import matplotlib.pyplot as plt
    np = require_numpy()

    fig, axes = plt.subplots(2, 2, figsize=(14, 8), constrained_layout=True)
    axes = axes.flatten()
    hist_bins = np.arange(BIN_MAX + 2) - 0.5
    for dim_idx, axis_name in enumerate(AXIS_NAMES):
        ax = axes[dim_idx]
        ax.hist(action_bins[:, dim_idx], bins=hist_bins, color="#72B7B2", edgecolor="black", linewidth=0.3)
        ax.set_title(f"{axis_name} discretized bin distribution")
        ax.set_xlabel("bin id")
        ax.set_ylabel("count")
        ax.set_xlim(-0.5, BIN_MAX + 0.5)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_bin_heatmap(action_bins: Any, output_path: Path) -> None:
    import matplotlib.pyplot as plt
    np = require_numpy()

    heatmap = np.zeros((len(AXIS_NAMES), BIN_MAX + 1), dtype=np.int64)
    for dim_idx in range(len(AXIS_NAMES)):
        heatmap[dim_idx] = np.bincount(action_bins[:, dim_idx], minlength=BIN_MAX + 1)
    fig, ax = plt.subplots(figsize=(14, 3))
    image = ax.imshow(heatmap, aspect="auto", cmap="viridis")
    ax.set_title("Per-dimension bin count heatmap")
    ax.set_xlabel("bin id")
    ax.set_yticks(np.arange(len(AXIS_NAMES)))
    ax.set_yticklabels(AXIS_NAMES)
    fig.colorbar(image, ax=ax, label="count")
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_output_dir(output_root: Path, explicit_output_dir: Path | None) -> Path:
    if explicit_output_dir is not None:
        explicit_output_dir.mkdir(parents=True, exist_ok=True)
        return explicit_output_dir
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    run_dir = output_root / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)
    update_latest_symlink(output_root, run_dir)
    return run_dir


def update_latest_symlink(parent_dir: Path, target_dir: Path) -> None:
    latest_path = parent_dir / "latest"
    if latest_path.exists() or latest_path.is_symlink():
        if latest_path.is_symlink() or latest_path.is_file():
            latest_path.unlink()
        else:
            shutil.rmtree(latest_path)
    try:
        latest_path.symlink_to(target_dir.name, target_is_directory=True)
    except OSError:
        shutil.copytree(target_dir, latest_path)


def main() -> None:
    args = parse_args()
    np = require_numpy()
    data_root = args.data_root.resolve() if args.data_root else default_data_root(args.dataset_name)
    unit = args.unit or default_unit(args.dataset_name)
    scale = position_scale(unit, args.convert_to)

    output_base = DEFAULT_OUTPUT_ROOT / args.dataset_name
    output_dir = make_output_dir(output_base, args.output_dir)

    actions, used_logs = collect_actions(data_root=data_root, scale=scale)
    if args.drop_last_zero:
        non_zero_mask = np.any(np.abs(actions) > 1e-8, axis=1)
        actions = actions[non_zero_mask]
        if actions.shape[0] == 0:
            raise RuntimeError("All actions were removed by --drop-last-zero")

    action_bins = np.stack([discretize_action(action) for action in actions], axis=0)
    summary = summarize(actions, action_bins)
    summary.update(
        {
            "dataset_name": args.dataset_name,
            "data_root": str(data_root),
            "unit": unit,
            "convert_to": args.convert_to,
            "position_scale": scale,
            "drop_last_zero": bool(args.drop_last_zero),
            "used_log_count": len(used_logs),
            "used_logs_preview": used_logs[:50],
        }
    )

    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    plot_raw_histograms(actions, output_dir / "raw_action_histograms.png")
    plot_bin_histograms(action_bins, output_dir / "bin_histograms.png")
    plot_bin_heatmap(action_bins, output_dir / "bin_heatmap.png")

    print(f"Output directory: {output_dir}")
    print(f"Dataset: {args.dataset_name}")
    print(f"Data root: {data_root}")
    print(f"Unit conversion: {unit} -> {args.convert_to} (scale={scale})")
    print(f"Used log count: {len(used_logs)}")


if __name__ == "__main__":
    main()
