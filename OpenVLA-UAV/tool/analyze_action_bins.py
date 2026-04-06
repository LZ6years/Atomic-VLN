import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


# AXIS_NAMES = ["x", "y", "z", "yaw"]
# ACTION_MIN = np.array([0.0, -5.0, -5.0, -1.1], dtype=np.float32)
# ACTION_MAX = np.array([5.0, 5.0, 5.0, 1.1], dtype=np.float32)
# BIN_MAX = 98

AXIS_NAMES = ["x", "y", "z", "yaw"]
ACTION_MIN = np.array([-1.0, -0.5, -0.2, -0.3], dtype=np.float32)
ACTION_MAX = np.array([1.0, 0.5, 0.2, 0.3], dtype=np.float32)
BIN_MAX = 19


def transform_to_local_frame(current_pose: np.ndarray, next_pose: np.ndarray) -> np.ndarray:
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


def discretize_action(action: np.ndarray) -> np.ndarray:
    action = action.astype(np.float32).copy()
    action = np.clip(action, ACTION_MIN, ACTION_MAX)
    normalized = (action - ACTION_MIN) / (ACTION_MAX - ACTION_MIN)
    return np.round(normalized * BIN_MAX).astype(np.int64)


def build_actions_from_pose_sequence(poses: np.ndarray) -> np.ndarray:
    if poses.ndim != 2 or poses.shape[0] == 0 or poses.shape[1] != 4:
        raise ValueError(f"Expected poses with shape [T, 4], got {poses.shape}")

    actions = np.zeros((len(poses), 4), dtype=np.float32)
    for idx in range(len(poses) - 1):
        actions[idx] = transform_to_local_frame(poses[idx], poses[idx + 1])

    actions[-1] = np.zeros(4, dtype=np.float32)
    return actions


def load_uav_episode_actions(log_path: Path) -> np.ndarray:
    with log_path.open("r", encoding="utf-8") as f:
        episode_data = json.load(f)

    trajectory_raw = np.array(episode_data["raw_logs"], dtype=np.float32)
    if trajectory_raw.ndim != 2 or trajectory_raw.shape[0] == 0:
        raise ValueError(f"Invalid raw_logs in {log_path}")

    poses = trajectory_raw[:, [0, 1, 2, 4]]
    poses[:, 3] = np.deg2rad(poses[:, 3])
    return build_actions_from_pose_sequence(poses)


def load_traveluav_episode_actions(json_path: Path) -> np.ndarray:
    with json_path.open("r", encoding="utf-8") as f:
        episode_data = json.load(f)

    trajectory = np.array(episode_data["trajectory"], dtype=np.float32)
    if trajectory.ndim != 2 or trajectory.shape[0] == 0:
        raise ValueError(f"Invalid trajectory in {json_path}")
    if trajectory.shape[1] < 6:
        raise ValueError(f"Expected trajectory width >= 6 in {json_path}, got {trajectory.shape[1]}")

    poses = trajectory[:, [0, 1, 2, 5]]
    return build_actions_from_pose_sequence(poses)


def collect_actions(data_root: Path, dataset_type: str) -> Tuple[np.ndarray, List[str]]:
    all_actions: List[np.ndarray] = []
    used_logs: List[str] = []

    if dataset_type == "uav":
        pattern = "log.json"
        loader = load_uav_episode_actions
    elif dataset_type == "traveluav":
        pattern = "merged_data.json"
        loader = load_traveluav_episode_actions
    else:
        raise ValueError(f"Unsupported dataset_type: {dataset_type}")

    for log_path in sorted(data_root.rglob(pattern)):
        try:
            episode_actions = loader(log_path)
        except Exception:
            continue

        if episode_actions.shape[0] == 0:
            continue

        all_actions.append(episode_actions)
        used_logs.append(str(log_path))

    if not all_actions:
        raise RuntimeError(f"No valid {pattern} episodes found under {data_root}")

    return np.concatenate(all_actions, axis=0), used_logs


def summarize(actions: np.ndarray, action_bins: np.ndarray) -> Dict[str, object]:
    summary: Dict[str, object] = {
        "num_samples": int(actions.shape[0]),
        "per_dim": {},
    }

    for dim_idx, axis_name in enumerate(AXIS_NAMES):
        raw_values = actions[:, dim_idx]
        bin_values = action_bins[:, dim_idx]
        bin_counter = Counter(bin_values.tolist())
        top_bins = bin_counter.most_common(10)

        summary["per_dim"][axis_name] = {
            "raw_min": float(raw_values.min()),
            "raw_max": float(raw_values.max()),
            "raw_mean": float(raw_values.mean()),
            "raw_std": float(raw_values.std()),
            "bin_min": int(bin_values.min()),
            "bin_max": int(bin_values.max()),
            "bin_mean": float(bin_values.mean()),
            "bin_std": float(bin_values.std()),
            "count_bin_49": int(bin_counter.get(49, 0)),
            "ratio_bin_49": float(bin_counter.get(49, 0) / len(bin_values)),
            "top_bins": [{"bin": int(bin_id), "count": int(count)} for bin_id, count in top_bins],
        }

    return summary


def plot_raw_histograms(actions: np.ndarray, output_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), constrained_layout=True)
    axes = axes.flatten()

    for dim_idx, axis_name in enumerate(AXIS_NAMES):
        ax = axes[dim_idx]
        ax.hist(actions[:, dim_idx], bins=80, color="#4C78A8", edgecolor="black", linewidth=0.3)
        ax.set_title(f"{axis_name} raw action distribution")
        ax.set_xlabel(axis_name)
        ax.set_ylabel("count")
        if axis_name == "yaw":
            ax.axvline(0.0, color="#E45756", linestyle="--", linewidth=1.0)
        else:
            ax.axvline(0.0, color="#E45756", linestyle="--", linewidth=1.0)

    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_bin_histograms(action_bins: np.ndarray, output_path: Path) -> None:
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
        ax.axvline(49, color="#E45756", linestyle="--", linewidth=1.0, label="bin 49")
        ax.legend()

    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_bin_heatmap(action_bins: np.ndarray, output_path: Path) -> None:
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze discretized action bins for UAV or TravelUAV trajectories")
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Dataset root directory",
    )
    parser.add_argument(
        "--dataset-type",
        type=str,
        default="uav",
        choices=["uav", "traveluav"],
        help="Input schema type: `uav` uses log.json/raw_logs, `traveluav` uses merged_data.json/trajectory",
    )
    parser.add_argument(
        "--drop-last-zero",
        action="store_true",
        help="Drop the synthetic last zero-action from each episode before aggregation",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("tool_outputs/action_bin_stats"),
        help="Directory for summary and plots",
    )
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    actions, used_logs = collect_actions(data_root, args.dataset_type)
    if args.drop_last_zero:
        non_zero_mask = np.any(np.abs(actions) > 1e-8, axis=1)
        actions = actions[non_zero_mask]
        if actions.shape[0] == 0:
            raise RuntimeError("All actions were removed by --drop-last-zero")

    action_bins = np.stack([discretize_action(action) for action in actions], axis=0)

    summary = summarize(actions, action_bins)
    summary["data_root"] = str(data_root)
    summary["dataset_type"] = args.dataset_type
    summary["drop_last_zero"] = bool(args.drop_last_zero)
    summary["used_log_count"] = len(used_logs)
    summary["used_logs_preview"] = used_logs[:50]

    summary_path = output_dir / "summary.json"
    raw_hist_path = output_dir / "raw_action_histograms.png"
    bin_hist_path = output_dir / "bin_histograms.png"
    heatmap_path = output_dir / "bin_heatmap.png"

    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    plot_raw_histograms(actions, raw_hist_path)
    plot_bin_histograms(action_bins, bin_hist_path)
    plot_bin_heatmap(action_bins, heatmap_path)

    print(f"Saved summary: {summary_path}")
    print(f"Saved raw histogram: {raw_hist_path}")
    print(f"Saved bin histogram: {bin_hist_path}")
    print(f"Saved heatmap: {heatmap_path}")
    print(f"Total actions: {actions.shape[0]}")
    for axis_name in AXIS_NAMES:
        axis_summary = summary["per_dim"][axis_name]
        print(
            f"{axis_name}: raw_mean={axis_summary['raw_mean']:.4f}, "
            f"raw_std={axis_summary['raw_std']:.4f}, "
            f"bin49_ratio={axis_summary['ratio_bin_49']:.4f}"
        )


if __name__ == "__main__":
    main()
