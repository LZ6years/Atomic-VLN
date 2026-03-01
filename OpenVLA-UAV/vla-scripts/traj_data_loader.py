"""
测试轨迹数据读取模块：从 test_data 中提取各轨迹 instruction_text。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict


def load_trajectory_instructions(test_data_dir: str) -> Dict[str, str]:
    """递归读取 test_data 下的 json，提取 trajectory_id -> instruction_text。"""
    root = Path(test_data_dir)
    if not root.exists():
        raise FileNotFoundError(f"test_data 目录不存在: {test_data_dir}")

    traj_to_instr: Dict[str, str] = {}
    for json_path in root.rglob("*.json"):
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            # 跳过非标准 JSON 文件
            continue

        if not isinstance(data, dict):
            continue

        instruction_text = ((data.get("instruction") or {}).get("instruction_text") or "").strip()
        trajectory_id = (data.get("trajectory_id") or json_path.stem or "").strip()

        if instruction_text and trajectory_id:
            traj_to_instr[trajectory_id] = instruction_text

    return traj_to_instr


def get_instruction_by_trajectory_id(test_data_dir: str, trajectory_id: str) -> str:
    """按 trajectory_id 获取指令文本。"""
    trajectory_id = (trajectory_id or "").strip()
    if not trajectory_id:
        return ""

    traj_map = load_trajectory_instructions(test_data_dir)
    return traj_map.get(trajectory_id, "")
