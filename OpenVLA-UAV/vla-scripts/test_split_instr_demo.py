"""
测试脚本：展示 /spilt_instr 接口的输入与输出。

用法示例：
1) 启动服务（另一个终端）
   python vla-scripts/openvla_act.py

2) 运行本脚本（默认调用 /spilt_instr）
   python vla-scripts/test_split_instr_demo.py

可选参数：
   --host 127.0.0.1
   --port 5007
   --trajectory_id 335VBRURERYYZ1PYVCX3K9WVXVEE9U
   --max_steps 10
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

from traj_data_loader import get_instruction_by_trajectory_id, load_trajectory_instructions


def post_json(url: str, payload: dict, timeout: int = 90) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8")
    return json.loads(body)


def main() -> None:
    parser = argparse.ArgumentParser(description="调用 /spilt_instr 并展示输入输出")
    parser.add_argument("--host", default="127.0.0.1", type=str)
    parser.add_argument("--port", default=5007, type=int)
    parser.add_argument("--trajectory_id", default="", type=str)
    parser.add_argument("--max_steps", default=12, type=int)
    parser.add_argument(
        "--test_data_dir",
        default=str(Path(__file__).resolve().parents[1] / "test_data"),
        type=str,
    )
    args = parser.parse_args()

    # 选择一个轨迹作为样例输入
    trajectory_id = args.trajectory_id
    if not trajectory_id:
        traj_map = load_trajectory_instructions(args.test_data_dir)
        if not traj_map:
            raise RuntimeError(f"未在 {args.test_data_dir} 找到可用轨迹指令")
        trajectory_id = next(iter(traj_map.keys()))

    instruction = get_instruction_by_trajectory_id(args.test_data_dir, trajectory_id)
    if not instruction:
        raise RuntimeError(f"trajectory_id={trajectory_id} 未找到 instruction_text")

    url = f"http://{args.host}:{args.port}/spilt_instr"
    payload = {
        "trajectory_id": trajectory_id,
        "max_steps": args.max_steps,
    }

    print("=" * 90)
    print("[输入 trajectory_id]")
    print(trajectory_id)
    print("\n[输入 instruction]")
    print(instruction)
    print("=" * 90)

    response = post_json(url, payload)

    print("[接口返回 status]")
    print(response.get("status"))
    print("\n[接口返回 numbered_text]")
    print(response.get("numbered_text", ""))
    print("\n[接口返回完整 JSON]")
    print(json.dumps(response, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
