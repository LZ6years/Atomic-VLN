"""
测试脚本：使用指定轨迹数据，按间隔抽样 10 个时间步调用 /judge，
并将各时间步结果写入文件，便于人工检查。

用法示例：
1) 启动服务（另一个终端）
   python vla-scripts/openvla_act.py

2) 运行本脚本
   python vla-scripts/test_judge_demo.py
"""

from __future__ import annotations

import argparse
import base64
import json
import random
import socket
import time
from pathlib import Path
from typing import Any, Dict, List
import urllib.error
import urllib.request


TRAJ_ID = "3DA79LNS6HTE9IIF4YLOSITA0AUT3F"
RETRYABLE_HTTP_CODES = {429, 500, 502, 503, 504}


def is_retryable_error(exc: Exception) -> bool:
    """判断异常是否适合重试。"""
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in RETRYABLE_HTTP_CODES

    if isinstance(exc, urllib.error.URLError):
        reason = exc.reason
        if isinstance(reason, TimeoutError):
            return True
        if isinstance(reason, socket.timeout):
            return True
        if isinstance(reason, ConnectionRefusedError):
            return True
        if isinstance(reason, OSError):
            # 覆盖 WinError 10061 等连接失败场景
            return True

    return False


def post_json(url: str, payload: dict, timeout: int = 180) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8")
    return json.loads(body)


def post_json_with_retry(
    url: str,
    payload: dict,
    timeout: int,
    max_retries: int,
    retry_wait_sec: float,
    retry_backoff: float,
    tag: str,
) -> tuple[dict, int]:
    """
    带重试的 POST JSON。
    返回: (response_json, 实际尝试次数)
    """
    attempts = max(1, max_retries + 1)
    last_exc: Exception | None = None

    for attempt in range(1, attempts + 1):
        try:
            resp = post_json(url, payload, timeout=timeout)
            return resp, attempt
        except Exception as exc:
            last_exc = exc
            can_retry = attempt < attempts and is_retryable_error(exc)
            if not can_retry:
                raise

            # 指数退避 + 少量随机抖动，避免高并发时同频重试
            sleep_sec = retry_wait_sec * (retry_backoff ** (attempt - 1))
            sleep_sec += random.uniform(0, min(0.3, retry_wait_sec))
            print(f"[RETRY] {tag} 第{attempt}/{attempts}次失败，{sleep_sec:.2f}s后重试: {exc}")
            time.sleep(sleep_sec)

    # 正常不会走到这里，兜底抛出最后一次异常
    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"{tag} 未知错误")


def image_to_base64(image_path: Path) -> str:
    return base64.b64encode(image_path.read_bytes()).decode("utf-8")


def sample_steps(total_steps: int, sample_count: int) -> List[int]:
    """在 [1, total_steps] 上均匀抽样 sample_count 个时间步（含首尾）。"""
    if total_steps <= 0:
        return []
    if sample_count <= 1:
        return [1]

    picks: List[int] = []
    for i in range(sample_count):
        # 四舍五入保证覆盖首尾，后续去重并补齐
        pos = 1 + round(i * (total_steps - 1) / (sample_count - 1))
        picks.append(int(pos))

    dedup: List[int] = []
    for p in picks:
        if p not in dedup:
            dedup.append(p)

    cur = 1
    while len(dedup) < sample_count and cur <= total_steps:
        if cur not in dedup:
            dedup.append(cur)
        cur += 1

    dedup.sort()
    return dedup[:sample_count]


def split_instruction(
    host: str,
    port: int,
    instruction: str,
    max_retries: int,
    retry_wait_sec: float,
    retry_backoff: float,
) -> List[str]:
    """先调用 /split_instr 得到子目标；失败时做轻量回退。"""
    split_url = f"http://{host}:{port}/split_instr"
    try:
        split_resp, used_attempts = post_json_with_retry(
            split_url,
            {"instruction": instruction},
            timeout=180,
            max_retries=max_retries,
            retry_wait_sec=retry_wait_sec,
            retry_backoff=retry_backoff,
            tag="/split_instr",
        )
        print(f"[INFO] /split_instr 成功，尝试次数: {used_attempts}")
        goals = split_resp.get("sub_goals") or []
        goals = [str(x).strip() for x in goals if str(x).strip()]
        if goals:
            return goals
    except Exception as exc:
        print(f"[WARN] /split_instr 调用失败，使用本地回退切分: {exc}")

    # 本地回退：按句号切
    fallback = [x.strip() for x in instruction.replace(";", ".").split(".") if x.strip()]
    return fallback


def main() -> None:
    parser = argparse.ArgumentParser(description="使用轨迹数据调用 /judge 并输出 10 个时间步结果")
    parser.add_argument("--host", default="127.0.0.1", type=str)
    parser.add_argument("--port", default=5007, type=int)
    parser.add_argument("--sample_count", default=10, type=int)
    parser.add_argument("--history_window", default=5, type=int, help="每个时间步传入的历史位姿窗口长度")
    parser.add_argument("--max_retries", default=3, type=int, help="每次请求最大重试次数")
    parser.add_argument("--retry_wait_sec", default=1.0, type=float, help="首次重试等待秒数")
    parser.add_argument("--retry_backoff", default=2.0, type=float, help="重试退避倍率")
    parser.add_argument(
        "--traj_dir",
        default=f"//home//Newdisk//wzq//UAV-Flow-main//OpenVLA-UAV//test_data//{TRAJ_ID}",
        type=str,
    )
    parser.add_argument(
        "--output",
        default="",
        type=str,
        help="输出文件路径（默认写到当前脚本目录）",
    )
    args = parser.parse_args()

    traj_dir = Path(args.traj_dir)
    json_path = traj_dir / f"{TRAJ_ID}.json"
    if not json_path.exists():
        raise FileNotFoundError(f"未找到轨迹 JSON: {json_path}")

    traj_data = json.loads(json_path.read_text(encoding="utf-8"))
    instruction = str((traj_data.get("instruction") or {}).get("instruction_text") or "").strip()
    reference_path = traj_data.get("reference_path") or []

    if not instruction:
        raise RuntimeError("轨迹 JSON 中 instruction_text 为空")
    if not reference_path:
        raise RuntimeError("轨迹 JSON 中 reference_path 为空")

    total_steps = len(reference_path)
    sampled_steps = sample_steps(total_steps=total_steps, sample_count=args.sample_count)
    if not sampled_steps:
        raise RuntimeError("无法生成采样时间步")

    print(f"[INFO] 轨迹: {TRAJ_ID}")
    print(f"[INFO] 总时间步: {total_steps}")
    print(f"[INFO] 采样时间步: {sampled_steps}")
    print(
        f"[INFO] 重试配置: max_retries={args.max_retries}, "
        f"retry_wait_sec={args.retry_wait_sec}, retry_backoff={args.retry_backoff}"
    )

    # 1) 先取子目标
    sub_goals = split_instruction(
        args.host,
        args.port,
        instruction,
        max_retries=args.max_retries,
        retry_wait_sec=args.retry_wait_sec,
        retry_backoff=args.retry_backoff,
    )
    if not sub_goals:
        raise RuntimeError("未能获得子目标列表")

    # 2) 准备固定的起始图像
    start_image_path = traj_dir / "1.png"
    if not start_image_path.exists():
        raise FileNotFoundError(f"未找到起始图像: {start_image_path}")
    start_image_b64 = image_to_base64(start_image_path)

    # 3) 逐时间步调用 /judge，并持续传递状态
    judge_url = f"http://{args.host}:{args.port}/judge"
    rolling_sub_goals: List[str] = list(sub_goals)
    step_results: List[Dict[str, Any]] = []
    success_count = 0

    for step in sampled_steps:
        # step 是 1-based，reference_path 是 0-based
        current_idx = step - 1
        current_pose = reference_path[current_idx]

        hist_start = max(0, current_idx - max(0, args.history_window))
        prev_poses = reference_path[hist_start:current_idx]

        current_image_path = traj_dir / f"{step}.png"
        if not current_image_path.exists():
            raise FileNotFoundError(f"未找到当前图像: {current_image_path}")
        current_image_b64 = image_to_base64(current_image_path)

        payload = {
            "sub_goals": rolling_sub_goals,
            "prev_poses": prev_poses,
            "current_pose": current_pose,
            "start_image": start_image_b64,
            "current_image": current_image_b64,
        }

        step_record: Dict[str, Any] = {
            "step": step,
            "current_pose": current_pose,
            "prev_pose_count": len(prev_poses),
            "request_sub_goals": rolling_sub_goals,
        }

        try:
            resp, used_attempts = post_json_with_retry(
                judge_url,
                payload,
                timeout=240,
                max_retries=args.max_retries,
                retry_wait_sec=args.retry_wait_sec,
                retry_backoff=args.retry_backoff,
                tag=f"/judge step={step}",
            )
            step_record["retry_attempts"] = used_attempts
            step_record["raw_response"] = resp
            if resp.get("status") == "success":
                rolling_sub_goals = resp.get("sub_goals_with_status") or rolling_sub_goals
                step_record["ok"] = True
                step_record["numbered_text"] = resp.get("numbered_text", "")
                step_record["sub_goals_with_status"] = rolling_sub_goals
                success_count += 1
                print(f"[OK] step={step} 完成 (attempts={used_attempts})")
            else:
                step_record["ok"] = False
                step_record["error"] = f"/judge 返回失败: {json.dumps(resp, ensure_ascii=False)}"
                print(f"[FAIL] step={step} /judge 返回失败 (attempts={used_attempts})")
        except Exception as exc:
            step_record["ok"] = False
            step_record["error"] = str(exc)
            print(f"[FAIL] step={step} 请求异常: {exc}")

        step_results.append(step_record)

    out_path = Path(args.output) if args.output else (Path(__file__).parent / f"judge_results_{TRAJ_ID}.json")

    final_output = {
        "trajectory_id": TRAJ_ID,
        "instruction": instruction,
        "total_steps": total_steps,
        "sampled_steps": sampled_steps,
        "sample_count": len(sampled_steps),
        "history_window": args.history_window,
        "retry_config": {
            "max_retries": args.max_retries,
            "retry_wait_sec": args.retry_wait_sec,
            "retry_backoff": args.retry_backoff,
        },
        "initial_sub_goals": sub_goals,
        "success_count": success_count,
        "results": step_results,
    }

    out_path.write_text(json.dumps(final_output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[完成] 已写入结果文件: {out_path}")
    print(f"[完成] 成功步数: {success_count}/{len(sampled_steps)}")


if __name__ == "__main__":
    main()