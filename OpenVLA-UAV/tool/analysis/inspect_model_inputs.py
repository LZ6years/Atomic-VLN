"""
功能说明：
1. 用于手动检查模型输入对输出 action bins 的影响。
2. 支持从数据集样本中读取 baseline 输入，也支持直接手动指定图像、指令和 state。
3. 支持在 baseline 基础上修改 instruction 或 state，方便做自定义对比测试，而不局限于固定消融。
4. 调用现有 /predict 推理接口，保存请求内容、模型输出和差异结果到固定分析目录。
5. 适合快速验证“修改指令后是否影响输出”“修改 state 后是否影响输出”等问题。
"""

import argparse
import base64
import json
import shutil
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[3]
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = REPO_ROOT / "dataset" / "train-data"
DEFAULT_SERVER_URL = "http://127.0.0.1:5007/predict"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "analysis" / "input_inspection"
DEFAULT_SERVER_LOG_PATH = PROJECT_ROOT / "openvla_act.log"


def parse_state(state_str: str) -> List[float]:
    values = [item.strip() for item in state_str.split(",")]
    if len(values) != 4:
        raise ValueError(f"Expected 4 comma-separated values for state, got {len(values)}")
    return [float(item) for item in values]


def apply_state_offset(state: List[float], offset_str: str) -> List[float]:
    offset = parse_state(offset_str)
    return [float(base + delta) for base, delta in zip(state, offset)]


def list_image_paths(episode_dir: Path) -> List[Path]:
    image_paths = sorted(episode_dir.glob("*.jpg"))
    image_paths.extend(sorted(episode_dir.glob("*.png")))
    unique = sorted(set(image_paths))
    if not unique:
        raise FileNotFoundError(f"No images found in {episode_dir}")
    return unique


def load_dataset_sample(data_root: Path, episode_id: str, frame_idx: int, instruction_field: str) -> Dict[str, Any]:
    episode_dir = data_root / episode_id
    log_path = episode_dir / "log.json"
    if not log_path.exists():
        raise FileNotFoundError(f"Could not find {log_path}")

    with log_path.open("r", encoding="utf-8") as f:
        episode = json.load(f)

    image_paths = list_image_paths(episode_dir)
    if frame_idx < 0 or frame_idx >= len(image_paths):
        raise IndexError(f"frame_idx={frame_idx} is out of range for {episode_id} (0..{len(image_paths)-1})")

    proprio_all = episode.get("preprocessed_logs")
    if proprio_all is None or frame_idx >= len(proprio_all):
        raise ValueError(f"Missing preprocessed_logs for frame_idx={frame_idx} in {log_path}")

    proprio = proprio_all[frame_idx]
    state = [float(proprio[idx]) for idx in (0, 1, 2, 4)]
    instruction = episode.get(instruction_field) or episode.get("instruction") or ""

    return {
        "episode_id": episode_id,
        "frame_idx": frame_idx,
        "image_path": image_paths[frame_idx],
        "instruction": instruction,
        "instruction_field": instruction_field,
        "instruction_raw": episode.get("instruction", ""),
        "instruction_unified": episode.get("instruction_unified", ""),
        "state": state,
    }


def encode_image(image_path: Path) -> str:
    from PIL import Image

    with Image.open(image_path).convert("RGB") as image:
        buffer = BytesIO()
        image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def build_payload(image_path: Path, instruction: str, state: List[float]) -> Dict[str, Any]:
    return {
        "image": encode_image(image_path),
        "instr": instruction,
        "proprio": state,
    }


def shorten_payload(payload: Dict[str, Any], image_path: Path) -> Dict[str, Any]:
    return {
        "image_path": str(image_path),
        "instr": payload["instr"],
        "proprio": payload["proprio"],
    }


def send_prediction(server_url: str, payload: Dict[str, Any], timeout_sec: float) -> Dict[str, Any]:
    import requests

    session = requests.Session()
    session.trust_env = False
    response = session.post(server_url, json=payload, timeout=timeout_sec)
    response.raise_for_status()
    data = response.json()
    if "action_tokens" not in data:
        raise ValueError(f"Unexpected server response: {data}")
    return data


def make_output_dir(output_root: Path, explicit_output_dir: Optional[Path]) -> Path:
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


def write_json(path: Path, content: Dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(content, f, indent=2, ensure_ascii=False)


def format_state_for_display(state: List[float]) -> str:
    return "[" + ", ".join(f"{float(value):.4f}" for value in state) + "]"


def read_log_tail(log_path: Path, max_lines: int = 80) -> str:
    if not log_path.exists():
        return f"Log file not found: {log_path}\n"
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    tail = lines[-max_lines:]
    return "\n".join(tail) + ("\n" if tail else "")


def wrap_text(text: str, width: int = 34) -> List[str]:
    if not text:
        return [""]
    words = text.split()
    if not words:
        return [text]
    lines: List[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        if len(candidate) <= width:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def draw_panel(draw, panel_x: int, panel_width: int, title: str, image, text_lines: List[str], font, title_font) -> None:
    from PIL import ImageColor

    draw.rectangle((panel_x, 0, panel_x + panel_width, 720), fill=ImageColor.getrgb("#f5f5f5"))
    draw.text((panel_x + 20, 18), title, fill="black", font=title_font)
    image_x = panel_x + 20
    image_y = 60
    draw.bitmap((0, 0), image)
    line_y = 440
    for line in text_lines:
        draw.text((panel_x + 20, line_y), line, fill="black", font=font)
        line_y += 24


def create_comparison_image(
    image_path: Path,
    baseline_input: Dict[str, Any],
    baseline_bins: List[int],
    compare_input: Optional[Dict[str, Any]],
    compare_bins: Optional[List[int]],
    output_path: Path,
) -> None:
    from PIL import Image, ImageDraw, ImageFont

    original = Image.open(image_path).convert("RGB")
    preview = original.resize((380, 380))

    panel_width = 420
    panel_height = 720
    panel_count = 2 if compare_input is not None and compare_bins is not None else 1
    canvas = Image.new("RGB", (panel_width * panel_count, panel_height), color="white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    title_font = ImageFont.load_default()

    canvas.paste(preview, (20, 60))
    baseline_lines = [
        "Instruction:",
        *wrap_text(baseline_input["instr"]),
        "",
        f"State: {format_state_for_display(baseline_input['proprio'])}",
        f"Bins: {baseline_bins}",
    ]
    for i, line in enumerate(baseline_lines):
        y = 460 + i * 22
        draw.text((20, y), line, fill="black", font=font)
    draw.text((20, 18), "Baseline", fill="black", font=title_font)

    if compare_input is not None and compare_bins is not None:
        offset_x = panel_width
        canvas.paste(preview, (offset_x + 20, 60))
        diff = [compare_bins[idx] - baseline_bins[idx] for idx in range(len(baseline_bins))]
        compare_lines = [
            "Instruction:",
            *wrap_text(compare_input["instr"]),
            "",
            f"State: {format_state_for_display(compare_input['proprio'])}",
            f"Bins: {compare_bins}",
            f"Diff: {diff}",
        ]
        for i, line in enumerate(compare_lines):
            y = 460 + i * 22
            draw.text((offset_x + 20, y), line, fill="black", font=font)
        draw.text((offset_x + 20, 18), "Compare", fill="black", font=title_font)

    canvas.save(output_path)


def format_summary(
    baseline_label: str,
    baseline_input: Dict[str, Any],
    baseline_bins: List[int],
    baseline_meta: Dict[str, Any],
    compare_label: Optional[str],
    compare_input: Optional[Dict[str, Any]],
    compare_bins: Optional[List[int]],
) -> str:
    lines = [
        f"Baseline label: {baseline_label}",
        f"Instruction field: {baseline_meta.get('instruction_field')}",
        f"Instruction unified: {baseline_meta.get('instruction_unified')}",
        f"Baseline instruction: {baseline_input['instr']}",
        f"Baseline state: {baseline_input['proprio']}",
        f"Baseline bins: {baseline_bins}",
    ]
    if compare_input is not None and compare_bins is not None:
        diff = [compare_bins[idx] - baseline_bins[idx] for idx in range(len(baseline_bins))]
        lines.extend(
            [
                "",
                f"Compare label: {compare_label}",
                f"Compare instruction: {compare_input['instr']}",
                f"Compare state: {compare_input['proprio']}",
                f"Compare bins: {compare_bins}",
                f"Bin diff (compare - baseline): {diff}",
                f"Exact match: {compare_bins == baseline_bins}",
            ]
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect how instruction/state changes affect model output bins.")
    parser.add_argument("--server-url", type=str, default=DEFAULT_SERVER_URL, help="Inference server /predict URL")
    parser.add_argument("--timeout-sec", type=float, default=30.0, help="Request timeout in seconds")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT, help="Dataset root for baseline sampling")
    parser.add_argument("--episode-id", type=str, help="Episode ID under data-root")
    parser.add_argument("--frame-idx", type=int, help="Frame index within the episode")
    parser.add_argument(
        "--instruction-field",
        type=str,
        default="instruction",
        choices=["instruction", "instruction_unified"],
        help="Which instruction field to use when loading baseline from dataset",
    )
    parser.add_argument("--image-path", type=Path, help="Override image path")
    parser.add_argument("--instruction", type=str, help="Override baseline instruction")
    parser.add_argument("--state", type=str, help='Override baseline state, format: "x,y,z,yaw"')
    parser.add_argument("--compare-instruction", type=str, help="Instruction for compare input")
    parser.add_argument("--compare-state", type=str, help='State for compare input, format: "x,y,z,yaw"')
    parser.add_argument(
        "--compare-state-offset",
        type=str,
        help='Offset added on top of baseline state for compare input, format: "dx,dy,dz,dyaw"',
    )
    parser.add_argument("--server-log-path", type=Path, default=DEFAULT_SERVER_LOG_PATH, help="Path to openvla service log")
    parser.add_argument("--output-dir", type=Path, help="Optional explicit output directory")
    args = parser.parse_args()

    use_dataset_sample = args.episode_id is not None or args.frame_idx is not None
    if use_dataset_sample and (args.episode_id is None or args.frame_idx is None):
        raise ValueError("Both --episode-id and --frame-idx must be provided together")

    if use_dataset_sample:
        sample = load_dataset_sample(args.data_root, args.episode_id, args.frame_idx, args.instruction_field)
        image_path = sample["image_path"]
        instruction = sample["instruction"]
        state = sample["state"]
    else:
        if args.image_path is None or args.instruction is None or args.state is None:
            raise ValueError(
                "Provide either --episode-id/--frame-idx, or all of --image-path --instruction --state"
            )
        image_path = args.image_path
        instruction = args.instruction
        state = parse_state(args.state)
        sample = {
            "episode_id": None,
            "frame_idx": None,
            "image_path": image_path,
            "instruction": instruction,
            "instruction_field": "manual",
            "instruction_raw": instruction,
            "instruction_unified": None,
            "state": state,
        }

    if args.instruction is not None:
        instruction = args.instruction
    if args.state is not None:
        state = parse_state(args.state)
    if args.image_path is not None:
        image_path = args.image_path

    image_path = image_path.resolve()
    if not image_path.exists():
        raise FileNotFoundError(f"Could not find image path: {image_path}")

    baseline_input = build_payload(image_path, instruction, state)
    baseline_response = send_prediction(args.server_url, baseline_input, args.timeout_sec)
    baseline_bins = baseline_response["action_tokens"]

    compare_input = None
    compare_response = None
    compare_bins = None
    compare_label = None
    if args.compare_instruction is not None or args.compare_state is not None or args.compare_state_offset is not None:
        compare_instruction = args.compare_instruction if args.compare_instruction is not None else instruction
        if args.compare_state is not None:
            compare_state = parse_state(args.compare_state)
        elif args.compare_state_offset is not None:
            compare_state = apply_state_offset(list(state), args.compare_state_offset)
        else:
            compare_state = list(state)
        compare_input = build_payload(image_path, compare_instruction, compare_state)
        compare_response = send_prediction(args.server_url, compare_input, args.timeout_sec)
        compare_bins = compare_response["action_tokens"]
        compare_label = "manual_compare"

    output_dir = make_output_dir(DEFAULT_OUTPUT_ROOT, args.output_dir)
    request_payload = {
        "meta": {
            "server_url": args.server_url,
            "data_root": str(args.data_root.resolve()) if args.data_root is not None else None,
            "episode_id": sample["episode_id"],
            "frame_idx": sample["frame_idx"],
            "instruction_field": sample["instruction_field"],
            "instruction_raw": sample["instruction_raw"],
            "instruction_unified": sample["instruction_unified"],
        },
        "baseline": shorten_payload(baseline_input, image_path),
        "compare": shorten_payload(compare_input, image_path) if compare_input is not None else None,
    }
    response_payload = {
        "baseline": baseline_response,
        "compare": compare_response,
    }
    diff_payload = None
    if compare_bins is not None:
        diff_payload = {
            "baseline_bins": baseline_bins,
            "compare_bins": compare_bins,
            "diff_compare_minus_baseline": [
                compare_bins[idx] - baseline_bins[idx] for idx in range(len(baseline_bins))
            ],
            "exact_match": compare_bins == baseline_bins,
        }

    write_json(output_dir / "request.json", request_payload)
    write_json(output_dir / "response.json", response_payload)
    if diff_payload is not None:
        write_json(output_dir / "diff.json", diff_payload)
    (output_dir / "server_log_tail.txt").write_text(
        read_log_tail(args.server_log_path.resolve(), max_lines=80),
        encoding="utf-8",
    )
    create_comparison_image(
        image_path=image_path,
        baseline_input=baseline_input,
        baseline_bins=baseline_bins,
        compare_input=compare_input,
        compare_bins=compare_bins,
        output_path=output_dir / "comparison.png",
    )

    summary_text = format_summary(
        baseline_label="baseline",
        baseline_input=baseline_input,
        baseline_bins=baseline_bins,
        baseline_meta=request_payload["meta"],
        compare_label=compare_label,
        compare_input=compare_input,
        compare_bins=compare_bins,
    )
    (output_dir / "summary.txt").write_text(summary_text, encoding="utf-8")

    print(f"Output directory: {output_dir}")
    print(f"Baseline bins: {baseline_bins}")
    if compare_bins is not None:
        diff = [compare_bins[idx] - baseline_bins[idx] for idx in range(len(baseline_bins))]
        print(f"Compare bins: {compare_bins}")
        print(f"Bin diff (compare - baseline): {diff}")
        print(f"Exact match: {compare_bins == baseline_bins}")


if __name__ == "__main__":
    main()
