"""
实时动作执行脚本：加载 OpenVLA 模型，提供 HTTP 服务并返回动作。
新增：
1) /spilt_instr（兼容 /split_instr）接口，用于将长导航指令切分为子目标。
2) /judge 接口，用于根据子目标、位姿与图像判断执行状态并更新标记。
"""

import base64
import logging
import os
import sys
import time
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from flask import Flask, jsonify, request
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor

# 兼容从不同工作目录启动脚本
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.append(str(PROJECT_ROOT))
sys.path.append(str(SCRIPT_DIR))

from instruction_splitter import OpenAIInstructionSplitter
from openai_rate_limiter import OpenAIRateLimiter
from subgoal_judge import OpenAISubgoalJudge
from traj_data_loader import get_instruction_by_trajectory_id, load_trajectory_instructions

log = logging.getLogger(__name__)


class OpenVLAActionAgent:
    def __init__(self, cfg):
        # Device setup
        self.cfg = cfg
        self.gpu_id = cfg.get("gpu_id", 0)
        self.device = torch.device(f"cuda:{self.gpu_id}")

        # Load model and processor
        self.model_path = cfg.get("model_path")
        log.info(f"Loading model: {self.model_path}")

        self.processor = AutoProcessor.from_pretrained(
            self.model_path,
            trust_remote_code=True,
        )
        log.info(f"Processor type: {type(self.processor)}")

        self.model = AutoModelForVision2Seq.from_pretrained(
            self.model_path,
            attn_implementation="flash_attention_2",
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        ).to(self.device)
        log.info(f"VLA model type: {type(self.model)}")

        self.model.eval()

        # Setup HTTP server
        self.app = Flask(__name__)
        self.port = cfg.get("http_port", 5000)

        # Other configurations
        self.unnorm_key = cfg.get("unnorm_key", "sim")
        self.do_sample = cfg.get("do_sample", False)

        # 指令切分配置
        self.test_data_dir = cfg.get("test_data_dir", str(PROJECT_ROOT / "test_data"))

        # 统一上游调用限流器：保证 split/judge 一次只放行一个请求，减少 429
        self.openai_call_limiter = OpenAIRateLimiter(
            min_interval_sec=float(cfg.get("openai_min_interval_sec", 0.8)),
            max_retries=int(cfg.get("openai_max_retries", 3)),
            retry_wait_sec=float(cfg.get("openai_retry_wait_sec", 1.0)),
            retry_backoff=float(cfg.get("openai_retry_backoff", 2.0)),
            jitter_sec=float(cfg.get("openai_retry_jitter_sec", 0.2)),
        )

        self.instr_splitter = OpenAIInstructionSplitter(
            api_key=cfg.get("openai_api_key", os.getenv("MODELSCOPE_API_KEY", "")),
            base_url=cfg.get("openai_base_url", os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")),
            model=cfg.get("openai_model", os.getenv("OPENAI_MODEL", "gpt-4o-mini")),
            timeout_sec=int(cfg.get("openai_timeout_sec", 60)),
            call_limiter=self.openai_call_limiter,
        )

        # 子目标状态判定配置（默认复用 openai_* 配置）
        self.subgoal_judge = OpenAISubgoalJudge(
            api_key=cfg.get("judge_openai_api_key", cfg.get("openai_api_key", os.getenv("MODELSCOPE_API_KEY", ""))),
            base_url=cfg.get(
                "judge_openai_base_url",
                cfg.get("openai_base_url", os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")),
            ),
            model=cfg.get("judge_openai_model", cfg.get("openai_model", os.getenv("OPENAI_MODEL", "gpt-4o-mini"))),
            timeout_sec=int(cfg.get("judge_openai_timeout_sec", cfg.get("openai_timeout_sec", 180))),
            call_limiter=self.openai_call_limiter,
        )

        self.setup_routes()

    def setup_routes(self):
        @self.app.route('/reset', methods=['POST'])
        def reset():
            # 目前没有持久化状态，无需特殊处理
            return jsonify({"status_code": "success", "message": "State reset successfully"})

        @self.app.route('/predict', methods=['POST'])
        def predict():
            try:
                data = request.json

                # Decode image
                img_bytes = base64.b64decode(data["image"])
                image = Image.open(BytesIO(img_bytes))

                # Retrieve instruction and state
                instruction = data["instr"]
                proprio = np.array(data["proprio"], dtype=np.float32)
                proprio_str = ','.join([str(round(x, 1)) for x in proprio])

                # Build prompt
                prompt = f"In: Current State: {proprio_str}, What action should the uav take to {instruction}?\nOut:"
                log.info(f"Prompt: {prompt}")

                start_time = time.time()
                with torch.inference_mode():
                    action_tokens = self.act(image, prompt)
                end_time = time.time()
                log.info(f"Inference time: {end_time - start_time:.3f} seconds")
                log.info(f"Predicted action tokens: {action_tokens.tolist()}")

                return jsonify({
                    "status": "success",
                    "action_tokens": action_tokens.tolist(),
                    "message": "Action tokens generated successfully",
                })

            except Exception as exc:
                import traceback
                traceback.print_exc()
                return jsonify({
                    "status": "error",
                    "message": str(exc) + traceback.format_exc(),
                }), 500

        @self.app.route('/split_instr', methods=['POST'])
        def split_instr():
            """
            说明：
            - 兼容 /split_instr，避免拼写误差。

            入参 JSON 支持：
            1. instruction: 直接传入一条长指令
            2. trajectory_id: 从 test_data 中按轨迹 ID 取 instruction
            3. all: 是否处理 test_data 下全部轨迹（默认 True）
            """
            try:
                data = request.get_json(silent=True) or {}
                instruction = (data.get("instruction") or "").strip()
                trajectory_id = (data.get("trajectory_id") or "").strip()
                split_all = bool(data.get("all", True))

                # 模式 1：直接切分传入指令
                if instruction:
                    sub_goals = self.instr_splitter.split_instruction(instruction)
                    return jsonify({
                        "status": "success",
                        "mode": "single_instruction",
                        "instruction": instruction,
                        "sub_goals": sub_goals,
                        "numbered_text": self.to_numbered_text(sub_goals),
                    })

                # 模式 2：按 trajectory_id 读取 test_data
                if trajectory_id:
                    traj_instruction = get_instruction_by_trajectory_id(self.test_data_dir, trajectory_id)
                    if not traj_instruction:
                        return jsonify({
                            "status": "error",
                            "message": f"未找到 trajectory_id={trajectory_id} 对应指令",
                        }), 404

                    sub_goals = self.instr_splitter.split_instruction(traj_instruction)
                    return jsonify({
                        "status": "success",
                        "mode": "single_trajectory",
                        "trajectory_id": trajectory_id,
                        "instruction": traj_instruction,
                        "sub_goals": sub_goals,
                        "numbered_text": self.to_numbered_text(sub_goals),
                    })

                # 模式 3：默认处理全部轨迹
                if split_all:
                    traj_map = load_trajectory_instructions(self.test_data_dir)
                    results = []
                    for traj_id, traj_instruction in traj_map.items():
                        sub_goals = self.instr_splitter.split_instruction(traj_instruction)
                        results.append({
                            "trajectory_id": traj_id,
                            "instruction": traj_instruction,
                            "sub_goals": sub_goals,
                            "numbered_text": self.to_numbered_text(sub_goals),
                        })

                    return jsonify({
                        "status": "success",
                        "mode": "all_trajectories",
                        "test_data_dir": self.test_data_dir,
                        "count": len(results),
                        "results": results,
                    })

                return jsonify({"status": "error", "message": "未提供有效参数"}), 400

            except Exception as exc:
                import traceback
                traceback.print_exc()
                return jsonify({
                    "status": "error",
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                }), 500

        @self.app.route('/judge', methods=['POST'])
        def judge_subgoals():
            """
            子目标状态判定接口。

            入参 JSON 支持：
            1) sub_goals: list[str]，可带或不带状态前缀
               例如 ["(complete)1、take off", "(processing)2、move forward", "3、turn right"]
            2) numbered_text: 多行文本，与 sub_goals 二选一即可
            3) prev_poses: 前几步位姿（list）
            4) current_pose: 当前位姿（list）
            5) start_image: 起始图片 base64
            6) current_image: 当前图片 base64

            返回：
            - sub_goals_with_status: ["(complete)1、...", "(processing)2、...", "(TODO)3、..."]
            - items: [{index, text, status}, ...]
            """
            try:
                data = request.get_json(silent=True) or {}

                sub_goals = data.get("sub_goals") or []
                numbered_text = data.get("numbered_text") or ""
                prev_poses = data.get("prev_poses") or []
                current_pose = data.get("current_pose") or data.get("proprio") or []
                start_image = data.get("start_image") or ""
                current_image = data.get("current_image") or data.get("image") or ""

                result = self.subgoal_judge.judge_subgoals(
                    sub_goals=sub_goals,
                    numbered_text=numbered_text,
                    prev_poses=prev_poses,
                    current_pose=current_pose,
                    start_image_b64=start_image,
                    current_image_b64=current_image,
                )

                items = result.get("items", [])
                numbered = result.get("numbered_text", "")
                as_list = numbered.split("\n") if numbered else []

                return jsonify({
                    "status": "success",
                    "mode": "judge_subgoals",
                    "items": items,
                    "sub_goals_with_status": as_list,
                    "numbered_text": numbered,
                })

            except Exception as exc:
                import traceback
                traceback.print_exc()
                return jsonify({
                    "status": "error",
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                }), 500

    def run(self):
        """Start the HTTP server."""
        log.info(f"Starting HTTP server on port {self.port}")
        self.app.run(host='0.0.0.0', port=self.port, threaded=False)

    def act(self, image, prompt):
        """Run action inference and return discretized action bins.

        Args:
            image: PIL.Image instance
            prompt: str, prompt text

        Returns:
            np.ndarray: [4] action bin array in [0, 98]
        """
        inputs = self.processor(prompt, image)
        inputs = inputs.to(self.device, dtype=torch.bfloat16)
        input_ids = inputs["input_ids"]

        # Match the prompt suffix handling used by OpenVLA's predict_action implementation.
        if not torch.all(input_ids[:, -1] == 29871):
            empty_token = torch.tensor([[29871]], device=input_ids.device, dtype=input_ids.dtype)
            input_ids = torch.cat((input_ids, empty_token), dim=1)

        input_length = input_ids.shape[1]
        generated_ids = self.model.generate(
            input_ids,
            pixel_values=inputs["pixel_values"],
            max_new_tokens=12,
            do_sample=self.do_sample,
        )

        generated_token_ids = generated_ids[0, input_length:].cpu().numpy()
        generated_text = self.processor.tokenizer.decode(generated_token_ids, skip_special_tokens=True).strip()
        log.info(f"Generated action text: {generated_text}")

        action_bins = self.model._parse_action_text(generated_text)
        return action_bins

    @staticmethod
    def to_numbered_text(steps):
        if not steps:
            return ""
        return "\n".join([f"{idx}、{txt}" for idx, txt in enumerate(steps, start=1)])


def main():
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    )

    # Configuration
    cfg = {
        ## act_model 配置
        "gpu_id": 0,
        "model_path": "/home/Newdisk/wzq/UAV-Flow-main/UAV-Finetune/openvla+b2+lr-0.0001+lora-r32+dropout-0.0",  # Replace with the actual model path
        "http_port": 5007,
        "unnorm_key": "sim",
        "do_sample": False,

        ## instruction_splitter model 配置
        """
        parser.add_argument("--api_key", type=str, default="sk-kjae4oWnvMfsTTpHauxK3KAuV1MOvAM3SSaIte2aX7NxkSvK", help="OpenAI 兼容 API key")
        # sk-kjae4oWnvMfsTTpHauxK3KAuV1MOvAM3SSaIte2aX7NxkSvK
        parser.add_argument("--base_url", type=str, default="https://aiberm.com/v1", help="OpenAI 兼容 base_url")
        # https://aiberm.com/v1
        parser.add_argument("--model", type=str, default="minimax/minimax-m2.5", help="模型名")
        # minimax/minimax-m2.5
        """
        "test_data_dir": r"/home/Newdisk/wzq/UAV-Flow-main/OpenVLA-UAV/test_data",
        "openai_api_key": "ms-deeb1cbc-adee-4836-8c11-d8498e891ef5",  # TODO: 你可以直接填，也可以用环境变量 OPENAI_API_KEY
        "openai_base_url": "https://api-inference.modelscope.cn/v1",
        "openai_model": "MiniMax/MiniMax-M2.5",
        "openai_timeout_sec": 60,
        "openai_min_interval_sec": 0.8,
        "openai_max_retries": 20,
        "openai_retry_wait_sec": 1.0,
        "openai_retry_backoff": 2.0,
        "openai_retry_jitter_sec": 0.2,

        ## judge 可单独配置（不配则复用 openai_*）
        "judge_openai_model": "MiniMax/MiniMax-M2.5",
    }

    # Create and run agent
    agent = OpenVLAActionAgent(cfg)
    agent.run()


if __name__ == "__main__":
    main()
