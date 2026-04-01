"""
指令切分模块：调用 OpenAI 兼容 Chat Completions 接口，
把较长的导航 instruction 切成编号子目标（1、2、3...）。
"""

from __future__ import annotations

import json
import re
import urllib.request
from typing import List, Optional

from openai_rate_limiter import OpenAIRateLimiter


class OpenAIInstructionSplitter:
    """长指令切分器。"""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        timeout_sec: int = 60,
        call_limiter: Optional[OpenAIRateLimiter] = None,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.base_url = (base_url or "").rstrip("/")
        self.model = (model or "").strip()
        self.timeout_sec = timeout_sec
        self.call_limiter = call_limiter

    def split_instruction(self, instruction: str) -> List[str]:
        """对单条 instruction 做切分，返回子目标列表。"""
        instruction = (instruction or "").strip()
        if not instruction:
            return []

        if not self.api_key:
            raise ValueError("未配置 openai_api_key（或环境变量 OPENAI_API_KEY）。")
        if not self.base_url:
            raise ValueError("未配置 openai_base_url。")
        if not self.model:
            raise ValueError("未配置 openai_model。")

        prompt = self._build_prompt(instruction)
        raw_text = self._call_chat_completions(prompt)

        steps = self._parse_numbered_steps(raw_text)
        if not steps:
            # 兜底：模型没按编号格式输出时，按连接词和标点做轻量切分
            steps = self._fallback_split(instruction)

        return steps

    def _build_prompt(self, instruction: str) -> str:
        return (
            "你是无人机导航任务分解助手。\n"
            "请把输入的导航指令拆分成短小且可执行的子目标。\n"
            "输出要求：\n"
            "1. 仅输出编号列表，不要解释；\n"
            "2. 每行一个子目标，格式固定为 `1、...`；\n"
            "3. 保持原始时序，不新增地标；\n"
            "4. 保持英文的输出格式\n"
            f"原始指令：{instruction}"
        )

    def _call_chat_completions(self, prompt: str) -> str:
        endpoint = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": "你擅长把复杂导航指令拆分成原子子目标。"},
                {"role": "user", "content": prompt},
            ],
        }

        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )

        def _do_request() -> str:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                body = resp.read().decode("utf-8")
            data = json.loads(body)
            try:
                return data["choices"][0]["message"]["content"].strip()
            except Exception as exc:
                raise RuntimeError(f"OpenAI 返回格式异常: {data}") from exc

        try:
            if self.call_limiter is not None:
                return self.call_limiter.call(_do_request, tag="split_instruction")
            return _do_request()
        except Exception as exc:
            raise RuntimeError(f"调用 OpenAI 接口失败: {exc}") from exc

    def _parse_numbered_steps(self, text: str) -> List[str]:
        """解析 `1、` / `1.` / `1)` 等编号格式。"""
        pattern = re.compile(r"(?:^|\n)\s*\d+[、\.)]\s*(.+)")
        return [m.strip() for m in pattern.findall(text) if m.strip()]

    def _fallback_split(self, instruction: str) -> List[str]:
        parts = re.split(r"\.|,|;|，|。|；| and | then |然后|接着|再", instruction)
        return [p.strip() for p in parts if p and p.strip()]