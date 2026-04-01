"""
子目标状态判定模块：
根据子目标列表、历史/当前位姿与图像信息，调用 OpenAI 兼容接口判断每个子目标状态。
状态集合固定为：complete / processing / TODO。
"""

from __future__ import annotations

import json
import re
import urllib.request
from typing import Dict, List, Optional, Tuple

from openai_rate_limiter import OpenAIRateLimiter


VALID_STATUSES = {"complete", "processing", "TODO"}


class OpenAISubgoalJudge:
    """子目标状态判定器。"""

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

    def judge_subgoals(
        self,
        sub_goals: Optional[List[str]] = None,
        numbered_text: str = "",
        prev_poses: Optional[List[float]] = None,
        current_pose: Optional[List[float]] = None,
        start_image_b64: str = "",
        current_image_b64: str = "",
    ) -> Dict[str, object]:
        """
        输入子目标与飞行上下文，输出状态更新后的子目标列表。
        支持 sub_goals 已带状态前缀，内部会先规范化再更新。
        """
        if not self.api_key:
            raise ValueError("未配置 openai_api_key（或环境变量 OPENAI_API_KEY）。")
        if not self.base_url:
            raise ValueError("未配置 openai_base_url。")
        if not self.model:
            raise ValueError("未配置 openai_model。")

        normalized = self._normalize_goals(sub_goals=sub_goals or [], numbered_text=numbered_text)
        if not normalized:
            return {"items": [], "numbered_text": ""}

        raw_text = self._call_chat_completions(
            goals=normalized,
            prev_poses=prev_poses or [],
            current_pose=current_pose or [],
            start_image_b64=start_image_b64,
            current_image_b64=current_image_b64,
        )
        model_status_map = self._parse_status_json(raw_text)
        merged = self._merge_status(normalized, model_status_map)
        merged = self._force_single_processing(merged)
        return {
            "items": merged,
            "numbered_text": self.to_status_numbered_text(merged),
        }

    def _normalize_goals(self, sub_goals: List[str], numbered_text: str) -> List[Dict[str, object]]:
        items: List[Dict[str, object]] = []

        if sub_goals:
            for i, raw in enumerate(sub_goals, start=1):
                status, idx, text = self._parse_goal_line(raw, fallback_idx=i)
                items.append({"index": idx, "text": text, "status": status})
            return items

        lines = [ln.strip() for ln in (numbered_text or "").splitlines() if ln.strip()]
        for i, ln in enumerate(lines, start=1):
            status, idx, text = self._parse_goal_line(ln, fallback_idx=i)
            items.append({"index": idx, "text": text, "status": status})
        return items

    def _parse_goal_line(self, line: str, fallback_idx: int) -> Tuple[str, int, str]:
        text = (line or "").strip()
        status = "TODO"
        idx = fallback_idx

        # 支持 "(complete)1、..." / "complete 1. ..." / "(TODO) ..."
        status_match = re.match(r"^\(?\s*(complete|processing|TODO)\s*\)?\s*", text, flags=re.IGNORECASE)
        if status_match:
            raw_status = status_match.group(1)
            normalized_status = "TODO" if raw_status.upper() == "TODO" else raw_status.lower()
            status = normalized_status if normalized_status in VALID_STATUSES else "TODO"
            text = text[status_match.end():].strip()

        num_match = re.match(r"^(\d+)\s*[、\.)]\s*(.*)$", text)
        if num_match:
            idx = int(num_match.group(1))
            text = (num_match.group(2) or "").strip()

        return status, idx, text

    def _build_user_content(
        self,
        goals: List[Dict[str, object]],
        prev_poses: List[float],
        current_pose: List[float],
        start_image_b64: str,
        current_image_b64: str,
    ) -> object:
        goal_lines = [
            f"{item['index']}|{item['status']}|{item['text']}"
            for item in goals
        ]
        prompt = (
            "请根据输入上下文判断每个子目标当前状态。\n"
            "状态只允许 complete / processing / TODO。\n"
            "要求：\n"
            "1) processing 必须且只能有一个；\n"
            "2) 若输入里已有状态，请在此基础上判断是否变化并更新；\n"
            "3) 不要改写子目标文本，不要增删子目标；\n"
            "4) 仅输出 JSON 数组，不要输出额外说明。\n"
            "JSON 格式示例：\n"
            '[{"index":1,"status":"complete"},{"index":2,"status":"processing"}]\n\n'
            f"子目标列表（index|current_status|text）：\n{chr(10).join(goal_lines)}\n\n"
            f"前几步位姿: {prev_poses}\n"
            f"当前位姿: {current_pose}\n"
            "下面还会提供起始图片与当前图片。"
        )

        has_images = bool(start_image_b64.strip()) or bool(current_image_b64.strip())
        if not has_images:
            return prompt

        content = [{"type": "text", "text": prompt}]
        if start_image_b64.strip():
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{start_image_b64.strip()}"},
                }
            )
        if current_image_b64.strip():
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{current_image_b64.strip()}"},
                }
            )
        return content

    def _call_chat_completions(
        self,
        goals: List[Dict[str, object]],
        prev_poses: List[float],
        current_pose: List[float],
        start_image_b64: str,
        current_image_b64: str,
    ) -> str:
        endpoint = f"{self.base_url}/chat/completions"
        user_content = self._build_user_content(
            goals=goals,
            prev_poses=prev_poses,
            current_pose=current_pose,
            start_image_b64=start_image_b64,
            current_image_b64=current_image_b64,
        )

        payload = {
            "model": self.model,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "system",
                    "content": "你是无人机子目标执行状态判定助手，输出必须是 JSON。",
                },
                {"role": "user", "content": user_content},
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
                return self.call_limiter.call(_do_request, tag="judge_subgoals")
            return _do_request()
        except Exception as exc:
            raise RuntimeError(f"调用 OpenAI 接口失败: {exc}") from exc

    def _parse_status_json(self, text: str) -> Dict[int, str]:
        cleaned = (text or "").strip()
        # 兼容 ```json ... ``` 包裹
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)

        try:
            data = json.loads(cleaned)
        except Exception as exc:
            raise RuntimeError(f"状态判定输出非 JSON，原始输出: {text}") from exc

        if not isinstance(data, list):
            raise RuntimeError(f"状态判定 JSON 不是数组: {data}")

        status_map: Dict[int, str] = {}
        for item in data:
            if not isinstance(item, dict):
                continue
            idx = int(item.get("index", 0))
            raw_status = str(item.get("status", "")).strip()
            if raw_status.upper() == "TODO":
                status = "TODO"
            else:
                status = raw_status.lower()
            if idx > 0 and status in VALID_STATUSES:
                status_map[idx] = status
        return status_map

    def _merge_status(self, goals: List[Dict[str, object]], model_status_map: Dict[int, str]) -> List[Dict[str, object]]:
        merged: List[Dict[str, object]] = []
        for item in goals:
            idx = int(item["index"])
            current_status = str(item.get("status", "TODO"))
            new_status = model_status_map.get(idx, current_status)
            if new_status not in VALID_STATUSES:
                new_status = current_status if current_status in VALID_STATUSES else "TODO"
            merged.append(
                {
                    "index": idx,
                    "text": str(item.get("text", "")),
                    "status": new_status,
                }
            )
        return merged

    def _force_single_processing(self, goals: List[Dict[str, object]]) -> List[Dict[str, object]]:
        processing_indices = [i for i, g in enumerate(goals) if g["status"] == "processing"]
        if len(processing_indices) == 1:
            return goals

        if len(processing_indices) > 1:
            keep_idx = processing_indices[0]
            for i in processing_indices[1:]:
                goals[i]["status"] = "TODO"
            goals[keep_idx]["status"] = "processing"
            return goals

        # 没有 processing 时：优先把第一个 TODO 设为 processing；若都 complete，则把最后一个设为 processing。
        for i, g in enumerate(goals):
            if g["status"] == "TODO":
                goals[i]["status"] = "processing"
                return goals
        if goals:
            goals[-1]["status"] = "processing"
        return goals

    @staticmethod
    def to_status_numbered_text(items: List[Dict[str, object]]) -> str:
        lines: List[str] = []
        for item in sorted(items, key=lambda x: int(x["index"])):
            lines.append(f"({item['status']}){item['index']}、{item['text']}")
        return "\n".join(lines)