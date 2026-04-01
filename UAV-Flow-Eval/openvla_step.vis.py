import re
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from utils.logger import logger


def _sanitize_episode_id(episode_id: str) -> str:
    name = str(episode_id).strip()
    if not name:
        name = "unknown_episode"
    name = re.sub(r"[\\/:*?\"<>|\s]+", "_", name)
    return name


class OpenVLAStepVisualizer:
    """Save per-step OpenVLA debug images grouped by episode id."""

    def __init__(
        self,
        root_dir: Path,
        checkpoint_index: int,
        enabled: bool,
        every_n_episodes: int,
        every_n_steps: int,
    ) -> None:
        self.enabled = bool(enabled)
        self.every_n_episodes = max(1, int(every_n_episodes))
        self.every_n_steps = max(1, int(every_n_steps))
        self.base_dir = Path(root_dir) / str(checkpoint_index)
        if self.enabled:
            self.base_dir.mkdir(parents=True, exist_ok=True)

    def _should_save(self, episode_index: int, step_index: int) -> bool:
        if not self.enabled:
            return False
        if int(episode_index) % self.every_n_episodes != 0:
            return False
        if int(step_index) % self.every_n_steps != 0:
            return False
        return True
    
    def _format_pose(self, pose: List[float]) -> str:
        return "[{:.3f}, {:.3f}, {:.3f}, {:.3f}]".format(*pose[:4])

    def _compose_frame(
        self,
        rgb: np.ndarray,
        episode_id: str,
        step_index: int,
        current_pose: List[float],
        predict_instr: str,
        act_ori: Any,
    ) -> Image.Image:
        image = Image.fromarray(np.asarray(rgb).astype(np.uint8)).convert("RGB")
        img_w, img_h = image.size

        # ---------- font ----------
        font_size = max(14, img_w // 28)
        try:
            # Linux 常见字体，按需替换
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", font_size)
            font_bold = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
        except Exception:
            font = ImageFont.load_default()
            font_bold = ImageFont.load_default()

        # ---------- text ----------
        info_items = [
            ("episode_id", str(episode_id)),
            ("step", str(step_index)),
            ("pose", self._format_pose(current_pose)),
            ("predict_instr", str(predict_instr)),
            ("act_ori", self._format_pose(act_ori)),
        ]

        margin = 14
        panel_padding = 12
        line_gap = 6
        usable_w = img_w - 2 * (margin + panel_padding)

        # 用一个临时 draw 做文字测量
        dummy_img = Image.new("RGB", (10, 10))
        dummy_draw = ImageDraw.Draw(dummy_img)

        def text_width(text: str, font_obj) -> int:
            if not text:
                return 0
            bbox = dummy_draw.textbbox((0, 0), text, font=font_obj)
            return bbox[2] - bbox[0]

        def line_height(font_obj) -> int:
            bbox = dummy_draw.textbbox((0, 0), "Ag", font=font_obj)
            return bbox[3] - bbox[1]

        def wrap_by_pixel_width(prefix: str, content: str, content_font, max_width: int):
            """
            第一行带 prefix，后续行只显示内容续行
            """
            words = content.split()
            if not words:
                return [prefix]

            lines = []
            current = prefix

            for word in words:
                trial = current + (" " if current.strip() and not current.endswith(" ") else "") + word
                if text_width(trial, content_font) <= max_width:
                    current = trial
                else:
                    if current == prefix:
                        # 单个词太长，强行截断
                        partial = word
                        while text_width(prefix + partial, content_font) > max_width and len(partial) > 1:
                            partial = partial[:-1]
                        lines.append(prefix + partial)
                        remain = word[len(partial):]
                        current = remain if remain else ""
                    else:
                        lines.append(current)
                        current = "  " + word  # 缩进续行

            if current:
                lines.append(current)

            return lines

        wrapped_lines = []
        for k, v in info_items:
            prefix = f"{k}: "
            wrapped_lines.extend(wrap_by_pixel_width(prefix, v, font, usable_w))

        text_h = line_height(font)
        total_text_h = len(wrapped_lines) * text_h + (len(wrapped_lines) - 1) * line_gap
        panel_h = total_text_h + 2 * panel_padding
        canvas_h = img_h + panel_h + margin

        # ---------- canvas ----------
        canvas = Image.new("RGB", (img_w, canvas_h), (245, 245, 245))
        canvas.paste(image, (0, 0))

        draw = ImageDraw.Draw(canvas)

        # 底部信息面板
        panel_x0 = margin
        panel_y0 = img_h + margin // 2
        panel_x1 = img_w - margin
        panel_y1 = panel_y0 + panel_h

        draw.rounded_rectangle(
            (panel_x0, panel_y0, panel_x1, panel_y1),
            radius=12,
            fill=(255, 255, 255),
            outline=(210, 210, 210),
            width=1,
        )

        # ---------- draw text ----------
        y = panel_y0 + panel_padding
        for line in wrapped_lines:
            draw.text((panel_x0 + panel_padding, y), line, fill=(25, 25, 25), font=font)
            y += text_h + line_gap

        return canvas


    def save_step(
        self,
        episode_id: str,
        episode_index: int,
        step_index: int,
        rgb: Optional[np.ndarray],
        current_pose: List[float],
        predict_instr: str,
        pred_resp: Dict[str, Any],
    ) -> Optional[Path]:
        if not self._should_save(episode_index=episode_index, step_index=step_index):
            return None
        if rgb is None:
            return None

        safe_episode_id = _sanitize_episode_id(episode_id)
        episode_dir = self.base_dir / safe_episode_id
        episode_dir.mkdir(parents=True, exist_ok=True)

        act_ori = None
        if isinstance(pred_resp, dict):
            act_ori = pred_resp.get("action_ori")

        frame = self._compose_frame(
            rgb=rgb,
            episode_id=episode_id,
            step_index=step_index,
            current_pose=current_pose,
            predict_instr=predict_instr or "",
            act_ori=act_ori,
        )
        save_path = episode_dir / f"{int(step_index):06d}.png"
        frame.save(save_path)
        logger.info(f"[OpenVLA Eval] save step visualization: {save_path}")
        return save_path
