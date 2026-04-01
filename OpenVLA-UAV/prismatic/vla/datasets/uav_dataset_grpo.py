"""
uav_dataset_grpo.py

GRPO-oriented UAV dataset with additional reward metadata per frame.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image

from prismatic.vla.datasets.uav_dataset import IGNORE_INDEX, SimpleVLADataset

logger = logging.getLogger(__name__)


class GRPOUAVDataset(SimpleVLADataset):
    """
    Extends SimpleVLADataset by adding reward metadata:
    - target_direction: local xyz direction towards a multi-step future pose.
    - goal_delta: local [dx, dy, dz, dyaw] from current frame to final frame.
    - instruction_text: original instruction string.
    """

    def __init__(self, *args, reward_lookahead_steps: int = 5, **kwargs):
        self.reward_lookahead_steps = max(1, int(reward_lookahead_steps))
        super().__init__(*args, **kwargs)

        # Rebuild samples with GRPO metadata without touching parent implementation.
        grpo_samples = []
        for episode in self.episodes:
            for frame_idx in range(len(episode["image_paths"])):
                grpo_samples.append(
                    {
                        "image_path": episode["image_paths"][frame_idx],
                        "action": episode["actions"][frame_idx],
                        "proprio": episode["proprio"][frame_idx],
                        "instruction": episode["instruction"],
                        "target_direction": episode["target_directions"][frame_idx],
                        "goal_delta": episode["goal_deltas"][frame_idx],
                    }
                )
                if frame_idx == len(episode["image_paths"]) - 1 or frame_idx == 0:
                    for _ in range(self.last_frame_repeat_count):
                        grpo_samples.append(
                            {
                                "image_path": episode["image_paths"][frame_idx],
                                "action": episode["actions"][frame_idx],
                                "proprio": episode["proprio"][frame_idx],
                                "instruction": episode["instruction"],
                                "target_direction": episode["target_directions"][frame_idx],
                                "goal_delta": episode["goal_deltas"][frame_idx],
                            }
                        )
        self.samples = grpo_samples
        np.random.shuffle(self.samples)

    def _process_episode(self, episode_data: Dict, episode_dir: Path) -> Optional[Dict]:
        try:
            image_files = sorted(list(episode_dir.glob("*.[jp][pn][g]")))
            if not image_files:
                return None

            trajectory_raw = np.array(episode_data["raw_logs"])
            trajectory = np.array(episode_data["preprocessed_logs"])

            trajectory_raw = trajectory_raw[:, [0, 1, 2, 4]]
            trajectory = trajectory[:, [0, 1, 2, 4]]
            proprio = trajectory
            trajectory_raw[:, 3] = np.deg2rad(trajectory_raw[:, 3])

            actions = np.zeros_like(trajectory)
            target_directions = np.zeros((len(trajectory), 3), dtype=np.float32)
            goal_deltas = np.zeros((len(trajectory), 4), dtype=np.float32)
            final_pose = trajectory_raw[-1]

            for i in range(len(trajectory) - 1):
                current_pose = trajectory_raw[i]
                next_pose = trajectory_raw[i + 1]
                actions[i] = self._transform_to_local_frame(current_pose, next_pose)

                future_idx = min(i + self.reward_lookahead_steps, len(trajectory) - 1)
                future_pose = trajectory_raw[future_idx]
                future_delta = self._transform_to_local_frame(current_pose, future_pose)
                target_directions[i] = future_delta[:3]
                goal_deltas[i] = self._transform_to_local_frame(current_pose, final_pose)

            actions[-1] = np.zeros(4)
            target_directions[-1] = np.zeros(3)
            goal_deltas[-1] = np.zeros(4)

            if actions.shape[0] == 0:
                return None

            return {
                "image_paths": image_files,
                "actions": actions,
                "proprio": proprio,
                "instruction": episode_data.get("instruction", "default instruction"),
                "target_directions": target_directions,
                "goal_deltas": goal_deltas,
            }
        except Exception as e:
            logger.warning(f"Failed to process episode: {str(e)}")
            return None

    def __iter__(self):
        indices = np.random.permutation(len(self.samples))
        for idx in indices:
            sample = self.samples[idx]
            image = Image.open(sample["image_path"]).convert("RGB")
            out = self.image_transform(image)
            pixel_values = torch.from_numpy(out["pixel_values"][0])

            action = self._normalize_action(sample["action"])
            proprio = ",".join([str(round(x, 1)) for x in sample["proprio"]])
            prompt_builder = self.prompt_builder_fn("openvla")
            conversation = [
                {"from": "human", "value": f"Current State: {proprio}, What action should the uav take to {sample['instruction']}?"},
                {"from": "gpt", "value": self.action_tokenizer(action)},
            ]
            for turn in conversation:
                prompt_builder.add_turn(turn["from"], turn["value"])

            input_ids = self.tokenizer(prompt_builder.get_prompt(), add_special_tokens=True).input_ids
            labels = list(input_ids)
            input_ids = torch.tensor(input_ids)
            labels = torch.tensor(labels)
            attention_mask = torch.ones_like(input_ids)
            labels[: -(len(action) + 1)] = IGNORE_INDEX

            yield {
                "pixel_values": pixel_values,
                "input_ids": input_ids,
                "labels": labels,
                "attention_mask": attention_mask,
                "dataset_name": "uav",
                "target_direction": torch.tensor(sample["target_direction"], dtype=torch.float32),
                "goal_delta": torch.tensor(sample["goal_delta"], dtype=torch.float32),
                "instruction_text": sample["instruction"],
            }
