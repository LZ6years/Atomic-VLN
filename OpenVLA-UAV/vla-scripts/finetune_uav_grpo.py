"""
finetune_uav_grpo.py

Standalone GRPO-style finetuning script for OpenVLA UAV training.
This file is independent and does not modify the original finetune script.
"""

import logging
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

import draccus
import torch
import torch.distributed as dist
import torch.nn.functional as F
import tqdm
from accelerate import PartialState
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor, BitsAndBytesConfig

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from prismatic.extern.hf.processing_prismatic import PrismaticProcessor
from prismatic.models.backbones.llm.prompting import PurePromptBuilder
from prismatic.util.data_utils import IGNORE_INDEX
from prismatic.vla.action_tokenizer import ActionTokenizer
from prismatic.vla.datasets.uav_dataset_grpo import GRPOUAVDataset

logger = logging.getLogger(__name__)
if not logger.handlers:
    _handler = logging.StreamHandler()
    _formatter = logging.Formatter(fmt="%(asctime)s %(levelname)s %(name)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    _handler.setFormatter(_formatter)
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)

os.environ["TOKENIZERS_PARALLELISM"] = "false"


class PaddedCollatorForGRPOActionPrediction:
    """Custom collator that keeps GRPO metadata fields."""

    def __init__(self, model_max_length: int, pad_token_id: int):
        self.model_max_length = model_max_length
        self.pad_token_id = pad_token_id

    def __call__(self, instances):
        from torch.nn.utils.rnn import pad_sequence

        input_ids = [i["input_ids"] for i in instances]
        labels = [i["labels"] for i in instances]
        pixel_values = [i["pixel_values"] for i in instances]
        target_direction = [i["target_direction"] for i in instances]
        goal_delta = [i["goal_delta"] for i in instances]
        instruction_text = [i["instruction_text"] for i in instances]

        input_ids = pad_sequence(input_ids, batch_first=True, padding_value=self.pad_token_id)
        labels = pad_sequence(labels, batch_first=True, padding_value=IGNORE_INDEX)
        input_ids, labels = input_ids[:, : self.model_max_length], labels[:, : self.model_max_length]
        attention_mask = input_ids.ne(self.pad_token_id)

        if isinstance(pixel_values[0], torch.Tensor):
            pixel_values = torch.stack(pixel_values)
        else:
            pixel_values = {k: torch.stack([pixel_values[idx][k] for idx in range(len(input_ids))]) for k in pixel_values[0]}

        return {
            "pixel_values": pixel_values,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "target_direction": torch.stack(target_direction),
            "goal_delta": torch.stack(goal_delta),
            "instruction_text": instruction_text,
        }


def update_model_norm_stats(model, dataset, dataset_key: str = "sim"):
    norm_stats_entry = {
        "action": {
            "mean": dataset.action_mean.tolist(),
            "std": dataset.action_std.tolist(),
            "min": dataset.action_min.tolist(),
            "max": dataset.action_max.tolist(),
            "q01": dataset.action_min.tolist(),
            "q99": dataset.action_max.tolist(),
        }
    }
    if not hasattr(model, "norm_stats") or model.norm_stats is None:
        model.norm_stats = {}
    model.norm_stats[dataset_key] = norm_stats_entry
    if hasattr(model, "config") and hasattr(model.config, "norm_stats"):
        if model.config.norm_stats is None:
            model.config.norm_stats = {}
        model.config.norm_stats[dataset_key] = norm_stats_entry


class GRPORewardScorer:
    """Reward scorer for direction, progress, and semantic consistency."""

    def __init__(self, w_direction: float, w_progress: float, w_semantic: float):
        self.w_direction = w_direction
        self.w_progress = w_progress
        self.w_semantic = w_semantic

    @staticmethod
    def _norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)

    @staticmethod
    def _cos(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return (GRPORewardScorer._norm(a) * GRPORewardScorer._norm(b)).sum(dim=-1)

    @staticmethod
    def _wrap_pi(x: torch.Tensor) -> torch.Tensor:
        return (x + torch.pi) % (2 * torch.pi) - torch.pi

    @staticmethod
    def _extract_angle_degree(text: str) -> float:
        m = re.search(r"(\d+(?:\.\d+)?)\s*degrees?", text)
        if m is None:
            m = re.search(r"(\d+(?:\.\d+)?)\s*degree", text)
        return float(m.group(1)) if m else 0.0

    @staticmethod
    def _instruction_target_direction(instruction: str, device: torch.device, dtype: torch.dtype):
        """
        Parse instruction into body-frame direction target.
        Returns:
            target: [x, y, z, yaw]
            mask: active dimensions constrained by instruction
        """
        text = instruction.lower()
        target = torch.zeros((4,), device=device, dtype=dtype)
        mask = torch.zeros((4,), device=device, dtype=torch.bool)

        has_left = "left" in text
        has_right = "right" in text
        has_front = any(k in text for k in ["front", "forward", "ahead", "straight"])
        has_back = any(k in text for k in ["back", "backward", "behind", "retreat", "away"])
        has_up = any(k in text for k in ["up", "ascend", "rise"])
        has_down = any(k in text for k in ["down", "descend", "lower", "land"])
        has_turn = any(k in text for k in ["turn", "rotate"])

        angle_deg = GRPORewardScorer._extract_angle_degree(text)
        angle = torch.tensor(angle_deg * torch.pi / 180.0, device=device, dtype=dtype)

        x_sign = 0.0
        y_sign = 0.0
        if has_front:
            x_sign = 1.0
        elif has_back:
            x_sign = -1.0
        if has_left:
            y_sign = 1.0
        elif has_right:
            y_sign = -1.0

        if x_sign != 0.0 and y_sign != 0.0:
            target[0] = x_sign * torch.cos(angle)
            target[1] = y_sign * torch.sin(angle)
            mask[0] = True
            mask[1] = True
        elif x_sign != 0.0:
            target[0] = x_sign
            mask[0] = True
        elif y_sign != 0.0:
            target[1] = y_sign
            mask[1] = True

        if (not bool(mask[0])) and any(
            k in text for k in ["approach", "move to", "navigate to", "go to", "travel to", "pass", "through", "progress past"]
        ):
            target[0] = 1.0
            mask[0] = True

        if has_up:
            target[2] = 1.0
            mask[2] = True
        elif has_down:
            target[2] = -1.0
            mask[2] = True

        if has_turn:
            if has_left:
                target[3] = 1.0
                mask[3] = True
            elif has_right:
                target[3] = -1.0
                mask[3] = True

        return target, mask

    def __call__(self, sampled_actions: torch.Tensor, target_direction: torch.Tensor, goal_delta: torch.Tensor, instructions):
        sampled_xyz = sampled_actions[..., :3]
        sampled_yaw = sampled_actions[..., 3]

        direction_reward = self._cos(sampled_xyz, target_direction.unsqueeze(0).expand_as(sampled_xyz))

        goal_xyz = goal_delta[:, :3]
        goal_yaw = goal_delta[:, 3]
        goal_cos = self._cos(sampled_xyz, goal_xyz.unsqueeze(0).expand_as(sampled_xyz))
        dist_before = goal_xyz.norm(dim=-1).clamp_min(1e-6)
        dist_after = (goal_xyz.unsqueeze(0) - sampled_xyz).norm(dim=-1)
        distance_improve = (dist_before.unsqueeze(0) - dist_after) / dist_before.unsqueeze(0)
        yaw_align = 1.0 - self._wrap_pi(goal_yaw.unsqueeze(0) - sampled_yaw).abs() / torch.pi
        progress_reward = 0.5 * goal_cos + 0.35 * distance_improve + 0.15 * yaw_align

        # Semantic consistency: next-step predicted direction aligned with instruction direction.
        k, bsz, _ = sampled_actions.shape
        semantic_reward = torch.zeros((k, bsz), device=sampled_actions.device, dtype=sampled_actions.dtype)
        for b in range(bsz):
            inst_target, inst_mask = self._instruction_target_direction(
                instructions[b], device=sampled_actions.device, dtype=sampled_actions.dtype
            )
            if not bool(inst_mask.any()):
                continue

            parts = []
            if bool(inst_mask[:3].any()):
                pred_xyz = sampled_actions[:, b, :3]
                tgt_xyz = inst_target[:3].unsqueeze(0).expand_as(pred_xyz)
                xyz_mask = inst_mask[:3].to(pred_xyz.dtype).unsqueeze(0)
                pred_xyz = pred_xyz * xyz_mask
                tgt_xyz = tgt_xyz * xyz_mask
                parts.append(self._cos(pred_xyz, tgt_xyz))

            if bool(inst_mask[3].item()):
                yaw_sign = inst_target[3]
                parts.append(torch.tanh(3.0 * yaw_sign * sampled_actions[:, b, 3]))

            if len(parts) == 1:
                semantic_reward[:, b] = parts[0]
            else:
                semantic_reward[:, b] = torch.stack(parts, dim=0).mean(dim=0)

        reward = self.w_direction * direction_reward + self.w_progress * progress_reward + self.w_semantic * semantic_reward
        return reward, direction_reward, progress_reward, semantic_reward


def _extract_action_logits_and_labels(logits, labels, patch_count, action_token_begin_idx):
    shifted_labels = labels[:, 1:]
    shifted_logits = logits[:, patch_count:-1, :]
    mask = shifted_labels > action_token_begin_idx
    counts = mask.sum(dim=1)
    min_count = int(counts.min().item()) if counts.numel() > 0 else 0
    if min_count <= 0:
        return None, None, None
    action_vocab_start = action_token_begin_idx + 1
    logits_list, labels_list = [], []
    for b in range(shifted_labels.size(0)):
        pos = torch.where(mask[b])[0][:min_count]
        logits_list.append(shifted_logits[b, pos, action_vocab_start:])
        labels_list.append(shifted_labels[b, pos])
    return torch.stack(logits_list), torch.stack(labels_list), action_vocab_start


def _decode_actions(action_tokenizer: ActionTokenizer, sampled_token_ids: torch.Tensor):
    k, bsz, adim = sampled_token_ids.shape
    decoded = action_tokenizer.decode_token_ids_to_actions(sampled_token_ids.detach().cpu().numpy().reshape(-1))
    return torch.tensor(decoded.reshape(k, bsz, adim), dtype=torch.float32, device=sampled_token_ids.device)


@dataclass
class FinetuneUAVGRPOConfig:
    vla_path: str = "openvla/openvla-7b"
    data_root_dir: Path = Path("datasets/your_dataset")
    run_root_dir: Path = Path("runs")
    adapter_tmp_dir: Path = Path("adapter-tmp")
    batch_size: int = 16
    max_steps: int = 200_000
    save_steps: int = 5000
    learning_rate: float = 5e-4
    grad_accumulation_steps: int = 1
    image_aug: bool = False
    save_latest_checkpoint_only: bool = True
    use_lora: bool = True
    lora_rank: int = 32
    lora_dropout: float = 0.0
    use_quantization: bool = False
    run_id_note: Optional[str] = None

    reward_lookahead_steps: int = 5
    grpo_num_action_samples: int = 4
    grpo_reward_weight_direction: float = 1.0
    grpo_reward_weight_progress: float = 1.0
    grpo_reward_weight_semantic: float = 1.0
    grpo_policy_weight: float = 1.0
    grpo_kl_weight: float = 0.02
    supervised_loss_weight: float = 0.2


@draccus.wrap()
def finetune_uav_grpo(cfg: FinetuneUAVGRPOConfig) -> None:
    assert torch.cuda.is_available(), "At least one GPU is required."
    distributed_state = PartialState()
    torch.cuda.set_device(device_id := distributed_state.local_process_index)
    torch.cuda.empty_cache()

    exp_id = (
        f"{cfg.vla_path.split('/')[-1]}+grpo+b{cfg.batch_size * cfg.grad_accumulation_steps}"
        f"+lr-{cfg.learning_rate}+k{cfg.grpo_num_action_samples}"
    )
    if cfg.use_lora:
        exp_id += f"+lora-r{cfg.lora_rank}+dropout-{cfg.lora_dropout}"
    if cfg.use_quantization:
        exp_id += "+q-4bit"
    if cfg.run_id_note is not None:
        exp_id += f"--{cfg.run_id_note}"

    run_dir = cfg.run_root_dir / exp_id
    adapter_dir = cfg.adapter_tmp_dir / exp_id
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(adapter_dir, exist_ok=True)

    AutoConfig.register("openvla", OpenVLAConfig)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)

    quantization_config = None
    if cfg.use_quantization:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"
        )

    processor = AutoProcessor.from_pretrained(cfg.vla_path, trust_remote_code=False)
    vla = AutoModelForVision2Seq.from_pretrained(
        cfg.vla_path,
        torch_dtype=torch.bfloat16,
        quantization_config=quantization_config,
        low_cpu_mem_usage=True,
        trust_remote_code=False,
    )
    if cfg.use_quantization:
        vla = prepare_model_for_kbit_training(vla)
    else:
        vla = vla.to(device_id)

    if cfg.use_lora:
        lora_config = LoraConfig(
            r=cfg.lora_rank,
            lora_alpha=min(cfg.lora_rank, 16),
            lora_dropout=cfg.lora_dropout,
            target_modules="all-linear",
            init_lora_weights="gaussian",
        )
        vla = get_peft_model(vla, lora_config)
        vla.print_trainable_parameters()

    ref_vla = AutoModelForVision2Seq.from_pretrained(
        cfg.vla_path,
        torch_dtype=torch.bfloat16,
        quantization_config=quantization_config,
        low_cpu_mem_usage=True,
        trust_remote_code=False,
    )
    if not cfg.use_quantization:
        ref_vla = ref_vla.to(device_id)
    ref_vla.eval()
    for p in ref_vla.parameters():
        p.requires_grad_(False)

    vla = DDP(vla, device_ids=[device_id], find_unused_parameters=True, gradient_as_bucket_view=True)
    optimizer = AdamW([p for p in vla.parameters() if p.requires_grad], lr=cfg.learning_rate)

    action_tokenizer = ActionTokenizer(processor.tokenizer)
    dataset = GRPOUAVDataset(
        data_path=cfg.data_root_dir,
        image_transform=processor.image_processor,
        tokenizer=processor.tokenizer,
        action_tokenizer=action_tokenizer,
        prompt_builder_fn=PurePromptBuilder,
        is_train=True,
        image_aug=cfg.image_aug,
        reward_lookahead_steps=cfg.reward_lookahead_steps,
    )
    update_model_norm_stats(vla.module, dataset, dataset_key="sim")
    update_model_norm_stats(ref_vla, dataset, dataset_key="sim")

    collator = PaddedCollatorForGRPOActionPrediction(
        model_max_length=processor.tokenizer.model_max_length,
        pad_token_id=processor.tokenizer.pad_token_id,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        collate_fn=collator,
        drop_last=True,
        num_workers=4,
    )

    scorer = GRPORewardScorer(
        w_direction=cfg.grpo_reward_weight_direction,
        w_progress=cfg.grpo_reward_weight_progress,
        w_semantic=cfg.grpo_reward_weight_semantic,
    )

    with tqdm.tqdm(total=cfg.max_steps, leave=False) as progress:
        vla.train()
        optimizer.zero_grad()
        for batch_idx, batch in enumerate(dataloader):
            input_ids = batch["input_ids"].to(device_id)
            attention_mask = batch["attention_mask"].to(device_id)
            pixel_values = batch["pixel_values"].to(torch.bfloat16).to(device_id)
            labels = batch["labels"].to(device_id)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = vla(input_ids=input_ids, attention_mask=attention_mask, pixel_values=pixel_values, labels=labels)
                ce_loss = output.loss

            patch_count = vla.module.vision_backbone.featurizer.patch_embed.num_patches
            action_logits, action_gt, action_vocab_start = _extract_action_logits_and_labels(
                output.logits, labels, patch_count, action_tokenizer.action_token_begin_idx
            )
            if action_logits is None:
                total_loss = ce_loss
                pg_loss = torch.tensor(0.0, device=device_id)
                kl_loss = torch.tensor(0.0, device=device_id)
                reward_mean = torch.tensor(0.0, device=device_id)
                direction_mean = torch.tensor(0.0, device=device_id)
                progress_mean = torch.tensor(0.0, device=device_id)
                semantic_mean = torch.tensor(0.0, device=device_id)
            else:
                action_log_probs = torch.log_softmax(action_logits, dim=-1)
                probs = torch.softmax(action_logits, dim=-1).reshape(-1, action_logits.size(-1))
                sampled_local_ids = []
                with torch.no_grad():
                    for _ in range(cfg.grpo_num_action_samples):
                        sampled_local_ids.append(torch.multinomial(probs, 1).view(action_logits.size(0), -1))
                    sampled_local_ids = torch.stack(sampled_local_ids, dim=0)
                    sampled_global_ids = sampled_local_ids + action_vocab_start
                    sampled_actions = _decode_actions(action_tokenizer, sampled_global_ids)
                    reward, r_dir, r_prog, r_sem = scorer(
                        sampled_actions,
                        batch["target_direction"].to(device_id),
                        batch["goal_delta"].to(device_id),
                        batch["instruction_text"],
                    )
                    reward_adv = (reward - reward.mean(dim=0, keepdim=True)) / (reward.std(dim=0, keepdim=True) + 1e-6)

                selected_log_probs = action_log_probs.unsqueeze(0).expand(
                    cfg.grpo_num_action_samples, -1, -1, -1
                ).gather(-1, sampled_local_ids.unsqueeze(-1)).squeeze(-1)
                pg_loss = -(reward_adv.detach() * selected_log_probs.sum(dim=-1)).mean()

                with torch.no_grad():
                    ref_out = ref_vla(input_ids=input_ids, attention_mask=attention_mask, pixel_values=pixel_values, labels=None)
                ref_action_logits, _, _ = _extract_action_logits_and_labels(
                    ref_out.logits, labels, patch_count, action_tokenizer.action_token_begin_idx
                )
                if ref_action_logits is None:
                    kl_loss = torch.tensor(0.0, device=device_id)
                else:
                    ref_log_probs = torch.log_softmax(ref_action_logits, dim=-1)
                    kl_loss = (action_log_probs.exp() * (action_log_probs - ref_log_probs)).sum(dim=-1).mean()

                total_loss = (
                    cfg.supervised_loss_weight * ce_loss
                    + cfg.grpo_policy_weight * pg_loss
                    + cfg.grpo_kl_weight * kl_loss
                )
                reward_mean = reward.mean()
                direction_mean = r_dir.mean()
                progress_mean = r_prog.mean()
                semantic_mean = r_sem.mean()

            with torch.no_grad():
                if action_logits is not None:
                    pred_ids = action_vocab_start + action_logits.argmax(dim=-1)
                    action_acc = (pred_ids == action_gt).float().mean()
                    pred_np = action_tokenizer.decode_token_ids_to_actions(pred_ids.detach().cpu().numpy().reshape(-1))
                    gt_np = action_tokenizer.decode_token_ids_to_actions(action_gt.detach().cpu().numpy().reshape(-1))
                    action_l1 = F.l1_loss(torch.tensor(pred_np), torch.tensor(gt_np))
                else:
                    action_acc = torch.tensor(0.0, device=device_id)
                    action_l1 = torch.tensor(0.0, device=device_id)

            (total_loss / cfg.grad_accumulation_steps).backward()

            gradient_step_idx = batch_idx // cfg.grad_accumulation_steps
            if distributed_state.is_main_process and gradient_step_idx % 10 == 0:
                logger.info(
                    "[METRIC] step=%d | total=%.6f | ce=%.6f | pg=%.6f | kl=%.6f | acc=%.6f | l1=%.6f | R=%.6f | "
                    "R_dir=%.6f | R_prog=%.6f | R_sem=%.6f",
                    gradient_step_idx,
                    total_loss.item(),
                    ce_loss.item(),
                    pg_loss.item(),
                    kl_loss.item(),
                    action_acc.item(),
                    action_l1.item(),
                    reward_mean.item(),
                    direction_mean.item(),
                    progress_mean.item(),
                    semantic_mean.item(),
                )

            if (batch_idx + 1) % cfg.grad_accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
                progress.update()

            if gradient_step_idx > 0 and gradient_step_idx % cfg.save_steps == 0:
                if distributed_state.is_main_process:
                    save_dir = adapter_dir if cfg.use_lora else run_dir
                    update_model_norm_stats(vla.module, dataset, dataset_key="sim")
                    processor.save_pretrained(run_dir)
                    vla.module.save_pretrained(save_dir)

                    if cfg.use_lora:
                        base_vla = AutoModelForVision2Seq.from_pretrained(
                            cfg.vla_path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True
                        )
                        merged_vla = PeftModel.from_pretrained(base_vla, adapter_dir).merge_and_unload()
                        update_model_norm_stats(merged_vla, dataset, dataset_key="sim")
                        if cfg.save_latest_checkpoint_only:
                            merged_vla.save_pretrained(run_dir)
                        else:
                            checkpoint_dir = Path(str(run_dir) + f"--{gradient_step_idx}_chkpt")
                            os.makedirs(checkpoint_dir, exist_ok=True)
                            processor.save_pretrained(checkpoint_dir)
                            merged_vla.save_pretrained(checkpoint_dir)
                dist.barrier()

            if gradient_step_idx == cfg.max_steps:
                break

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    finetune_uav_grpo()
