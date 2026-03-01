#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
从 AirVLN 训练集抽取少量测试样本：
1) 从 train.json 中抽取约 N 条轨迹（trajectory_id）
2) 从 train_rgb / train_depth 的 LMDB 中提取对应图像
3) 按如下结构保存到 test_data 目录

输出结构示例：
test_data/
  <traj_id>/
    <traj_id>.json
    1.png
    2.png
    ...
    depth_1.png
    depth_2.png
    ...

说明：
- 优先导出 RGB 为 1.png, 2.png...
- 若存在深度图，则保存为 depth_*.png（避免覆盖 RGB）
- 脚本尽量兼容多种 LMDB value 格式（原始图片字节 / msgpack / numpy 编码）
"""

from __future__ import annotations

import argparse
import base64
import json
import random
from io import BytesIO
from pathlib import Path
from typing import Iterable, List, Optional

import lmdb
import msgpack
import numpy as np
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="抽取 AirVLN 小规模测试数据")
    parser.add_argument(
        "--train-json",
        default=r"/home/Newdisk/wzq/airvln/DATA/data/aerialvln-s/train.json",
        help="train.json 路径",
    )
    parser.add_argument(
        "--rgb-lmdb",
        default=r"/home/Newdisk/wzq/airvln/DATA/img_features/collect/AirVLN-seq2seq/train_rgb",
        help="RGB LMDB 目录路径",
    )
    parser.add_argument(
        "--depth-lmdb",
        default=r"/home/Newdisk/wzq/airvln/DATA/img_features/collect/AirVLN-seq2seq/train_depth",
        help="Depth LMDB 目录路径",
    )
    parser.add_argument(
        "--output-dir",
        default=r"test_data",
        help="输出目录（默认当前目录下 test_data）",
    )
    parser.add_argument("--num-samples", type=int, default=10, help="抽取轨迹数量")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument(
        "--max-scan-keys",
        type=int,
        default=5000,
        help="无法精确命中 key 时，最多扫描的 key 数",
    )
    return parser.parse_args()


def open_lmdb(path: str) -> lmdb.Environment:
    return lmdb.open(path, readonly=True, lock=False, readahead=False, max_readers=1)


def is_image_bytes(data: bytes) -> bool:
    # PNG / JPEG / BMP / WEBP 头判断
    return (
        data.startswith(b"\x89PNG\r\n\x1a\n")
        or data.startswith(b"\xff\xd8\xff")
        or data.startswith(b"BM")
        or data.startswith(b"RIFF")
    )


def ndarray_from_msgpack_dict(obj: dict) -> Optional[np.ndarray]:
    # 兼容 msgpack-numpy 常见编码：{b'nd':..., b'type':..., b'shape':..., b'data':...}
    if not isinstance(obj, dict):
        return None
    key_nd = b"nd" if b"nd" in obj else "nd"
    key_type = b"type" if b"type" in obj else "type"
    key_shape = b"shape" if b"shape" in obj else "shape"
    key_data = b"data" if b"data" in obj else "data"

    if key_nd not in obj or key_type not in obj or key_shape not in obj or key_data not in obj:
        return None

    dtype_raw = obj[key_type]
    if isinstance(dtype_raw, (bytes, bytearray)):
        dtype_raw = dtype_raw.decode("utf-8", errors="ignore")
    dtype = np.dtype(dtype_raw)
    arr = np.frombuffer(obj[key_data], dtype=dtype)
    return arr.reshape(tuple(obj[key_shape]))


def normalize_to_uint8(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.dtype == np.uint8:
        return arr
    arr = arr.astype(np.float32, copy=False)
    v_min = float(np.min(arr)) if arr.size else 0.0
    v_max = float(np.max(arr)) if arr.size else 1.0
    if v_max <= v_min:
        return np.zeros(arr.shape, dtype=np.uint8)
    arr = (arr - v_min) / (v_max - v_min) * 255.0
    return np.clip(arr, 0, 255).astype(np.uint8)


def ndarray_to_images(arr: np.ndarray) -> List[Image.Image]:
    # 支持形状：
    # - (H, W), (H, W, C)
    # - (T, H, W), (T, H, W, C)
    images: List[Image.Image] = []
    arr = np.asarray(arr)
    if arr.ndim == 2:
        images.append(Image.fromarray(normalize_to_uint8(arr), mode="L"))
        return images
    if arr.ndim == 3:
        if arr.shape[-1] in (1, 3, 4):
            data = arr
            if data.shape[-1] == 1:
                data = data[..., 0]
                images.append(Image.fromarray(normalize_to_uint8(data), mode="L"))
            else:
                images.append(Image.fromarray(normalize_to_uint8(data)))
            return images
        # 认为是 (T, H, W)
        for i in range(arr.shape[0]):
            images.extend(ndarray_to_images(arr[i]))
        return images
    if arr.ndim == 4:
        # 认为是 (T, H, W, C)
        for i in range(arr.shape[0]):
            images.extend(ndarray_to_images(arr[i]))
        return images
    return images


def collect_images_from_obj(obj) -> List[Image.Image]:
    images: List[Image.Image] = []

    if obj is None:
        return images

    if isinstance(obj, (bytes, bytearray)):
        if is_image_bytes(obj):
            try:
                img = Image.open(BytesIO(bytes(obj))).convert("RGB")
                images.append(img)
            except Exception:
                pass
        return images

    if isinstance(obj, np.ndarray):
        return ndarray_to_images(obj)

    if isinstance(obj, dict):
        nd_arr = ndarray_from_msgpack_dict(obj)
        if nd_arr is not None:
            return ndarray_to_images(nd_arr)

        # 常见字段名优先尝试
        candidate_keys = [
            "image",
            "images",
            "rgb",
            "rgb_images",
            "frames",
            "depth",
            "depth_images",
        ]
        for k in candidate_keys:
            if k in obj:
                images.extend(collect_images_from_obj(obj[k]))

        # base64 图像字段兜底
        for _, v in obj.items():
            if isinstance(v, str):
                try:
                    raw = base64.b64decode(v, validate=True)
                    if is_image_bytes(raw):
                        images.append(Image.open(BytesIO(raw)).convert("RGB"))
                except Exception:
                    continue
            else:
                images.extend(collect_images_from_obj(v))
        return images

    if isinstance(obj, (list, tuple)):
        for it in obj:
            images.extend(collect_images_from_obj(it))
        return images

    return images


def decode_lmdb_value_to_images(value: bytes) -> List[Image.Image]:
    # 1) 直接是图片字节
    if is_image_bytes(value):
        try:
            return [Image.open(BytesIO(value)).convert("RGB")]
        except Exception:
            return []

    # 2) msgpack
    try:
        obj = msgpack.unpackb(value, raw=False)
        imgs = collect_images_from_obj(obj)
        if imgs:
            return imgs
    except Exception:
        pass

    # 3) json/base64 等
    try:
        obj = json.loads(value.decode("utf-8"))
        imgs = collect_images_from_obj(obj)
        if imgs:
            return imgs
    except Exception:
        pass

    return []


def find_possible_values(txn: lmdb.Transaction, traj_id: str, max_scan_keys: int) -> List[bytes]:
    values: List[bytes] = []
    traj_key = traj_id.encode("utf-8")

    # 先尝试精确命中
    v = txn.get(traj_key)
    if v is not None:
        values.append(v)

    # 再尝试前缀扫描（例如 traj_id_0001）
    cur = txn.cursor()
    if cur.set_range(traj_key):
        scanned = 0
        for k, vv in cur:
            scanned += 1
            if scanned > max_scan_keys:
                break
            ks = k.decode("utf-8", errors="ignore")
            if ks.startswith(traj_id):
                values.append(vv)
                continue
            # 已经越过前缀区间，提前停止
            if ks > traj_id and not ks.startswith(traj_id):
                break

    return values


def save_images(images: Iterable[Image.Image], out_dir: Path, prefix: str = "", start_index: int = 1) -> int:
    idx = start_index
    for img in images:
        name = f"{prefix}{idx}.png" if prefix else f"{idx}.png"
        img.save(out_dir / name)
        idx += 1
    return idx - start_index


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(args.train_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    episodes = data.get("episodes", [])
    if not episodes:
        raise RuntimeError("train.json 中未找到 episodes")

    # 按 trajectory_id 去重后抽样
    traj_to_episode = {}
    for ep in episodes:
        tid = ep.get("trajectory_id")
        if tid and tid not in traj_to_episode:
            traj_to_episode[tid] = ep

    all_traj_ids = list(traj_to_episode.keys())
    sample_n = min(args.num_samples, len(all_traj_ids))
    chosen_ids = random.sample(all_traj_ids, sample_n)

    env_rgb = open_lmdb(args.rgb_lmdb)
    env_depth = open_lmdb(args.depth_lmdb)

    success = 0
    for traj_id in chosen_ids:
        ep = traj_to_episode[traj_id]
        traj_dir = output_dir / traj_id
        traj_dir.mkdir(parents=True, exist_ok=True)

        # 保存轨迹 json
        with open(traj_dir / f"{traj_id}.json", "w", encoding="utf-8") as wf:
            json.dump(ep, wf, ensure_ascii=False, indent=2)

        rgb_saved = 0
        depth_saved = 0

        with env_rgb.begin() as txn:
            rgb_values = find_possible_values(txn, traj_id, args.max_scan_keys)
            for val in rgb_values:
                imgs = decode_lmdb_value_to_images(val)
                if imgs:
                    rgb_saved += save_images(imgs, traj_dir, prefix="", start_index=rgb_saved + 1)

        with env_depth.begin() as txn:
            depth_values = find_possible_values(txn, traj_id, args.max_scan_keys)
            for val in depth_values:
                imgs = decode_lmdb_value_to_images(val)
                if imgs:
                    depth_saved += save_images(imgs, traj_dir, prefix="depth_", start_index=depth_saved + 1)

        if rgb_saved > 0 or depth_saved > 0:
            success += 1
        print(f"[{traj_id}] 保存完成: RGB={rgb_saved}, Depth={depth_saved}")

    env_rgb.close()
    env_depth.close()

    print("=" * 60)
    print(f"总轨迹抽样数: {sample_n}")
    print(f"成功导出图像的轨迹数: {success}")
    print(f"输出目录: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
