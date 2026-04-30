说明：
这个文档配合 `analyze_uav_bins.py` 和 `inspect_model_inputs.py` 使用，目的是帮助你回答两个问题：
1. `train-data` 和 `sim-train-data` 在动作分布、bin 分布、尺度和任务类型上差多少。
2. 你当前服务中的模型，在这两类数据上对语言与 state 的敏感度是否一致。

# 1. 先看数据本身差异

## 1.1 运行 real 数据统计

```bash
python OpenVLA-UAV/tool/analysis/analyze_uav_bins.py --dataset-name train
python OpenVLA-UAV/tool/analysis/analyze_uav_bins.py --dataset-name train --drop-last-zero
```

输出固定写到：

- `OpenVLA-UAV/outputs/analysis/action_bins/train/<timestamp>/`
- `OpenVLA-UAV/outputs/analysis/action_bins/train/latest/`

## 1.2 运行 sim 数据统计

```bash
python OpenVLA-UAV/tool/analysis/analyze_uav_bins.py --dataset-name sim
python OpenVLA-UAV/tool/analysis/analyze_uav_bins.py --dataset-name sim --drop-last-zero
```

输出固定写到：

- `OpenVLA-UAV/outputs/analysis/action_bins/sim/<timestamp>/`
- `OpenVLA-UAV/outputs/analysis/action_bins/sim/latest/`

## 1.3 重点看什么

每次运行后，重点看这 4 个文件：

- `summary.json`
- `raw_action_histograms.png`
- `bin_histograms.png`
- `bin_heatmap.png`

建议重点比较：

1. `x / y / z / yaw` 的 `raw_mean` 和 `raw_std`
2. 每一维的 `top_bins`
3. real 与 sim 哪些维度更集中，哪些维度更分散
4. 加上 `--drop-last-zero` 后结论是否明显变化

建议你最后写成这种句子：

- `train-data` 的 `z` 维动作更集中在中心 bin，说明高度变化较弱。
- `sim-train-data` 的 `yaw` 分布更分散，说明仿真里的转向动作更丰富。
- 去掉最后零动作后，`train-data` 仍然中心 bin 占优，说明偏置不是只由结尾样本造成的。

# 2. 再看模型对 instruction/state 的敏感度

## 2.1 测试前提

先确保你的推理服务已经启动，例如：

```bash
python OpenVLA-UAV/vla-scripts/openvla_act.py
```

默认脚本会请求：

- `http://127.0.0.1:5007/predict`

如果服务地址不同，运行测试时用 `--server-url` 覆盖。

## 2.2 推荐样本类别

先在 `train-data` 和 `sim-train-data` 中各找 3 类代表性任务：

1. 朝向/转向类
- 例如 `Turn to the direction ...`

2. 接近/远离类
- 例如 `Approach ...` / `Back off ...`

3. 左右侧/穿过类
- 例如 `from the left side` / `from the right side`

每一类建议至少找：

- 1 个 `train-data` 样本
- 1 个 `sim-train-data` 样本

总共先做 6 个样本即可。

## 2.3 baseline 测试命令

real 数据样本：

```bash
python OpenVLA-UAV/tool/analysis/inspect_model_inputs.py \
  --data-root dataset/train-data \
  --episode-id 2025-04-11_14-46-55 \
  --frame-idx 0
```

sim 数据样本：

```bash
python OpenVLA-UAV/tool/analysis/inspect_model_inputs.py \
  --data-root dataset/sim-train-data \
  --episode-id 2025-05-01_15-42-30 \
  --frame-idx 0
```

输出固定写到：

- `OpenVLA-UAV/outputs/analysis/input_inspection/<timestamp>/`
- `OpenVLA-UAV/outputs/analysis/input_inspection/latest/`

## 2.4 改 instruction，不改 state

### 同义改写

```bash
python OpenVLA-UAV/tool/analysis/inspect_model_inputs.py \
  --data-root dataset/train-data \
  --episode-id 2025-04-11_14-46-55 \
  --frame-idx 0 \
  --compare-instruction "Move toward the bicycle on the left side"
```

### 相反语义改写

```bash
python OpenVLA-UAV/tool/analysis/inspect_model_inputs.py \
  --data-root dataset/train-data \
  --episode-id 2025-04-11_14-46-55 \
  --frame-idx 0 \
  --compare-instruction "Move away from the bicycle on the right side"
```

如果你想测试 `instruction_unified`，可以加：

```bash
--instruction-field instruction_unified
```

## 2.5 改 state，不改 instruction

### 置零 state

```bash
python OpenVLA-UAV/tool/analysis/inspect_model_inputs.py \
  --data-root dataset/train-data \
  --episode-id 2025-04-11_14-46-55 \
  --frame-idx 0 \
  --compare-state "0,0,0,0"
```

### 做小幅 state 偏移

只改 yaw：

```bash
python OpenVLA-UAV/tool/analysis/inspect_model_inputs.py \
  --data-root dataset/train-data \
  --episode-id 2025-04-11_14-46-55 \
  --frame-idx 0 \
  --compare-state-offset "0,0,0,30"
```

只改 x：

```bash
python OpenVLA-UAV/tool/analysis/inspect_model_inputs.py \
  --data-root dataset/train-data \
  --episode-id 2025-04-11_14-46-55 \
  --frame-idx 0 \
  --compare-state-offset "1.0,0,0,0"
```

只改 y：

```bash
python OpenVLA-UAV/tool/analysis/inspect_model_inputs.py \
  --data-root dataset/train-data \
  --episode-id 2025-04-11_14-46-55 \
  --frame-idx 0 \
  --compare-state-offset "0,-1.0,0,0"
```

# 3. 如何解读输出

`inspect_model_inputs.py` 每次运行后，重点看：

- `summary.txt`
- `response.json`
- `diff.json`

关注的是 compare 相对 baseline 的 `action_tokens` 变化：

1. 改 instruction 后几乎不变
- 说明语言影响弱

2. 改 instruction 为相反语义后明显变化
- 说明语言是有效输入

3. 改 state 一点点就明显变化
- 说明状态主导

4. `state_zero` 后还几乎不变
- 说明模型可能在输出默认动作模板

# 4. 建议的最小执行集

建议第一轮先跑：

1. 数据分布分析
- `train-data`：原始 + `drop-last-zero`
- `sim-train-data`：原始 + `drop-last-zero`

2. 模型输入敏感度
- `train-data`：3 个样本 × 5 次推理
- `sim-train-data`：3 个样本 × 5 次推理

每个样本 5 次推理建议是：

1. baseline
2. 同义 instruction
3. 相反语义 instruction
4. `state_zero`
5. 单维小幅 state 偏移

这样你最后就能回答：

- real 和 sim 的动作分布差异主要在哪些维度
- 模型在 real 上更听语言还是更听 state
- 模型在 sim 上更听语言还是更听 state
- 两边的主导输入是否一致
