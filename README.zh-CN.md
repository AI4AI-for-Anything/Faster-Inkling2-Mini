# Faster-Inkling2-Mini

[English](README.md) | [简体中文](README.zh-CN.md) | [技术博客](https://ai4ai-for-anything.github.io/blog/Inkling2-Mini/?lang=zh)

**AI agent 优化的 Thinking Machines Lab Inkling-2-Mini 多模态微调（SFT）：4×B200 上较打包 BF16 基线提速 4.91×（较官方 NeMo Automodel PR #4914 全开调优版本提速 2.36×）。**

![Faster-Inkling2-Mini：4×B200 单步耗时构成与各类操作降幅](docs/performance-views/01-benchmark-zh.svg)

| 实现方案（4×B200 · OV data · GBS=256） | 有效吞吐 (tok/s) ↑ | 单步耗时 (s) ↓ | 相对打包 BF16 倍率 ↑ | 峰值显存 (余量) |
|---|---:|---:|---:|---:|
| 官方 PR #4914 默认配置（未做序列打包 · `attn=flex` · GBS=64） | 1,293 | 20.87\* | 0.09× | 89.7G (78.2G) |
| 打包后 BF16 默认基线（99.7% THD · `triton` · `lbs=8, GA=8`） | 14,662 | 71.31 | 1.00× | 123.5G (41.3G) |
| 官方 PR #4914 全开调优 + 最小打包（BF16） | 30,473 | 34.31 | 2.08× | 114.7G (50.4G) |
| 本文算子 + NVFP4 + FSDP2 分层常驻（未开 EPLB） | 64,396 | 16.24 | 4.39× | 133.7G (28.7G) |
| *对照：零 TE / 零 HybridEP 纯原生 B200 MXFP8 备选路径* | *64,400* | *16.24* | *4.39×* | *—* |
| + Loop-Aware EPLB v1（`+0` 副本 · 零显存一对一位置重排） | 69,977 | 14.94 | 4.77× | 132.6G (28.5G) |
| **+ Loop-Aware EPLB v2（`+32` 副本 + 10 次 MoE 缓存 · 长跑推荐）** | **71,494** | **14.63** | **4.88×** | **156.5G (6.8G)** |
| **+ Loop-Aware EPLB v2（`+48` 副本 + 4 次 MoE 缓存 · 4 卡峰值）** | **71,984** | **14.53** | **4.91×** | **159.4G (0.13G)** |
| *对照实验：4 卡均匀路由（将真实路由替换为均匀分配）* | *78,837* | *13.26* | *5.38×* | *132.1G (33.2G)* |

\* 第 1 行采用官方未打包原版配方（`lbs=4, GA=4, GBS=64`，89.7% 为 Padding，单步仅约 2.7 万有效 token）。其余各行统一在相同 8 域 `LLaVA-OneVision-1.5` 采样数据（OV data）和官方权重上打包至 99.7% THD（`GBS=256`，每步 104.8 万总槽位 / 约 104.5 万真实有效 token），全程沿用 AutoModel 默认 `FusedAdamW`。

## 快速开始

先按 [docs/training.md](docs/training.md) 准备好依赖环境与数据。全部优化通过 YAML 配方与 `INKLING2_*` 环境变量开关叠加在 NeMo Automodel PR #4914 上。

### 1. 生成 Loop-Aware EPLB 静态放置计划（一次性，约 1 分钟）

```bash
torchrun --nproc_per_node=4 scripts/calibrate_eplb.py \
  --config configs/inkling2/inkling2_mini_sft_4gpu_nvfp4.yaml \
  --dataset-path /path/to/llava_ov15_arrow \
  --output-dir ./eplb_plans \
  --extra-slots 0,32,48 \
  --steps 4
```

### 2. 启动 4×B200 微调

```bash
export MODEL_PATH=thinkingmachines/Inkling-2-Mini   # 或本地权重路径
export DATASET_PATH=/path/to/llava_ov15_arrow
export INKLING2_EPLB_PLAN=./eplb_plans/ov_ep4_v2_r32.json

# 4×B200 长跑推荐配置（71,494 tok/s，剩余 6.8 GiB 显存余量）
bash scripts/train_inkling2_sft.sh

# 4×B200 峰值吞吐配置（71,984 tok/s）
PROFILE=4gpu_eplb_v2_r48 INKLING2_EPLB_PLAN=./eplb_plans/ov_ep4_v2_r48.json \
  bash scripts/train_inkling2_sft.sh

# 4×B200 零外部库（无 TE / 无 HybridEP）纯 PyTorch + B200 MXFP8 备选路径（64,400 tok/s）
PROFILE=4gpu_mxfp8_native bash scripts/train_inkling2_sft.sh
```

设置 `REFERENCE=1` 会清空全部优化开关，回到打包后 BF16 默认基线。完整环境变量开关表与实测软件版本见 [docs/training.md](docs/training.md)。

## 主要改动

- **动态分辨率 Vision Encoder 与无 Padding 打包（`vision.py`, `collate_fns.py`, `datasets.py`）：** 在视觉编码器与语言主干两侧均改为一维 `THD` 变长拼接（`cu_seqlens`）并走原生 Varlen 注意力；2D RoPE 一次性算好复用 23 层（大图微基准 `330.9 → 169.1 ms`，OV 整步仅占 `0.10 秒`）。
- **Attention Residual 与 ShortConv 内核融合（`cuda_kernels.py`, `cuda_ops.py`, `triton_convolution.py`）：**
  - 手写单趟 CUDA 融合核处理 `AttnRes` 变长历史残差块混合、混合精度 `RMSNorm` 与层尾块封存；
  - 手写跨步滑窗 `ShortConv`（`w = 4`）Triton 核：按步长 `8600` 原位读取 `K / V` 省掉 `.contiguous()` 拷贝，并把最近三个输入留在片上寄存器复用（较 Eager 快 `4.3×`，较通用 Triton 核快 `2.0×`）。
- **Relative Positional Embedding 与 Hybrid SWA 自定义分块核（`gluon_attention.py`, `triton_attention.py`, `attention.py`）：**
  - 去掉核外展开的 `3.0–6.0 GiB` 大偏置表，前向只存 `48.0 MiB` 的 16 维特征 `r` 与 `32 KiB` 表 `T_rel`，前反向片上按块重算偏置（**单卡峰值显存净降 `16.3 GiB`**）；
  - 用面向 B200 的 Triton Gluon 接口重写前反向分块核，写回 HBM 前顺手片上乘完 `Gated Attention` 的 `sigmoid(gate)`（省每微批 `36.0 GiB` 读写），并按 `IS_LOCAL` 编译期拆分 Local / Global 两套循环路径（Local 核再快 `1.40–1.53×`）；
  - 将受末尾 24 维动态 `Sink` 影响未对齐的 `8600 / 6552` 入口投影补零对齐至 `8640 / 6560` 解锁 NVFP4/MXFP8，并合并前置 `L2Clip` 与 `ValueNorm`。
- **3-Pass Loop 权重量化缓存与三路门控融合（`experts.py`, `cuda_kernels.py`, `triton_message_controller.py`）：**
  - 基于 `tensor._version` 做步内 NVFP4 专家权重量化缓存，将重复量化从最多 `36 次` 压到 `1 次`（`-97%`，省约 `0.55 秒/步`）；
  - 将 Q/K/V 三路 `MessageController` 门控与 `RMSNorm` 融合为 288 线程单 CUDA 核（反向提速 `17%`）。叠加 §3 融合后，未融合小算子耗时从 **`36.10 秒` 降至 `2.46 秒/步`（`-93.2%`）**。
- **128-Expert MoE 与 Loop-Aware EPLB（`eplb.py`, `experts.py`, `sm100_mxfp8.py`, `sm100_router.py`, `fused_a2a.py`）：**
  - 切入 B200 原生 TE NVFP4 Grouped GEMM、片上融合 `Capped SwiGLU` 与重算路由复用，纯矩阵乘耗时从 `7.50 秒` 降至 `2.95 秒`（含动态量化 `4.02 秒/步`）；同时提供零外部依赖的 824 行手写纯 PyTorch B200 MXFP8 备选路径（`64,400 tok/s`）。
  - 合算中段 12 层 3 轮循环的路由负载，以 24 个物理层为单位落地 **Loop-Aware EPLB**：v1（`+0` 副本）将 4 卡平均不均度从 `1.359×` 压平到 `1.021×`，通信从 `4.08` 降至 `2.84 秒/步`；v2（`+32 / +48` 热点副本 + 本地优先路由）将本地命中率从 `25.0%` 提到 `63.3%`，通信进一步降至 `2.22 秒/步`（较基线 `-76.4%`）。
- **201K Chunked CE、FSDP2 分层常驻与 Python GC（`loss.py`, `parallelization.py`, `model.py`, `finetune.py`）：**
  - `Chunked CE` 逐块及时释放临时 logits（再省 `1.8 GiB`），词表头切回 BF16 Tensor Core 并融合 `30·tanh(z/30)` 与交叉熵（输出头提速 `25%`）；
  - 合并 120 多个零散 FP32 小参数岛并令轻量 Dense/FP32 层常驻显存（`reshard_after_forward=False`），FSDP2 通信从 `1.98` 降至 `0.23 秒/步`（`-88.4%`）；
  - 将 `ResidualState` 注册为 PyTree 并将同步 `Python GC` 调整为每 100 步全卡对齐一次，消除约 `1.1 秒` 的周期停顿。

![Loop-Aware EPLB 负载分布与显存分配性价比](docs/performance-views/02-eplb-memory-zh.svg)

## 验证与局限性

- **短程 Loss 对齐**：所有 4 卡演进阶段均在相同 8 域 OV data 批次上做了短程（5 步）Loss 对照，各 EPLB/NVFP4 配置 Step 5 Loss 落在 `0.802–0.814`，EPLB v1 与无 EPLB 差 `0.0001`。
- **集群与模型规模有限**：全部实验仅在单节点 4×B200 和 Mini 尺寸模型上完成，尚未触及多机跨节点 RDMA 网络下的分层 All-to-All 拓扑路由、长流水线并行（PP）气泡以及大规模容错训练。
- **未触碰优化器与算法协同**：为了严格控制变量、保证每一步系统优化都不改变收敛轨迹，全程沿用 AutoModel 默认 `FusedAdamW`（纯系统改写严守小数点后 4 位 Loss 对齐，如 EPLB v1 与无 EPLB 仅差 `0.0001`，NVFP4 亦保持同批次收敛轨迹），未探索 Muon、低精度优化器状态或带辅助均衡损失的联合训练，也暂不对低精度长期收敛性下结论。
- **仍有未竟的工程空间**：HybridEP 跨卡通信与注意力/独立支路计算的跨流重叠（Overlap）、长训路由漂移下的在线自适应副本迁移，以及针对窄矩阵的持久化（Persistent）Grouped GEMM 调度都仍有进一步优化空间。

## 更多 AI4AI-for-Anything 项目

[Faster-R3](https://github.com/AI4AI-for-Anything/Faster-R3) · [Faster-BAGEL](https://github.com/AI4AI-for-Anything/Faster-BAGEL) · [Faster-YOCO](https://github.com/AI4AI-for-Anything/Faster-YOCO) · [Faster-JiT](https://github.com/AI4AI-for-Anything/Faster-JiT) · [Faster-RAE](https://github.com/AI4AI-for-Anything/Faster-RAE) · [Faster-LLaVA](https://github.com/AI4AI-for-Anything/Faster-LLaVA) · [Faster-DMD](https://github.com/AI4AI-for-Anything/Faster-DMD) · [Faster-SelfForcing](https://github.com/AI4AI-for-Anything/Faster-SelfForcing)

## 上游 NeMo Automodel 文档

基于 [NVIDIA-NeMo/Automodel](https://github.com/NVIDIA-NeMo/Automodel) PR #4914（`5192b5a`）以及 Thinking Machines Lab 开源的 `thinkingmachines/Inkling-2-Mini` 架构与权重，采用 [Apache 2.0 协议](LICENSE)。`upstream` 分支保留了未改动的 PR #4914 基准代码，原始上游 README 保存在 [README.upstream.md](README.upstream.md)。
