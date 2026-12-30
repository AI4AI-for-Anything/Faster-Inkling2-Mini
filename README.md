# Faster-Inkling2-Mini

[English](README.md) | [简体中文](README.zh-CN.md) | [Blog](https://ai4ai-for-anything.github.io/blog/Inkling2-Mini/)

**4.91× faster Thinking Machines Lab Inkling-2-Mini multimodal SFT on 4×B200 GPUs (2.36× faster than tuned NeMo Automodel PR #4914), optimized by AI agents.**

![Faster-Inkling2-Mini: 4x B200 step time breakdown and savings](docs/performance-views/01-benchmark.svg)

| Implementation (4×B200 · OV data · GBS=256) | Effective Throughput (tok/s) ↑ | Step Time (s) ↓ | Speedup vs Packed BF16 ↑ | Peak VRAM (Headroom) |
|---|---:|---:|---:|---:|
| Official PR #4914 default (unpacked · `attn=flex` · GBS=64) | 1,293 | 20.87\* | 0.09× | 89.7G (78.2G) |
| Packed BF16 baseline (99.7% THD · `triton` · `lbs=8, GA=8`) | 14,662 | 71.31 | 1.00× | 123.5G (41.3G) |
| Official PR #4914 full tuned + minimal packing (BF16) | 30,473 | 34.31 | 2.08× | 114.7G (50.4G) |
| Faster-Inkling2-Mini kernels + NVFP4 + FSDP2 (no EPLB) | 64,396 | 16.24 | 4.39× | 133.7G (28.7G) |
| *Zero-TE / Zero-HybridEP native B200 MXFP8 fallback* | *64,400* | *16.24* | *4.39×* | *—* |
| + Loop-Aware EPLB v1 (`+0` replicas, zero extra VRAM) | 69,977 | 14.94 | 4.77× | 132.6G (28.5G) |
| **+ Loop-Aware EPLB v2 (`+32` replicas + 10-visit cache · recommended)** | **71,494** | **14.63** | **4.88×** | **156.5G (6.8G)** |
| **+ Loop-Aware EPLB v2 (`+48` replicas + 4-visit cache · 4-GPU peak)** | **71,984** | **14.53** | **4.91×** | **159.4G (0.13G)** |
| *Uniform-routing control (real routing replaced with uniform)* | *78,837* | *13.26* | *5.38×* | *132.1G (33.2G)* |

\* Row 1 uses the default unpacked recipe (`lbs=4, GA=4, GBS=64`, ~27k effective tokens/step, 89.7% padding). All other rows pack to 99.7% THD (`GBS=256`, 1,048,576 total slots / ~1,045k effective tokens per step) on the same 8-domain `LLaVA-OneVision-1.5` sampled dataset (OV data) and official `thinkingmachines/Inkling-2-Mini` weights with AutoModel's default `FusedAdamW`.

## Quick Start

Prepare the [environment and dataset](docs/training.md). All optimizations are controlled via YAML recipes and `INKLING2_*` environment switches on top of NeMo Automodel PR #4914.

### 1. Calibrate Loop-Aware EPLB plans (one-time, ~1 min)

```bash
torchrun --nproc_per_node=4 scripts/calibrate_eplb.py \
  --config configs/inkling2/inkling2_mini_sft_4gpu_nvfp4.yaml \
  --dataset-path /path/to/llava_ov15_arrow \
  --output-dir ./eplb_plans \
  --extra-slots 0,32,48 \
  --steps 4
```

### 2. Launch 4×B200 SFT

```bash
export MODEL_PATH=thinkingmachines/Inkling-2-Mini   # or local checkpoint path
export DATASET_PATH=/path/to/llava_ov15_arrow
export INKLING2_EPLB_PLAN=./eplb_plans/ov_ep4_v2_r32.json

# Recommended 4x B200 long-run config (71,494 tok/s, 6.8 GiB headroom)
bash scripts/train_inkling2_sft.sh

# 4x B200 peak throughput (71,984 tok/s)
PROFILE=4gpu_eplb_v2_r48 INKLING2_EPLB_PLAN=./eplb_plans/ov_ep4_v2_r48.json \
  bash scripts/train_inkling2_sft.sh

# 4x B200 zero-TE / zero-HybridEP pure-PyTorch B200 MXFP8 fallback (64,400 tok/s)
PROFILE=4gpu_mxfp8_native bash scripts/train_inkling2_sft.sh
```

Set `REFERENCE=1` to clear all `Faster-Inkling2-Mini` switches and run the packed BF16 baseline. See [docs/training.md](docs/training.md) for the complete environment switch table and exact software stack versions.

## What changed

Inkling-2-Mini packs six non-standard architectural motifs into a 24-layer / 48-visit looped multimodal MoE. Each optimization targets the exact bottleneck created by one motif:

- **Dynamic-resolution Vision Encoder (`vision.py`, `collate_fns.py`, `datasets.py`):** removes padding on both vision and language sides via 1D `THD` sequence packing (`cu_seqlens`) with native Varlen attention, computing 2D RoPE once and reusing it across all 23 vision layers (`330.9 → 169.1 ms` on large-image microbench, `0.10 s/step` on OV data).
- **Attention Residual & ShortConv kernel fusion (`cuda_kernels.py`, `cuda_ops.py`, `triton_convolution.py`):**
  - Single-pass CUDA kernel for `AttnRes` (variable-length `ResidualState` list + mixed FP32/BF16 RMSNorm) and residual block accumulation/closing.
  - Hand-written strided sliding-register Triton kernel for `w = 4` `ShortConv`: reads `K / V` in place at stride `8600` without `.contiguous()` copies and keeps `x[t-3..t-1]` in on-chip registers (`4.3×` over eager, `2.0×` over generic-width Triton).
- **Relative Positional Embedding & Hybrid SWA (`gluon_attention.py`, `triton_attention.py`, `attention.py`):**
  - Drops the `3.0–6.0 GiB` materialized relative bias table in favor of storing only the `48.0 MiB` 16-dim feature `r` (`64–128×` smaller) and `32 KiB` table `T_rel`, recomputing biases on-chip per tile in forward and backward (**`-16.3 GiB` peak VRAM/GPU**).
  - Rewrites forward/backward tiled attention with B200 Triton Gluon, fusing `Gated Attention` (`sigmoid(gate)`) in the epilogue before writing to HBM (saving `36.0 GiB/microbatch` of HBM traffic) and compile-time splitting `IS_LOCAL` vs Global loops (`1.40–1.53×` faster Local kernel).
  - Zero-pads the `8600` / `6552` fused input projections (caused by the trailing 24-dim dynamic `Sink`) to 32-aligned `8640` / `6560` so all 48 projections hit NVFP4/MXFP8 Tensor Cores; fuses `L2Clip` and `ValueNorm`.
- **3-Pass Loop caching & 3-way gate fusion (`experts.py`, `cuda_kernels.py`, `triton_message_controller.py`):**
  - Intra-step NVFP4 expert weight quantization cache keyed on `tensor._version`, cutting redundant quantizations from up to `36` to `1` per step (`-97%`, saving `~0.55 s/step`).
  - Fuses the 3-way Q/K/V `MessageController` gates and `RMSNorm` into a single 288-thread CUDA kernel (`-17%` backward). Combined with §3 fusions, unfused small-op time drops from **`36.10 s` to `2.46 s/step` (`-93.2%`)**.
- **128-Expert MoE & Loop-Aware EPLB (`eplb.py`, `experts.py`, `sm100_mxfp8.py`, `sm100_router.py`, `fused_a2a.py`):**
  - TE NVFP4 Grouped GEMM + fused `Capped SwiGLU` + recompute router replay drops backbone GEMM time from `7.50 s` to `2.95 s` (`4.02 s` including quantization). Also ships a zero-external-dependency 824-line pure-PyTorch B200 MXFP8 path (`sm100_mxfp8.py`, `64,400 tok/s`).
  - Aggregates routed token counts across all 3 loop passes per physical layer (24 physical layers) for **Loop-Aware EPLB**: v1 (`+0` replicas) cuts EP skew `1.359× → 1.021×` and HybridEP comm `4.08 → 2.84 s/step`; v2 (`+32 / +48` hot-expert replicas with `prefer_local` routing and secondary-replica gradient reduction) raises local hit rate `25.0% → 63.3%` and cuts HybridEP comm to `2.22 s/step` (`-76.4%` vs baseline).
- **201K Chunked CE, FSDP2 & Python GC (`loss.py`, `parallelization.py`, `model.py`, `finetune.py`):**
  - Frees per-chunk temporary logits immediately in `Chunked CE` (`-1.8 GiB` peak VRAM), switches vocab projection to BF16 Tensor Cores, and fuses `30·tanh(z/30)` softcapping + CE (`-25%` LM head time).
  - Coalesces 120+ scattered FP32 micro-parameters into one FSDP2 communication group and keeps light Dense/FP32 layers unsharded across forward/backward (`reshard_after_forward=False`), cutting FSDP2 comm `1.98 → 0.23 s/step` (`-88.4%`).
  - Registers `ResidualState` as a PyTree node and aligns synchronized `Python GC` every 100 steps, eliminating periodic `~1.1 s` multi-GPU stalls.

## Validation & Limitations

- **Short-horizon loss alignment:** All 4-GPU stages were verified on identical 8-domain OV data batches over 5-step runs with AutoModel's default `FusedAdamW`: Step-5 losses land within `0.802–0.814`, and Loop-Aware EPLB v1 matches unpermuted routing within `0.0001`.
- **Single-node scope:** All experiments were run on single-node 4×B200 (NVLink domain) with Mini-scale hidden dimensions (`H=2304, FFN=1152`). Multi-node RDMA hierarchical All-to-All, pipeline parallelism, and large-scale fault tolerance are not covered.
- **No optimizer / algorithm changes:** To isolate system optimizations cleanly, we kept default `FusedAdamW` and did not evaluate long-horizon low-precision convergence, Muon, quantized optimizer states, or auxiliary load-balancing losses.
- **Remaining engineering headroom:** Cross-stream overlap of HybridEP communication with attention/independent branches, online dynamic replica migration under long-run routing drift, and persistent Grouped GEMM scheduling for narrow experts remain open directions.

## More AI4AI-for-Anything projects

[Faster-R3](https://github.com/AI4AI-for-Anything/Faster-R3) · [Faster-BAGEL](https://github.com/AI4AI-for-Anything/Faster-BAGEL) · [Faster-YOCO](https://github.com/AI4AI-for-Anything/Faster-YOCO) · [Faster-JiT](https://github.com/AI4AI-for-Anything/Faster-JiT) · [Faster-RAE](https://github.com/AI4AI-for-Anything/Faster-RAE) · [Faster-LLaVA](https://github.com/AI4AI-for-Anything/Faster-LLaVA) · [Faster-DMD](https://github.com/AI4AI-for-Anything/Faster-DMD) · [Faster-SelfForcing](https://github.com/AI4AI-for-Anything/Faster-SelfForcing)

## Upstream NeMo Automodel documentation

Based on [NVIDIA-NeMo/Automodel](https://github.com/NVIDIA-NeMo/Automodel) PR #4914 (`5192b5a`) and the open-source `thinkingmachines/Inkling-2-Mini` architecture and weights from Thinking Machines Lab. Licensed under the [Apache 2.0 License](LICENSE). The branch `upstream` holds the unmodified PR #4914 code, and the original upstream README is preserved in [README.upstream.md](README.upstream.md).
