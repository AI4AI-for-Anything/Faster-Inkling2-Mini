# Training, Switches, and Reproduction Guide

## Tested Environment

- **Hardware:** Single-node 4×B200 (NVLink domain).
- **Primary NVFP4 + HybridEP stack:** PyTorch 2.16 (CUDA 13.2), Triton 3.9 (with Gluon B200 support), cuBLASLt 13.4, Transformer Engine 2.21 (CUDA 13), and HybridEP.
- **Zero-TE / Zero-HybridEP fallback stack:** Pure PyTorch + Triton + CUDA toolkit (`sm100_mxfp8.py` JIT-compiles its 824-line B200 MXFP8 extension on first run; no Transformer Engine or HybridEP required).
- **Model & Dataset:** Official `thinkingmachines/Inkling-2-Mini` checkpoint and local Arrow export of sampled 8-domain `LLaVA-OneVision-1.5` multimodal SFT data (`scripts/llava_ov15_dataset.py`, expecting `image_bytes` and `conversations_json` columns).

## Profiles

All measured configurations are captured under `scripts/configs/` and `configs/inkling2/`:

| Profile (`PROFILE=...`) | GPUs | Recipe | Key Settings | Measured Throughput |
|---|---:|---|---|---:|
| `4gpu_eplb_v2_r32` *(default)* | 4 | `inkling2_mini_sft_4gpu_nvfp4.yaml` | EPLB v2 `+32` replicas, `moe_tail` `last:10`, `LMHead MXFP8` | `71,494 tok/s` (`14.63 s/step`) |
| `4gpu_eplb_v2_r48` | 4 | `inkling2_mini_sft_4gpu_nvfp4.yaml` | EPLB v2 `+48` replicas, `moe_tail` `last:4`, `LMHead BF16` | `71,984 tok/s` (`14.53 s/step`) |
| `4gpu_eplb_v1` | 4 | `inkling2_mini_sft_4gpu_nvfp4.yaml` | EPLB v1 `+0` replicas (zero extra VRAM) | `69,977 tok/s` (`14.94 s/step`) |
| `4gpu_mxfp8_native` | 4 | `inkling2_mini_sft_4gpu_mxfp8_native.yaml` | Zero TE / Zero HybridEP, pure PyTorch + `sm100_mxfp8.py` | `64,400 tok/s` (`16.24 s/step`) |

## Loop-Aware EPLB Calibration

Because middle layers `L6–L17` execute 3 times per forward pass while sharing one set of physical expert weights, `scripts/calibrate_eplb.py` hooks all 24 physical MoE gates, sums routed token counts across all 3 visits of each layer, and solves static placement plans (`v1` for `+0` replicas via LPT + 2-opt swap; `v2` for `+R` hot-expert replicas with power-of-two replication).

```bash
# 4x B200 (EP4): produces ov_ep4_v1_r0.json, ov_ep4_v2_r32.json, ov_ep4_v2_r48.json
torchrun --nproc_per_node=4 scripts/calibrate_eplb.py \
  --config configs/inkling2/inkling2_mini_sft_4gpu_nvfp4.yaml \
  --dataset-path /path/to/llava_ov15_arrow \
  --output-dir ./eplb_plans \
  --extra-slots 0,32,48 \
  --steps 4
```

## Switches

| Environment Variable | Values | Purpose |
|---|---|---|
| `INKLING2_VIT_VARLEN` | `1` / `0` | Enable unpadded `cu_seqlens` Varlen Vision Encoder with 1-pass 2D RoPE reuse. |
| `INKLING2_CUDA_MC` | `1` / `0` | Enable custom 288-thread B200 CUDA `MessageController` kernels. |
| `INKLING2_MC_3WAY` | `1` / `0` | Fuse Q/K/V 3-way `MessageController` gates and `RMSNorm` into one kernel. |
| `INKLING2_DISABLE_CUDA_KERNELS` | `0` / `1` | Disable custom CUDA kernels (`AttnRes`, `L2Clip`, `ValueNorm`, `SwiGLU` bwd). |
| `INKLING2_DISABLE_GLUON_ATTN` | `0` / `1` | Fall back from B200 Triton Gluon attention to standard Triton attention. |
| `INKLING2_FUSED_PROF_BWD` | `1` / `0` | Enable on-chip recomputed `Relative Positional Embedding` backward gradient reduction. |
| `INKLING2_SPLIT_KV_PROJ` | `1` / `0` | Split `[Q, R, Gate, Sink]` (padded to `6560`) + `K` + `V` on non-shared-source layers. |
| `INKLING2_HYBRIDEP_NATIVE_PAD` | `1` / `0` | 128-row alignment padding for HybridEP / NVFP4 grouped GEMM compatibility. |
| `INKLING2_FUSED_ROUTER` | `1` / `0` | Enable fused exact-FP32 B200 MoE router with AC index replay. |
| `INKLING2_COALESCE_FP32_FSDP` | `1` / `0` | Coalesce 120+ scattered FP32 micro-parameters into one FSDP2 communication group. |
| `INKLING2_EPLB_PLAN` | path | Path to Loop-Aware EPLB JSON plan (`v1` or `v2`). Unset disables EPLB. |
| `INKLING2_EPLB_PREFER_LOCAL` | `1` / `0` | Enable local-first routing across redundant expert replicas (EPLB v2). |
| `INKLING2_MOE_DISPATCH_CACHE_VISITS` | `0` / `last:K` | Cache MoE outputs across the last `K` visits (`moe_tail`) to skip MoE recompute. |
| `INKLING2_ATTN_REPLAY_SKIP_FIRST` | `0..48` | Number of early visits to skip when caching attention outputs for AC replay (`0` = all 48). |
| `INKLING2_LM_HEAD_MXFP8` | `0` / `1` | Opt-in MXFP8 linear for the 201K vocabulary head (default `0` = BF16 Tensor Core). |
| `INKLING2_SM100_MXFP8_DENSE` | `0` / `1` | Enable pure-PyTorch `sm100_mxfp8.py` Dense linear fallback (no TE). |
| `INKLING2_SM100_MXFP8_MOE` | `0` / `1` | Enable pure-PyTorch `sm100_mxfp8.py` Fused Gather-MoE fallback (no TE / HybridEP). |
| `INKLING2_FAST_TORCH_EP` | `0` / `1` | Enable low-sync AllGather/ReduceScatter EP path (used with `4gpu_mxfp8_native`). |
| `INKLING2_SM100_MOE_PERMUTE` | `0` / `1` | Enable zero-atomic B200 MoE permute/reduce kernels for pure-PyTorch EP path. |
| `INKLING2_TORCH_EP_RECOMPUTE_CACHE` | `0` / `1` | Cache MoE permute metadata across AC recompute on the pure-PyTorch EP path. |
| `INKLING2_CUDA_CACHE_DIR` | path | Cache directory for JIT-compiled CUDA extensions. |
