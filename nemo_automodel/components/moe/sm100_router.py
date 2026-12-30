# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""SM100 exact-FP32 fused MoE router (Strike #8).

Replaces the slow FP32 eager router path (BF16->FP32 activation cast + FP32 SGEMM + eager
sigmoid/bias/topk/norm + dense 128-row backward SGEMM) with:
  1. Lossless 23-bit IEEE-754 3-slice BF16 weight decomposition (``w = b0 + b1 + b2``) run
     directly against BF16 activations ``x [N, H]`` on SM100 BF16 Tensor Cores via cuBLAS.
  2. Warp-fused register-only exact ``expf`` sigmoid + optional correction bias + deterministic
     Top-8 (low-index tie-breaking matching ``torch.topk``) + normalization + ``route_scale``.
  3. Sparse-8 ``dX`` CUDA kernel (16x less work than dense 128-expert SGEMM) + 3-slice BF16
     scatter & cuBLAS Tensor Core ``dW`` GEMM + 3-slice FP32 reduction.
  4. Activation-checkpoint recompute replay (``sm100_router_replay``) so backward recompute
     skips forward GEMM + Top-8 entirely with zero numerical drift.
"""

from __future__ import annotations

import fcntl
import hashlib
import logging
import os
from pathlib import Path
from typing import Optional

import torch
from torch.distributed.tensor import DTensor
from torch.utils._python_dispatch import _disable_current_modes

from nemo_automodel.shared.recompute_replay import RecomputeReplay

logger = logging.getLogger(__name__)

# Activation-checkpoint recompute replay for SM100 fused router outputs:
# records (weights.detach(), indices.detach(), top8_sig.detach()) during AC forward
# and replays them during AC recompute without re-running the forward GEMM or Top-8.
sm100_router_replay: RecomputeReplay[tuple] = RecomputeReplay("SM100 MoE router")

_EXT_MOD = None
_EXT_LOAD_FAILED = False
_SM100_CAP_CACHE: dict[int, bool] = {}

_CPP_DECL = """
#include <torch/extension.h>
#include <vector>

std::vector<torch::Tensor> sm100_router_fwd(
    torch::Tensor x,
    torch::Tensor weight,
    c10::optional<torch::Tensor> corr_bias,
    double route_scale,
    bool norm_topk_prob);

std::vector<torch::Tensor> sm100_router_bwd(
    torch::Tensor grad_weights,
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor indices,
    torch::Tensor top8_sig,
    double route_scale,
    bool norm_topk_prob,
    bool need_dx,
    bool need_dw);
"""

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

static inline void check_cublas(cublasStatus_t status, const char* msg) {
    TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, msg, " (cublasStatus=", static_cast<int>(status), ")");
}

// Lossless 23-bit IEEE-754 FP32 -> 3x BF16 decomposition:
//   b0 = rn_bf16(v), r1 = v - b0, b1 = rn_bf16(r1), r2 = r1 - b1, b2 = rn_bf16(r2).
// Stacked into [3 * E, H] so one cuBLAS BF16xBF16->FP32 Tensor Core GEMM computes all 3 slices.
__global__ void split_fp32_to_3xbf16_kernel(
    const float* __restrict__ w,
    __nv_bfloat16* __restrict__ w3,
    int64_t total_elems)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    float v = w[idx];
    __nv_bfloat16 b0 = __float2bfloat16_rn(v);
    float r1 = v - __bfloat162float(b0);
    __nv_bfloat16 b1 = __float2bfloat16_rn(r1);
    float r2 = r1 - __bfloat162float(b1);
    __nv_bfloat16 b2 = __float2bfloat16_rn(r2);
    w3[idx] = b0;
    w3[total_elems + idx] = b1;
    w3[2 * total_elems + idx] = b2;
}

// Warp-fused exact sigmoid + optional correction bias + Top-8 + normalization.
// 1 warp (32 lanes) processes 1 token; each lane holds ELEMS = E / 32 experts in registers.
template <int E, int ELEMS>
__global__ void router_sigmoid_topk8_fwd_kernel(
    const float* __restrict__ logits3,
    const float* __restrict__ corr_bias,
    float* __restrict__ weights_out,
    int64_t* __restrict__ indices_out,
    float* __restrict__ top8_sig_out,
    int64_t N,
    float route_scale,
    bool norm_topk_prob)
{
    constexpr int WARPS_PER_BLOCK = 4;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t tok = static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK + warp_id;
    if (tok >= N) return;

    const float* row = logits3 + tok * (3 * E);
    float sig_val[ELEMS];
    float choice_val[ELEMS];

    #pragma unroll
    for (int j = 0; j < ELEMS; ++j) {
        const int e = lane + j * 32;
        const float logit = row[e] + row[E + e] + row[2 * E + e];
        const float s = 1.0f / (1.0f + expf(-logit));
        sig_val[j] = s;
        choice_val[j] = (corr_bias != nullptr) ? (s + __ldg(corr_bias + e)) : s;
    }

    int my_e = 0;
    float my_s = 0.0f;

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float w_v = -INFINITY;
        int w_e = E;
        #pragma unroll
        for (int j = 0; j < ELEMS; ++j) {
            const float v = choice_val[j];
            const int e = lane + j * 32;
            if (v > w_v || (v == w_v && e < w_e)) {
                w_v = v;
                w_e = e;
            }
        }
        #pragma unroll
        for (int offset = 16; offset >= 1; offset >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, w_v, offset);
            const int oe = __shfl_xor_sync(0xffffffffu, w_e, offset);
            if (ov > w_v || (ov == w_v && oe < w_e)) {
                w_v = ov;
                w_e = oe;
            }
        }
        const int win_lane = w_e & 31;
        const int win_j = w_e >> 5;
        float cand_s = 0.0f;
        if (lane == win_lane) {
            #pragma unroll
            for (int j = 0; j < ELEMS; ++j) {
                if (j == win_j) {
                    cand_s = sig_val[j];
                    choice_val[j] = -INFINITY;
                }
            }
        }
        const float win_s = __shfl_sync(0xffffffffu, cand_s, win_lane);
        if (lane == k) {
            my_e = w_e;
            my_s = win_s;
        }
    }

    float lane_s = (lane < 8) ? my_s : 0.0f;
    float sum_s = lane_s;
    sum_s += __shfl_xor_sync(0xffffffffu, sum_s, 1);
    sum_s += __shfl_xor_sync(0xffffffffu, sum_s, 2);
    sum_s += __shfl_xor_sync(0xffffffffu, sum_s, 4);

    if (lane < 8) {
        const float w_out = norm_topk_prob ? ((my_s / (sum_s + 1e-20f)) * route_scale) : (my_s * route_scale);
        weights_out[tok * 8 + lane] = w_out;
        indices_out[tok * 8 + lane] = static_cast<int64_t>(my_e);
        top8_sig_out[tok * 8 + lane] = my_s;
    }
}

// Compute top-8 dlogit per token and optionally scatter 3-slice BF16 dlogit into pre-zeroed G3 [N, 3*E].
__global__ void router_topk8_dlogit_and_scatter3_kernel(
    const float* __restrict__ grad_weights,
    const int64_t* __restrict__ indices,
    const float* __restrict__ top8_sig,
    float* __restrict__ top8_dlogit,
    __nv_bfloat16* __restrict__ g3,
    int64_t N,
    int E,
    float route_scale,
    bool norm_topk_prob,
    bool need_dw)
{
    const int64_t tok = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tok >= N) return;

    float g[8];
    float s[8];
    float sum_s = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        g[k] = grad_weights[tok * 8 + k];
        s[k] = top8_sig[tok * 8 + k];
        sum_s += s[k];
    }

    float inv_denom = 1.0f / (sum_s + 1e-20f);
    float dot = 0.0f;
    if (norm_topk_prob) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            dot += g[k] * (s[k] * inv_denom);
        }
    }

    const int64_t row_off = tok * (3 * E);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float ds = norm_topk_prob ? (route_scale * (g[k] - dot) * inv_denom) : (route_scale * g[k]);
        const float dl = ds * s[k] * (1.0f - s[k]);
        top8_dlogit[tok * 8 + k] = dl;
        if (need_dw) {
            const int e = static_cast<int>(indices[tok * 8 + k]);
            __nv_bfloat16 b0 = __float2bfloat16_rn(dl);
            float r1 = dl - __bfloat162float(b0);
            __nv_bfloat16 b1 = __float2bfloat16_rn(r1);
            float r2 = r1 - __bfloat162float(b1);
            __nv_bfloat16 b2 = __float2bfloat16_rn(r2);
            g3[row_off + e] = b0;
            g3[row_off + E + e] = b1;
            g3[row_off + 2 * E + e] = b2;
        }
    }
}

// Sparse-8 dX kernel: 1 block per token, 256 threads/block, each thread computes 8 channels (uint4 BF16 store).
// Touches only the 8 active expert rows of weight [E, H] (16x less work than dense 128-row SGEMM).
__global__ void router_sparse8_dx_bf16_kernel(
    const float* __restrict__ weight,
    const int64_t* __restrict__ indices,
    const float* __restrict__ top8_dlogit,
    __nv_bfloat16* __restrict__ dx_out,
    int64_t N,
    int H)
{
    __shared__ int sh_idx[8];
    __shared__ float sh_dl[8];

    const int tid = threadIdx.x;
    for (int64_t tok = blockIdx.x; tok < N; tok += gridDim.x) {
        if (tid < 8) {
            sh_idx[tid] = static_cast<int>(indices[tok * 8 + tid]);
            sh_dl[tid] = top8_dlogit[tok * 8 + tid];
        }
        __syncthreads();

        for (int h = tid * 8; h < H; h += blockDim.x * 8) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float dl = sh_dl[k];
                const float* wptr = weight + static_cast<int64_t>(sh_idx[k]) * H + h;
                const float4 v0 = __ldg(reinterpret_cast<const float4*>(wptr));
                const float4 v1 = __ldg(reinterpret_cast<const float4*>(wptr + 4));
                a0 = fmaf(dl, v0.x, a0);
                a1 = fmaf(dl, v0.y, a1);
                a2 = fmaf(dl, v0.z, a2);
                a3 = fmaf(dl, v0.w, a3);
                a4 = fmaf(dl, v1.x, a4);
                a5 = fmaf(dl, v1.y, a5);
                a6 = fmaf(dl, v1.z, a6);
                a7 = fmaf(dl, v1.w, a7);
            }
            union {
                uint4 u4;
                __nv_bfloat162 b2[4];
            } out_pack;
            out_pack.b2[0] = __floats2bfloat162_rn(a0, a1);
            out_pack.b2[1] = __floats2bfloat162_rn(a2, a3);
            out_pack.b2[2] = __floats2bfloat162_rn(a4, a5);
            out_pack.b2[3] = __floats2bfloat162_rn(a6, a7);
            *reinterpret_cast<uint4*>(dx_out + tok * H + h) = out_pack.u4;
        }
        __syncthreads();
    }
}

__global__ void sum_3slices_fp32_kernel(
    const float* __restrict__ dw3,
    float* __restrict__ dw,
    int64_t total_elems)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    dw[idx] = dw3[idx] + dw3[total_elems + idx] + dw3[2 * total_elems + idx];
}

}  // namespace

std::vector<torch::Tensor> sm100_router_fwd(
    torch::Tensor x,
    torch::Tensor weight,
    c10::optional<torch::Tensor> corr_bias,
    double route_scale,
    bool norm_topk_prob)
{
    TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.dim() == 2, "x must be 2D CUDA BF16");
    TORCH_CHECK(weight.is_cuda() && weight.dtype() == torch::kFloat32 && weight.dim() == 2, "weight must be 2D CUDA FP32");
    const int64_t N = x.size(0);
    const int64_t H = x.size(1);
    const int64_t E = weight.size(0);
    TORCH_CHECK(weight.size(1) == H, "weight hidden dim mismatch");
    TORCH_CHECK(E == 64 || E == 128 || E == 256, "E must be 64, 128, or 256");
    TORCH_CHECK(H % 8 == 0, "H must be divisible by 8");

    at::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();

    auto w3 = torch::empty({3 * E, H}, x.options());
    const int64_t total_w = E * H;
    const int threads = 256;
    split_fp32_to_3xbf16_kernel<<<(total_w + threads - 1) / threads, threads, 0, stream>>>(
        weight.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(w3.data_ptr<at::BFloat16>()),
        total_w);

    auto logits3 = torch::empty({N, 3 * E}, weight.options());
    const float alpha = 1.0f;
    const float beta = 0.0f;
    check_cublas(
        cublasGemmEx(
            handle,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            static_cast<int>(3 * E),
            static_cast<int>(N),
            static_cast<int>(H),
            &alpha,
            w3.data_ptr(),
            CUDA_R_16BF,
            static_cast<int>(H),
            x.data_ptr(),
            CUDA_R_16BF,
            static_cast<int>(H),
            &beta,
            logits3.data_ptr(),
            CUDA_R_32F,
            static_cast<int>(3 * E),
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP),
        "sm100_router_fwd cublasGemmEx failed");

    auto weights_out = torch::empty({N, 8}, weight.options());
    auto indices_out = torch::empty({N, 8}, weight.options().dtype(torch::kInt64));
    auto top8_sig_out = torch::empty({N, 8}, weight.options());
    const float* cb_ptr = (corr_bias.has_value() && corr_bias->defined()) ? corr_bias->data_ptr<float>() : nullptr;

    constexpr int WARPS_PER_BLOCK = 4;
    const int64_t blocks = (N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    if (E == 64) {
        router_sigmoid_topk8_fwd_kernel<64, 2><<<blocks, WARPS_PER_BLOCK * 32, 0, stream>>>(
            logits3.data_ptr<float>(),
            cb_ptr,
            weights_out.data_ptr<float>(),
            indices_out.data_ptr<int64_t>(),
            top8_sig_out.data_ptr<float>(),
            N,
            static_cast<float>(route_scale),
            norm_topk_prob);
    } else if (E == 128) {
        router_sigmoid_topk8_fwd_kernel<128, 4><<<blocks, WARPS_PER_BLOCK * 32, 0, stream>>>(
            logits3.data_ptr<float>(),
            cb_ptr,
            weights_out.data_ptr<float>(),
            indices_out.data_ptr<int64_t>(),
            top8_sig_out.data_ptr<float>(),
            N,
            static_cast<float>(route_scale),
            norm_topk_prob);
    } else {
        router_sigmoid_topk8_fwd_kernel<256, 8><<<blocks, WARPS_PER_BLOCK * 32, 0, stream>>>(
            logits3.data_ptr<float>(),
            cb_ptr,
            weights_out.data_ptr<float>(),
            indices_out.data_ptr<int64_t>(),
            top8_sig_out.data_ptr<float>(),
            N,
            static_cast<float>(route_scale),
            norm_topk_prob);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {weights_out, indices_out, top8_sig_out};
}

std::vector<torch::Tensor> sm100_router_bwd(
    torch::Tensor grad_weights,
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor indices,
    torch::Tensor top8_sig,
    double route_scale,
    bool norm_topk_prob,
    bool need_dx,
    bool need_dw)
{
    const int64_t N = x.size(0);
    const int64_t H = x.size(1);
    const int64_t E = weight.size(0);

    at::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();

    auto top8_dlogit = torch::empty({N, 8}, weight.options());
    torch::Tensor g3;
    __nv_bfloat16* g3_ptr = nullptr;
    if (need_dw) {
        g3 = torch::zeros({N, 3 * E}, x.options());
        g3_ptr = reinterpret_cast<__nv_bfloat16*>(g3.data_ptr<at::BFloat16>());
    }

    const int threads = 256;
    router_topk8_dlogit_and_scatter3_kernel<<<(N + threads - 1) / threads, threads, 0, stream>>>(
        grad_weights.data_ptr<float>(),
        indices.data_ptr<int64_t>(),
        top8_sig.data_ptr<float>(),
        top8_dlogit.data_ptr<float>(),
        g3_ptr,
        N,
        static_cast<int>(E),
        static_cast<float>(route_scale),
        norm_topk_prob,
        need_dw);

    torch::Tensor dx;
    if (need_dx) {
        dx = torch::empty({N, H}, x.options());
        const int64_t grid_x = std::min<int64_t>(N, 65535);
        router_sparse8_dx_bf16_kernel<<<grid_x, 256, 0, stream>>>(
            weight.data_ptr<float>(),
            indices.data_ptr<int64_t>(),
            top8_dlogit.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(dx.data_ptr<at::BFloat16>()),
            N,
            static_cast<int>(H));
    } else {
        dx = torch::empty({0}, x.options());
    }

    torch::Tensor dw;
    if (need_dw) {
        auto dw3 = torch::empty({3 * E, H}, weight.options());
        const float alpha = 1.0f;
        const float beta = 0.0f;
        check_cublas(
            cublasGemmEx(
                handle,
                CUBLAS_OP_N,
                CUBLAS_OP_T,
                static_cast<int>(H),
                static_cast<int>(3 * E),
                static_cast<int>(N),
                &alpha,
                x.data_ptr(),
                CUDA_R_16BF,
                static_cast<int>(H),
                g3.data_ptr(),
                CUDA_R_16BF,
                static_cast<int>(3 * E),
                &beta,
                dw3.data_ptr(),
                CUDA_R_32F,
                static_cast<int>(H),
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP),
            "sm100_router_bwd cublasGemmEx failed");
        dw = torch::empty({E, H}, weight.options());
        const int64_t total_w = E * H;
        sum_3slices_fp32_kernel<<<(total_w + threads - 1) / threads, threads, 0, stream>>>(
            dw3.data_ptr<float>(),
            dw.data_ptr<float>(),
            total_w);
    } else {
        dw = torch::empty({0}, weight.options());
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dx, dw};
}
"""


def _is_sm100_device(device: torch.device) -> bool:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _SM100_CAP_CACHE.get(idx)
    if cached is None:
        major, _ = torch.cuda.get_device_capability(idx)
        cached = major >= 10
        _SM100_CAP_CACHE[idx] = cached
    return cached


def _get_sm100_router_ext():
    global _EXT_MOD, _EXT_LOAD_FAILED
    if _EXT_MOD is not None:
        return _EXT_MOD
    if _EXT_LOAD_FAILED:
        return None
    try:
        from torch.utils.cpp_extension import load_inline

        src_hash = hashlib.sha256((_CPP_DECL + _CUDA_SRC).encode("utf-8")).hexdigest()[:12]
        build_dir = Path(os.environ.get("TORCH_EXTENSIONS_DIR", "/tmp/torch_extensions")) / f"sm100_router_{src_hash}"
        build_dir.mkdir(parents=True, exist_ok=True)
        lock_path = build_dir / ".build.lock"
        with open(lock_path, "w") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            try:
                _EXT_MOD = load_inline(
                    name=f"sm100_router_ext_{src_hash}",
                    cpp_sources=_CPP_DECL,
                    cuda_sources=_CUDA_SRC,
                    functions=["sm100_router_fwd", "sm100_router_bwd"],
                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_100a,code=sm_100a"],
                    extra_ldflags=["-lcublas"],
                    build_directory=str(build_dir),
                    verbose=False,
                )
            finally:
                fcntl.flock(lf, fcntl.LOCK_UN)
        return _EXT_MOD
    except Exception as exc:
        logger.warning("Failed to compile/load SM100 fused router extension; falling back to eager Gate: %s", exc)
        _EXT_LOAD_FAILED = True
        return None


class _SM100SigmoidTopK8Router(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        corr_bias: Optional[torch.Tensor],
        route_scale: float,
        norm_topk_prob: bool,
    ):
        ctx.route_scale = float(route_scale)
        ctx.norm_topk_prob = bool(norm_topk_prob)

        replay = sm100_router_replay.current()
        if replay is not None and replay[1] == "replay":
            cached = replay[0].take()
            if cached is not None:
                weights_cached, indices_cached, top8_sig_cached = cached
                ctx.save_for_backward(x, weight, indices_cached, top8_sig_cached)
                ctx.mark_non_differentiable(indices_cached)
                # Return a fresh view so autograd attaches this Function's grad_fn without copying;
                # disable SAC modes so the op stream matches record mode identically.
                with _disable_current_modes():
                    out_w = weights_cached.view_as(weights_cached)
                return out_w, indices_cached

        mod = _get_sm100_router_ext()
        if mod is None:
            raise RuntimeError("SM100 router CUDA extension unavailable")

        # Disable active SAC/dispatch modes around custom C++ op so selective AC does not intercept it.
        with _disable_current_modes():
            x_c = x.contiguous()
            w_c = weight.contiguous()
            cb_c = corr_bias.contiguous() if corr_bias is not None else None
            weights, indices, top8_sig = mod.sm100_router_fwd(
                x_c, w_c, cb_c, ctx.route_scale, ctx.norm_topk_prob
            )

        if replay is not None and replay[1] == "record":
            replay[0].record((weights.detach(), indices.detach(), top8_sig.detach()))

        ctx.save_for_backward(x, weight, indices, top8_sig)
        ctx.mark_non_differentiable(indices)
        return weights, indices

    @staticmethod
    def backward(ctx, grad_weights: torch.Tensor, grad_indices):
        del grad_indices
        x, weight, indices, top8_sig = ctx.saved_tensors
        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        if not need_dx and not need_dw:
            return None, None, None, None, None

        mod = _get_sm100_router_ext()
        grad_w_fp32 = grad_weights.to(torch.float32).contiguous()
        dx, dw = mod.sm100_router_bwd(
            grad_w_fp32,
            x.contiguous(),
            weight.contiguous(),
            indices.contiguous(),
            top8_sig.contiguous(),
            ctx.route_scale,
            ctx.norm_topk_prob,
            need_dx,
            need_dw,
        )
        return (dx if need_dx else None), (dw if need_dw else None), None, None, None


def can_use_sm100_fused_router(
    *,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    corr_bias: Optional[torch.Tensor],
    score_func: str,
    n_experts: int,
    topk: int,
    n_groups: int,
    aux_loss_coeff: float,
    router_replay,
    use_routing_core: bool,
    gate_precision: Optional[torch.dtype],
    router_weight_uses_score_correction_bias: bool = False,
) -> bool:
    """Return True when all strict preconditions for the SM100 exact-FP32 fused router hold."""
    if os.environ.get("INKLING2_FUSED_ROUTER", "1") == "0":
        return False
    if score_func not in ("sigmoid", "sigmoid_with_bias"):
        return False
    if n_experts not in (64, 128, 256) or topk != 8 or n_groups != 1:
        return False
    if aux_loss_coeff != 0 or router_replay is not None or use_routing_core:
        return False
    if bias is not None or gate_precision != torch.float32 or router_weight_uses_score_correction_bias:
        return False
    if isinstance(x, DTensor) or isinstance(weight, DTensor) or isinstance(corr_bias, DTensor):
        return False
    if not (x.is_cuda and weight.is_cuda):
        return False
    if x.ndim != 2 or x.shape[0] == 0 or x.dtype != torch.bfloat16 or (x.shape[1] % 8 != 0):
        return False
    if weight.dtype != torch.float32 or weight.shape != (n_experts, x.shape[1]):
        return False
    if corr_bias is not None and (
        not corr_bias.is_cuda or corr_bias.dtype != torch.float32 or corr_bias.numel() != n_experts
    ):
        return False
    if not _is_sm100_device(x.device):
        return False
    return _get_sm100_router_ext() is not None


def sm100_fused_sigmoid_topk8_router(
    x: torch.Tensor,
    weight: torch.Tensor,
    corr_bias: Optional[torch.Tensor],
    *,
    route_scale: float = 1.0,
    norm_topk_prob: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the SM100 exact-FP32 fused sigmoid Top-8 MoE router."""
    return _SM100SigmoidTopK8Router.apply(x, weight, corr_bias, float(route_scale), bool(norm_topk_prob))
