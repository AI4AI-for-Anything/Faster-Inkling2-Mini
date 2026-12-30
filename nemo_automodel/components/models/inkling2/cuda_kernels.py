# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""SM100 (Blackwell) native CUDA kernels for Inkling2 SwiGLU+amax, AttnRes+RMSNorm, L2Clip, ValueNorm, and Residual ops."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import torch

_CUDA_MOD: Any = None
_CUDA_LOAD_FAILED = False

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <cmath>
#include <vector>

__device__ __forceinline__ float hw_tanh_f32(float x) {
    float out;
    asm("tanh.approx.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ float hw_sigmoid_f32(float x) {
    return 0.5f + 0.5f * hw_tanh_f32(0.5f * x);
}

// High-precision backward sigmoid & hybrid tanh (Red Line #3: never use tanh.approx for backward sigmoid!)
__device__ __forceinline__ float fast_sigmoid_f32(float x) {
    return __fdividef(1.0f, 1.0f + exp2f(-1.4426950408889634f * x));
}

__device__ __forceinline__ float accurate_hw_tanh_f32(float x) {
    float t_hw = hw_tanh_f32(x);
    float x2 = x * x;
    float t_poly = x * (1.0f + x2 * (-0.3333333333f + x2 * (0.1333333333f + x2 * (-0.0539682540f + x2 * 0.0218694885f))));
    return (fabsf(x) < 0.55f) ? t_poly : t_hw;
}

__device__ __forceinline__ void atomicMaxFloat(float* addr, float val) {
    int* iaddr = (int*)addr;
    int old = *iaddr;
    int assumed;
    int ival = __float_as_int(val);
    while (val > __int_as_float(old)) {
        assumed = old;
        old = atomicCAS(iaddr, assumed, ival);
        if (old == assumed) break;
    }
}

__device__ __forceinline__ void load_bf16_u4(uint4 v, float out[8]) {
    const __nv_bfloat162* p2 = (const __nv_bfloat162*)&v;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(p2[i]);
        out[2*i] = f.x; out[2*i+1] = f.y;
    }
}

// ============================================================================
// 1. Capped SwiGLU Forward + Optional Per-Group Amax (SM100 HW tanh)
// ============================================================================
__global__ void swiglu_hw_tanh_plain_fwd_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    const float* __restrict__ weights_f32,
    const __nv_bfloat16* __restrict__ weights_bf16,
    __nv_bfloat16* __restrict__ out,
    int64_t M,
    int K,
    float gcap,
    float inv_gcap,
    float ucap,
    float inv_ucap
) {
    const int k_blocks = K >> 4;
    const int64_t total_blocks = M * (int64_t)k_blocks;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_blocks) return;

    const int64_t row = idx / k_blocks;
    const int kb = (int)(idx - row * k_blocks);
    const float w = (weights_f32 != nullptr) ? weights_f32[row] : __bfloat162float(weights_bf16[row]);

    const float4* gu_ptr = (const float4*)(gate_up + row * (int64_t)(2 * K) + kb * 32);
    float4* out_ptr = (float4*)(out + row * (int64_t)K + kb * 16);

    __nv_bfloat16 out_buf[16];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        float4 v = gu_ptr[c];
        const __nv_bfloat162* p2 = (const __nv_bfloat162*)&v;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 gu = __bfloat1622float2(p2[j]);
            float gv = gcap * hw_tanh_f32(gu.x * inv_gcap) * hw_sigmoid_f32(gu.x);
            float uv = ucap * hw_tanh_f32(gu.y * inv_ucap);
            out_buf[c * 4 + j] = __float2bfloat16(gv * uv * w);
        }
    }
    out_ptr[0] = ((const float4*)out_buf)[0];
    out_ptr[1] = ((const float4*)out_buf)[1];
}

__global__ void swiglu_grouped_amax_fwd_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    const float* __restrict__ weights_f32,
    const __nv_bfloat16* __restrict__ weights_bf16,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ group_amax,
    const int64_t* __restrict__ row_offs,
    int K,
    float gcap,
    float inv_gcap,
    float ucap,
    float inv_ucap
) {
    int g = blockIdx.y;
    int64_t r0 = row_offs[g];
    int64_t r1 = row_offs[g + 1];
    int64_t n_rows = r1 - r0;
    if (n_rows <= 0) return;

    int k_blocks = K >> 4;
    int64_t total_blocks = n_rows * (int64_t)k_blocks;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    float local_max = 0.0f;

    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total_blocks; idx += stride) {
        int64_t r_loc = idx / k_blocks;
        int kb = (int)(idx - r_loc * k_blocks);
        int64_t row = r0 + r_loc;
        float w = (weights_f32 != nullptr) ? weights_f32[row] : __bfloat162float(weights_bf16[row]);

        const float4* gu_ptr = (const float4*)(gate_up + row * (int64_t)(2 * K) + kb * 32);
        float4* out_ptr = (float4*)(out + row * (int64_t)K + kb * 16);

        __nv_bfloat16 out_buf[16];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float4 v = gu_ptr[c];
            const __nv_bfloat162* p2 = (const __nv_bfloat162*)&v;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 gu = __bfloat1622float2(p2[j]);
                float gv = gcap * hw_tanh_f32(gu.x * inv_gcap) * hw_sigmoid_f32(gu.x);
                float uv = ucap * hw_tanh_f32(gu.y * inv_ucap);
                __nv_bfloat16 bf = __float2bfloat16(gv * uv * w);
                out_buf[c * 4 + j] = bf;
                local_max = fmaxf(local_max, fabsf(__bfloat162float(bf)));
            }
        }
        out_ptr[0] = ((const float4*)out_buf)[0];
        out_ptr[1] = ((const float4*)out_buf)[1];
    }

    __shared__ float smem[8];
    unsigned mask = 0xffffffff;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(mask, local_max, offset));
    }
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            val = fmaxf(val, __shfl_down_sync(mask, val, offset));
        }
        if (lane == 0 && val > 0.0f) {
            atomicMaxFloat(&group_amax[g], val);
        }
    }
}

void swiglu_hw_tanh_fwd(
    torch::Tensor gate_up,
    torch::Tensor weights,
    torch::Tensor out,
    c10::optional<torch::Tensor> group_amax,
    c10::optional<torch::Tensor> row_offs,
    double gcap,
    double ucap
) {
    const int64_t M = out.size(0);
    const int K = (int)out.size(1);
    if (M == 0 || K == 0) return;
    const float* wf32 = (weights.scalar_type() == torch::kFloat32) ? weights.data_ptr<float>() : nullptr;
    const __nv_bfloat16* wbf16 = (weights.scalar_type() == torch::kBFloat16) ? (const __nv_bfloat16*)weights.data_ptr() : nullptr;
    auto stream = c10::cuda::getCurrentCUDAStream();
    if (group_amax.has_value() && row_offs.has_value()) {
        int ng = (int)group_amax->size(0);
        if (ng == 0) return;
        swiglu_grouped_amax_fwd_kernel<<<dim3(64, ng), 256, 0, stream>>>(
            (const __nv_bfloat16*)gate_up.data_ptr(), wf32, wbf16, (__nv_bfloat16*)out.data_ptr(),
            group_amax->data_ptr<float>(), row_offs->data_ptr<int64_t>(), K,
            (float)gcap, (float)(1.0 / gcap), (float)ucap, (float)(1.0 / ucap)
        );
    } else {
        const int64_t total_blocks = M * (int64_t)(K >> 4);
        const int threads = 256;
        const int blocks = (int)((total_blocks + threads - 1) / threads);
        swiglu_hw_tanh_plain_fwd_kernel<<<blocks, threads, 0, stream>>>(
            (const __nv_bfloat16*)gate_up.data_ptr(), wf32, wbf16, (__nv_bfloat16*)out.data_ptr(),
            M, K, (float)gcap, (float)(1.0 / gcap), (float)ucap, (float)(1.0 / ucap)
        );
    }
}

// ============================================================================
// 1B. Capped SwiGLU Backward (Strike #5B: SM100 128-bit vectorized, K % 8 == 0)
// ============================================================================
__global__ void swiglu_hw_tanh_bwd_noweight_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    const float* __restrict__ weights_f32,
    const __nv_bfloat16* __restrict__ weights_bf16,
    const __nv_bfloat16* __restrict__ grad_out,
    __nv_bfloat16* __restrict__ grad_gate_up,
    int64_t M,
    int K,
    float gcap,
    float inv_gcap,
    float ucap,
    float inv_ucap
) {
    const int k_blocks = K >> 3;
    const int64_t total_blocks = M * (int64_t)k_blocks;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_blocks) return;

    const int64_t row = idx / k_blocks;
    const int kb = (int)(idx - row * k_blocks);
    const float w = (weights_f32 != nullptr) ? weights_f32[row] : __bfloat162float(weights_bf16[row]);

    const float4 gr_v = *(const float4*)(grad_out + row * (int64_t)K + kb * 8);
    const float4* gu_ptr = (const float4*)(gate_up + row * (int64_t)(2 * K) + kb * 16);
    float4* ggu_ptr = (float4*)(grad_gate_up + row * (int64_t)(2 * K) + kb * 16);

    const __nv_bfloat162* gr2 = (const __nv_bfloat162*)&gr_v;
    __nv_bfloat162 out_pair[8];
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
        float4 gu_v = gu_ptr[c];
        const __nv_bfloat162* gu2 = (const __nv_bfloat162*)&gu_v;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int elem = c * 4 + j;
            float2 gr_f2 = __bfloat1622float2(gr2[elem >> 1]);
            float gr = (elem & 1) ? gr_f2.y : gr_f2.x;
            float2 gu = __bfloat1622float2(gu2[j]);
            float tg = accurate_hw_tanh_f32(gu.x * inv_gcap);
            float gc = gcap * tg;
            float sg = fast_sigmoid_f32(gu.x);
            float gv = gc * sg;
            float tu = hw_tanh_f32(gu.y * inv_ucap);
            float uv = ucap * tu;
            float p = gr * w;
            float dg = (p * uv) * (sg * (1.0f - tg * tg) + gc * sg * (1.0f - sg));
            float du = (p * gv) * (1.0f - tu * tu);
            out_pair[elem] = __floats2bfloat162_rn(dg, du);
        }
    }
    ggu_ptr[0] = ((const float4*)out_pair)[0];
    ggu_ptr[1] = ((const float4*)out_pair)[1];
}

__global__ void swiglu_hw_tanh_bwd_weight_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    const float* __restrict__ weights_f32,
    const __nv_bfloat16* __restrict__ weights_bf16,
    const __nv_bfloat16* __restrict__ grad_out,
    __nv_bfloat16* __restrict__ grad_gate_up,
    float* __restrict__ grad_weights_f32,
    __nv_bfloat16* __restrict__ grad_weights_bf16,
    int64_t M,
    int K,
    float gcap,
    float inv_gcap,
    float ucap,
    float inv_ucap
) {
    // 1 warp (32 lanes) per row; each lane processes 8 output elements (16 gate_up elems) per step
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;
    const int64_t row = (int64_t)blockIdx.x * warps_per_block + warp_id;
    if (row >= M) return;

    const float w = (weights_f32 != nullptr) ? weights_f32[row] : __bfloat162float(weights_bf16[row]);
    const __nv_bfloat16* gr_row = grad_out + row * (int64_t)K;
    const __nv_bfloat16* gu_row = gate_up + row * (int64_t)(2 * K);
    __nv_bfloat16* ggu_row = grad_gate_up + row * (int64_t)(2 * K);

    const int k_blocks = K >> 3;
    float wgrad_acc = 0.0f;
    for (int kb = lane; kb < k_blocks; kb += 32) {
        const float4 gr_v = *(const float4*)(gr_row + kb * 8);
        const float4* gu_ptr = (const float4*)(gu_row + kb * 16);
        float4* ggu_ptr = (float4*)(ggu_row + kb * 16);
        const __nv_bfloat162* gr2 = (const __nv_bfloat162*)&gr_v;

        __nv_bfloat162 out_pair[8];
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            float4 gu_v = gu_ptr[c];
            const __nv_bfloat162* gu2 = (const __nv_bfloat162*)&gu_v;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int elem = c * 4 + j;
                float2 gr_f2 = __bfloat1622float2(gr2[elem >> 1]);
                float gr = (elem & 1) ? gr_f2.y : gr_f2.x;
                float2 gu = __bfloat1622float2(gu2[j]);
                float tg = accurate_hw_tanh_f32(gu.x * inv_gcap);
                float gc = gcap * tg;
                float sg = fast_sigmoid_f32(gu.x);
                float gv = gc * sg;
                float tu = hw_tanh_f32(gu.y * inv_ucap);
                float uv = ucap * tu;
                float p = gr * w;
                float dg = (p * uv) * (sg * (1.0f - tg * tg) + gc * sg * (1.0f - sg));
                float du = (p * gv) * (1.0f - tu * tu);
                out_pair[elem] = __floats2bfloat162_rn(dg, du);
                wgrad_acc += gr * (gv * uv);
            }
        }
        ggu_ptr[0] = ((const float4*)out_pair)[0];
        ggu_ptr[1] = ((const float4*)out_pair)[1];
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        wgrad_acc += __shfl_xor_sync(0xffffffff, wgrad_acc, off);
    }
    if (lane == 0) {
        if (grad_weights_f32 != nullptr) {
            grad_weights_f32[row] = wgrad_acc;
        } else {
            grad_weights_bf16[row] = __float2bfloat16(wgrad_acc);
        }
    }
}

void swiglu_hw_tanh_bwd(
    torch::Tensor gate_up,
    torch::Tensor weights,
    torch::Tensor grad_out,
    torch::Tensor grad_gate_up,
    c10::optional<torch::Tensor> grad_weights,
    double gcap,
    double ucap
) {
    const int64_t M = grad_out.size(0);
    const int K = (int)grad_out.size(1);
    if (M == 0 || K == 0) return;
    const float* wf32 = (weights.scalar_type() == torch::kFloat32) ? weights.data_ptr<float>() : nullptr;
    const __nv_bfloat16* wbf16 = (weights.scalar_type() == torch::kBFloat16) ? (const __nv_bfloat16*)weights.data_ptr() : nullptr;
    auto stream = c10::cuda::getCurrentCUDAStream();
    if (grad_weights.has_value()) {
        float* gwf32 = (grad_weights->scalar_type() == torch::kFloat32) ? grad_weights->data_ptr<float>() : nullptr;
        __nv_bfloat16* gwbf16 = (grad_weights->scalar_type() == torch::kBFloat16) ? (__nv_bfloat16*)grad_weights->data_ptr() : nullptr;
        const int warps_per_block = 4;
        const int threads = warps_per_block * 32;
        const int blocks = (int)((M + warps_per_block - 1) / warps_per_block);
        swiglu_hw_tanh_bwd_weight_kernel<<<blocks, threads, 0, stream>>>(
            (const __nv_bfloat16*)gate_up.data_ptr(), wf32, wbf16,
            (const __nv_bfloat16*)grad_out.data_ptr(), (__nv_bfloat16*)grad_gate_up.data_ptr(),
            gwf32, gwbf16, M, K,
            (float)gcap, (float)(1.0 / gcap), (float)ucap, (float)(1.0 / ucap)
        );
    } else {
        const int64_t total_blocks = M * (int64_t)(K >> 3);
        const int threads = 256;
        const int blocks = (int)((total_blocks + threads - 1) / threads);
        swiglu_hw_tanh_bwd_noweight_kernel<<<blocks, threads, 0, stream>>>(
            (const __nv_bfloat16*)gate_up.data_ptr(), wf32, wbf16,
            (const __nv_bfloat16*)grad_out.data_ptr(), (__nv_bfloat16*)grad_gate_up.data_ptr(),
            M, K,
            (float)gcap, (float)(1.0 / gcap), (float)ucap, (float)(1.0 / ucap)
        );
    }
}
// ============================================================================
__global__ void l2clip_fwd_d128_kernel(
    const __nv_bfloat16* __restrict__ X,
    const float* __restrict__ SCALE,
    const float* __restrict__ TAU,
    __nv_bfloat16* __restrict__ OUT,
    float* __restrict__ NORM_OUT,
    int64_t N_tok, int H, int64_t stride_t,
    float threshold
) {
    int64_t row = (int64_t)blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N_tok * H) return;
    int64_t t = row / H;
    int h = (int)(row - t * H);
    int lane = threadIdx.x; // 0..31 -> 4 elems each

    uint64_t raw = *(const uint64_t*)(X + t * stride_t + h * 128 + lane * 4);
    const __nv_bfloat162* p2 = (const __nv_bfloat162*)&raw;
    float2 f0 = __bfloat1622float2(p2[0]);
    float2 f1 = __bfloat1622float2(p2[1]);
    float v[4] = {f0.x, f0.y, f1.x, f1.y};
    if (SCALE != nullptr) {
        float4 sc = __ldg((const float4*)(SCALE + h * 128 + lane * 4));
        v[0] *= sc.x; v[1] *= sc.y; v[2] *= sc.z; v[3] *= sc.w;
    }
    float sq = v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, off);
    float norm = sqrtf(sq);
    float factor = fminf(1.0f, threshold / (norm + 1e-6f));
    if (lane == 0) NORM_OUT[row] = norm;

    uint64_t out_raw;
    __nv_bfloat162* op2 = (__nv_bfloat162*)&out_raw;
    if (TAU != nullptr) {
        float tau = TAU[t];
        __nv_bfloat162 b0 = __floats2bfloat162_rn(v[0]*factor, v[1]*factor);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(v[2]*factor, v[3]*factor);
        float2 g0 = __bfloat1622float2(b0);
        float2 g1 = __bfloat1622float2(b1);
        op2[0] = __floats2bfloat162_rn(g0.x * tau, g0.y * tau);
        op2[1] = __floats2bfloat162_rn(g1.x * tau, g1.y * tau);
    } else {
        op2[0] = __floats2bfloat162_rn(v[0]*factor, v[1]*factor);
        op2[1] = __floats2bfloat162_rn(v[2]*factor, v[3]*factor);
    }
    *(uint64_t*)(OUT + row * 128 + lane * 4) = out_raw;
}

__global__ void l2clip_bwd_d128_kernel(
    const __nv_bfloat16* __restrict__ GO,
    const __nv_bfloat16* __restrict__ X,
    const float* __restrict__ SCALE,
    const float* __restrict__ TAU,
    const float* __restrict__ NORM,
    __nv_bfloat16* __restrict__ GX,
    float* __restrict__ GSCALE,
    int64_t N_tok, int H, int64_t stride_t,
    float threshold
) {
    int h = blockIdx.y;
    int lane = threadIdx.x;
    int warp = threadIdx.y;
    float sc[4] = {1.f, 1.f, 1.f, 1.f};
    if (SCALE != nullptr) {
        float4 sv = __ldg((const float4*)(SCALE + h * 128 + lane * 4));
        sc[0]=sv.x; sc[1]=sv.y; sc[2]=sv.z; sc[3]=sv.w;
    }
    float gs_acc[4] = {0.f, 0.f, 0.f, 0.f};
    int64_t stride = (int64_t)gridDim.x * blockDim.y;
    for (int64_t t = (int64_t)blockIdx.x * blockDim.y + warp; t < N_tok; t += stride) {
        int64_t row = t * H + h;
        uint64_t x_raw = *(const uint64_t*)(X + t * stride_t + h * 128 + lane * 4);
        uint64_t go_raw = *(const uint64_t*)(GO + row * 128 + lane * 4);
        const __nv_bfloat162* xp2 = (const __nv_bfloat162*)&x_raw;
        const __nv_bfloat162* gp2 = (const __nv_bfloat162*)&go_raw;
        float2 xf0 = __bfloat1622float2(xp2[0]), xf1 = __bfloat1622float2(xp2[1]);
        float2 gf0 = __bfloat1622float2(gp2[0]), gf1 = __bfloat1622float2(gp2[1]);
        float x[4] = {xf0.x, xf0.y, xf1.x, xf1.y};
        float g[4] = {gf0.x, gf0.y, gf1.x, gf1.y};
        float tau = (TAU != nullptr) ? TAU[t] : 1.0f;
        float v[4] = {x[0]*sc[0], x[1]*sc[1], x[2]*sc[2], x[3]*sc[3]};
        float norm = NORM[row];
        float denom = norm + 1e-6f;
        float raw_f = threshold / denom;
        bool clipped = (raw_f < 1.0f);
        float factor = clipped ? raw_f : 1.0f;
        float gv[4];
        if (clipped) {
            float dot = (g[0]*v[0] + g[1]*v[1] + g[2]*v[2] + g[3]*v[3]) * tau;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);
            float c2 = (norm > 0.0f) ? (dot * factor / (denom * norm)) : 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) gv[i] = g[i] * tau * factor - v[i] * c2;
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) gv[i] = g[i] * tau;
        }
        uint64_t gx_raw;
        __nv_bfloat162* gxp2 = (__nv_bfloat162*)&gx_raw;
        gxp2[0] = __floats2bfloat162_rn(gv[0]*sc[0], gv[1]*sc[1]);
        gxp2[1] = __floats2bfloat162_rn(gv[2]*sc[2], gv[3]*sc[3]);
        *(uint64_t*)(GX + row * 128 + lane * 4) = gx_raw;
        if (GSCALE != nullptr) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) gs_acc[i] += gv[i] * x[i];
        }
    }
    if (GSCALE != nullptr) {
        __shared__ float smem[4][128];
        #pragma unroll
        for (int i = 0; i < 4; ++i) smem[warp][lane * 4 + i] = gs_acc[i];
        __syncthreads();
        if (warp == 0) {
            float* gs = GSCALE + h * 128 + lane * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float s = smem[0][lane*4+i] + smem[1][lane*4+i] + smem[2][lane*4+i] + smem[3][lane*4+i];
                atomicAdd(gs + i, s);
            }
        }
    }
}

// D=16 L2Clip (for R projections [B, T, 24, 16]): 1 thread handles 1 full head of 16 bf16 (2 x float4 = 32B)!
__global__ void l2clip_fwd_d16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const float* __restrict__ SCALE,
    const float* __restrict__ TAU,
    __nv_bfloat16* __restrict__ OUT,
    float* __restrict__ NORM_OUT,
    int64_t N_tok, int H, int64_t stride_t,
    float threshold
) {
    int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N_tok * H) return;
    int64_t t = row / H;
    int h = (int)(row - t * H);

    const uint4* xp = (const uint4*)(X + t * stride_t + h * 16);
    float v[16];
    load_bf16_u4(xp[0], v);
    load_bf16_u4(xp[1], v + 8);
    if (SCALE != nullptr) {
        const float4* sp = (const float4*)(SCALE + h * 16);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float4 sc = __ldg(sp + c);
            v[4*c+0] *= sc.x; v[4*c+1] *= sc.y; v[4*c+2] *= sc.z; v[4*c+3] *= sc.w;
        }
    }
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) sq += v[i] * v[i];
    float norm = sqrtf(sq);
    float factor = fminf(1.0f, threshold / (norm + 1e-6f));
    NORM_OUT[row] = norm;
    float tau = (TAU != nullptr) ? TAU[t] : 1.0f;

    uint4 o0, o1;
    __nv_bfloat162* op0 = (__nv_bfloat162*)&o0;
    __nv_bfloat162* op1 = (__nv_bfloat162*)&o1;
    if (TAU != nullptr) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 a = __bfloat1622float2(__floats2bfloat162_rn(v[2*i]*factor, v[2*i+1]*factor));
            op0[i] = __floats2bfloat162_rn(a.x * tau, a.y * tau);
            float2 b = __bfloat1622float2(__floats2bfloat162_rn(v[8+2*i]*factor, v[8+2*i+1]*factor));
            op1[i] = __floats2bfloat162_rn(b.x * tau, b.y * tau);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            op0[i] = __floats2bfloat162_rn(v[2*i]*factor, v[2*i+1]*factor);
            op1[i] = __floats2bfloat162_rn(v[8+2*i]*factor, v[8+2*i+1]*factor);
        }
    }
    uint4* op = (uint4*)(OUT + row * 16);
    op[0] = o0; op[1] = o1;
}

__global__ void l2clip_bwd_d16_kernel(
    const __nv_bfloat16* __restrict__ GO,
    const __nv_bfloat16* __restrict__ X,
    const float* __restrict__ SCALE,
    const float* __restrict__ TAU,
    const float* __restrict__ NORM,
    __nv_bfloat16* __restrict__ GX,
    float* __restrict__ GSCALE,
    int64_t N_tok, int H, int64_t stride_t,
    float threshold
) {
    // Grid: (chunks, H), block: 128 threads, all working on the SAME head h!
    int h = blockIdx.y;
    int tid = threadIdx.x;
    float sc[16];
    if (SCALE != nullptr) {
        const float4* sp = (const float4*)(SCALE + h * 16);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float4 sv = __ldg(sp + c);
            sc[4*c+0]=sv.x; sc[4*c+1]=sv.y; sc[4*c+2]=sv.z; sc[4*c+3]=sv.w;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) sc[i] = 1.0f;
    }
    float gs_acc[16] = {0.f};
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t t = (int64_t)blockIdx.x * blockDim.x + tid; t < N_tok; t += stride) {
        int64_t row = t * H + h;
        const uint4* xp = (const uint4*)(X + t * stride_t + h * 16);
        const uint4* gp = (const uint4*)(GO + row * 16);
        float x[16], g[16], v[16];
        load_bf16_u4(xp[0], x); load_bf16_u4(xp[1], x + 8);
        load_bf16_u4(gp[0], g); load_bf16_u4(gp[1], g + 8);
        #pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = x[i] * sc[i];
        float tau = (TAU != nullptr) ? TAU[t] : 1.0f;
        float norm = NORM[row];
        float denom = norm + 1e-6f;
        float raw_f = threshold / denom;
        bool clipped = (raw_f < 1.0f);
        float factor = clipped ? raw_f : 1.0f;
        float gv[16];
        if (clipped) {
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) dot += g[i] * v[i];
            dot *= tau;
            float c2 = (norm > 0.0f) ? (dot * factor / (denom * norm)) : 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) gv[i] = g[i] * tau * factor - v[i] * c2;
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) gv[i] = g[i] * tau;
        }
        uint4 o0, o1;
        __nv_bfloat162* op0 = (__nv_bfloat162*)&o0;
        __nv_bfloat162* op1 = (__nv_bfloat162*)&o1;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            op0[i] = __floats2bfloat162_rn(gv[2*i]*sc[2*i], gv[2*i+1]*sc[2*i+1]);
            op1[i] = __floats2bfloat162_rn(gv[8+2*i]*sc[8+2*i], gv[8+2*i+1]*sc[8+2*i+1]);
        }
        uint4* gxp = (uint4*)(GX + row * 16);
        gxp[0] = o0; gxp[1] = o1;
        if (GSCALE != nullptr) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) gs_acc[i] += gv[i] * x[i];
        }
    }
    if (GSCALE != nullptr) {
        __shared__ float smem[4][16]; // 4 warps
        int lane = tid & 31, warp = tid >> 5;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float val = gs_acc[i];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) val += __shfl_xor_sync(0xffffffff, val, off);
            if (lane == 0) smem[warp][i] = val;
        }
        __syncthreads();
        if (tid < 16) {
            float s = smem[0][tid] + smem[1][tid] + smem[2][tid] + smem[3][tid];
            atomicAdd(GSCALE + h * 16 + tid, s);
        }
    }
}

// ValueNorm (no gamma, D=128) fwd + bwd: 1 warp per head!
__global__ void value_norm_fwd_d128_kernel(
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ OUT,
    float* __restrict__ INV_RMS,
    int64_t N_rows, float eps
) {
    int64_t row = (int64_t)blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N_rows) return;
    int lane = threadIdx.x;
    uint64_t raw = *(const uint64_t*)(X + row * 128 + lane * 4);
    const __nv_bfloat162* p2 = (const __nv_bfloat162*)&raw;
    float2 f0 = __bfloat1622float2(p2[0]), f1 = __bfloat1622float2(p2[1]);
    float sq = f0.x*f0.x + f0.y*f0.y + f1.x*f1.x + f1.y*f1.y;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, off);
    float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);
    if (lane == 0) INV_RMS[row] = inv;
    uint64_t out_raw;
    __nv_bfloat162* op2 = (__nv_bfloat162*)&out_raw;
    op2[0] = __floats2bfloat162_rn(f0.x * inv, f0.y * inv);
    op2[1] = __floats2bfloat162_rn(f1.x * inv, f1.y * inv);
    *(uint64_t*)(OUT + row * 128 + lane * 4) = out_raw;
}

__global__ void value_norm_bwd_d128_kernel(
    const __nv_bfloat16* __restrict__ GO,
    const __nv_bfloat16* __restrict__ X,
    const float* __restrict__ INV_RMS,
    __nv_bfloat16* __restrict__ GX,
    int64_t N_rows
) {
    int64_t row = (int64_t)blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N_rows) return;
    int lane = threadIdx.x;
    uint64_t x_raw = *(const uint64_t*)(X + row * 128 + lane * 4);
    uint64_t g_raw = *(const uint64_t*)(GO + row * 128 + lane * 4);
    const __nv_bfloat162* xp2 = (const __nv_bfloat162*)&x_raw;
    const __nv_bfloat162* gp2 = (const __nv_bfloat162*)&g_raw;
    float2 xf0 = __bfloat1622float2(xp2[0]), xf1 = __bfloat1622float2(xp2[1]);
    float2 gf0 = __bfloat1622float2(gp2[0]), gf1 = __bfloat1622float2(gp2[1]);
    float inv = INV_RMS[row];
    float dot = gf0.x*xf0.x + gf0.y*xf0.y + gf1.x*xf1.x + gf1.y*xf1.y;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);
    float c = dot * inv * inv * inv * (1.0f / 128.0f);
    uint64_t gx_raw;
    __nv_bfloat162* gxp2 = (__nv_bfloat162*)&gx_raw;
    gxp2[0] = __floats2bfloat162_rn(gf0.x * inv - xf0.x * c, gf0.y * inv - xf0.y * c);
    gxp2[1] = __floats2bfloat162_rn(gf1.x * inv - xf1.x * c, gf1.y * inv - xf1.y * c);
    *(uint64_t*)(GX + row * 128 + lane * 4) = gx_raw;
}

// ============================================================================
// 3. Fast accumulate & close_block (eliminates Inductor 0.97-1.17 ms + Dynamo overhead)
// ============================================================================
__global__ void accumulate_f32_bf16_kernel(
    const float* __restrict__ P, const __nv_bfloat16* __restrict__ U, float* __restrict__ OUT, int64_t N8
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N8) return;
    float4 p0 = ((const float4*)P)[2*idx];
    float4 p1 = ((const float4*)P)[2*idx + 1];
    uint4 u = ((const uint4*)U)[idx];
    const __nv_bfloat162* up = (const __nv_bfloat162*)&u;
    float2 u0 = __bfloat1622float2(up[0]);
    float2 u1 = __bfloat1622float2(up[1]);
    float2 u2 = __bfloat1622float2(up[2]);
    float2 u3 = __bfloat1622float2(up[3]);
    ((float4*)OUT)[2*idx]     = make_float4(p0.x + u0.x, p0.y + u0.y, p0.z + u1.x, p0.w + u1.y);
    ((float4*)OUT)[2*idx + 1] = make_float4(p1.x + u2.x, p1.y + u2.y, p1.z + u3.x, p1.w + u3.y);
}

__global__ void accumulate_bf16_bf16_kernel(
    const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ U, float* __restrict__ OUT, int64_t N8
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N8) return;
    uint4 p = ((const uint4*)P)[idx];
    uint4 u = ((const uint4*)U)[idx];
    const __nv_bfloat162* pp = (const __nv_bfloat162*)&p;
    const __nv_bfloat162* up = (const __nv_bfloat162*)&u;
    float2 p0 = __bfloat1622float2(pp[0]), p1 = __bfloat1622float2(pp[1]), p2 = __bfloat1622float2(pp[2]), p3 = __bfloat1622float2(pp[3]);
    float2 u0 = __bfloat1622float2(up[0]), u1 = __bfloat1622float2(up[1]), u2 = __bfloat1622float2(up[2]), u3 = __bfloat1622float2(up[3]);
    ((float4*)OUT)[2*idx]     = make_float4(p0.x + u0.x, p0.y + u0.y, p1.x + u1.x, p1.y + u1.y);
    ((float4*)OUT)[2*idx + 1] = make_float4(p2.x + u2.x, p2.y + u2.y, p3.x + u3.x, p3.y + u3.y);
}

__global__ void close_block_fwd_kernel(
    const float* __restrict__ P, const __nv_bfloat16* __restrict__ U, __nv_bfloat16* __restrict__ OUT, int64_t N8
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N8) return;
    float4 p0 = ((const float4*)P)[2*idx];
    float4 p1 = ((const float4*)P)[2*idx + 1];
    uint4 u = ((const uint4*)U)[idx];
    const __nv_bfloat162* up = (const __nv_bfloat162*)&u;
    float2 u0 = __bfloat1622float2(up[0]);
    float2 u1 = __bfloat1622float2(up[1]);
    float2 u2 = __bfloat1622float2(up[2]);
    float2 u3 = __bfloat1622float2(up[3]);
    uint4 o;
    __nv_bfloat162* op = (__nv_bfloat162*)&o;
    op[0] = __floats2bfloat162_rn(p0.x + u0.x, p0.y + u0.y);
    op[1] = __floats2bfloat162_rn(p0.z + u1.x, p0.w + u1.y);
    op[2] = __floats2bfloat162_rn(p1.x + u2.x, p1.y + u2.y);
    op[3] = __floats2bfloat162_rn(p1.z + u3.x, p1.w + u3.y);
    ((uint4*)OUT)[idx] = o;
}

// ============================================================================
// 4. Register-Resident Single-Pass AttnRes (+ optional RMSNorm) for H=2304
// ============================================================================
constexpr int AR_MAX_S = 8;
constexpr int AR_MAX_Q = 4;

struct ArSrcPtrs {
    const void* ptrs[AR_MAX_S];
    bool is_bf16[AR_MAX_S];
};
struct ArGradSrcPtrs {
    void* ptrs[AR_MAX_S];
    bool is_bf16[AR_MAX_S];
};
struct ArOutPtrs {
    void* ptrs[AR_MAX_Q];
    const __nv_bfloat16* nw[AR_MAX_Q];
};
struct ArGradOutPtrs {
    const void* ptrs[AR_MAX_Q];
    const __nv_bfloat16* nw[AR_MAX_Q];
};

template <int S_CONST, int Q_CONST, bool NORM_VALS, bool DO_NORM>
__global__ void __launch_bounds__(288, 4) attnres_fwd_2304_kernel(
    ArSrcPtrs srcs,
    const float* __restrict__ Q,
    ArOutPtrs outs,
    float* __restrict__ SAVED_SCALES,
    float* __restrict__ SAVED_WEIGHTS,
    float* __restrict__ SAVED_NORM_INV,
    int64_t N, float eps
) {
    int64_t t = blockIdx.x;
    if (t >= N) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c0 = tid * 8;
    constexpr int H = 2304;
    constexpr float inv_H = 1.0f / 2304.0f;
    constexpr float rescale = 1.0f / 48.0f;
    constexpr int STRIDE_Q = 1 + Q_CONST;

    __shared__ float smem_red[9][S_CONST * STRIDE_Q];
    __shared__ float s_inv[S_CONST];
    __shared__ float s_w[Q_CONST][S_CONST];
    __shared__ float smem_norm[9][Q_CONST];

    uint4 bf16_cache[S_CONST];
    float4 fp32_last_a, fp32_last_b;
    int fp32_idx = -1;

    #pragma unroll
    for (int s = 0; s < S_CONST; ++s) {
        float x[8];
        if (srcs.is_bf16[s]) {
            uint4 v = *(const uint4*)((const __nv_bfloat16*)srcs.ptrs[s] + t * H + c0);
            bf16_cache[s] = v;
            load_bf16_u4(v, x);
        } else {
            const float* p = (const float*)srcs.ptrs[s] + t * H + c0;
            fp32_last_a = *(const float4*)p;
            fp32_last_b = *(const float4*)(p + 4);
            fp32_idx = s;
            x[0]=fp32_last_a.x; x[1]=fp32_last_a.y; x[2]=fp32_last_a.z; x[3]=fp32_last_a.w;
            x[4]=fp32_last_b.x; x[5]=fp32_last_b.y; x[6]=fp32_last_b.z; x[7]=fp32_last_b.w;
        }
        float sq = x[0]*x[0] + x[1]*x[1] + x[2]*x[2] + x[3]*x[3]
                 + x[4]*x[4] + x[5]*x[5] + x[6]*x[6] + x[7]*x[7];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, off);
        if (lane == 0) smem_red[warp][s * STRIDE_Q] = sq;

        #pragma unroll
        for (int qi = 0; qi < Q_CONST; ++qi) {
            float4 qa = __ldg((const float4*)(Q + qi * H + c0));
            float4 qb = __ldg((const float4*)(Q + qi * H + c0 + 4));
            float d = x[0]*qa.x + x[1]*qa.y + x[2]*qa.z + x[3]*qa.w
                    + x[4]*qb.x + x[5]*qb.y + x[6]*qb.z + x[7]*qb.w;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xffffffff, d, off);
            if (lane == 0) smem_red[warp][s * STRIDE_Q + 1 + qi] = d;
        }
    }
    __syncthreads();

    if (tid == 0) {
        float scores[Q_CONST][S_CONST];
        #pragma unroll
        for (int s = 0; s < S_CONST; ++s) {
            float sq = 0.0f;
            #pragma unroll
            for (int w = 0; w < 9; ++w) sq += smem_red[w][s * STRIDE_Q];
            float inv_r = rsqrtf(sq * inv_H + 1e-6f);
            s_inv[s] = inv_r;
            SAVED_SCALES[t * S_CONST + s] = inv_r;
            #pragma unroll
            for (int qi = 0; qi < Q_CONST; ++qi) {
                float d = 0.0f;
                #pragma unroll
                for (int w = 0; w < 9; ++w) d += smem_red[w][s * STRIDE_Q + 1 + qi];
                scores[qi][s] = d * inv_r * rescale;
            }
        }
        #pragma unroll
        for (int qi = 0; qi < Q_CONST; ++qi) {
            float mx = scores[qi][0];
            #pragma unroll
            for (int s = 1; s < S_CONST; ++s) mx = fmaxf(mx, scores[qi][s]);
            float sum = 0.0f;
            #pragma unroll
            for (int s = 0; s < S_CONST; ++s) {
                float e = expf(scores[qi][s] - mx);
                s_w[qi][s] = e;
                sum += e;
            }
            float inv_sum = 1.0f / sum;
            #pragma unroll
            for (int s = 0; s < S_CONST; ++s) {
                float w = s_w[qi][s] * inv_sum;
                s_w[qi][s] = w;
                SAVED_WEIGHTS[(t * Q_CONST + qi) * S_CONST + s] = w;
            }
        }
    }
    __syncthreads();

    float mix[Q_CONST][8];
    #pragma unroll
    for (int qi = 0; qi < Q_CONST; ++qi)
        #pragma unroll
        for (int i = 0; i < 8; ++i) mix[qi][i] = 0.0f;

    #pragma unroll
    for (int s = 0; s < S_CONST; ++s) {
        float x[8];
        if (srcs.is_bf16[s]) {
            load_bf16_u4(bf16_cache[s], x);
        } else if (s == fp32_idx) {
            x[0]=fp32_last_a.x; x[1]=fp32_last_a.y; x[2]=fp32_last_a.z; x[3]=fp32_last_a.w;
            x[4]=fp32_last_b.x; x[5]=fp32_last_b.y; x[6]=fp32_last_b.z; x[7]=fp32_last_b.w;
        } else {
            const float* p = (const float*)srcs.ptrs[s] + t * H + c0;
            float4 a = *(const float4*)p, b = *(const float4*)(p + 4);
            x[0]=a.x; x[1]=a.y; x[2]=a.z; x[3]=a.w; x[4]=b.x; x[5]=b.y; x[6]=b.z; x[7]=b.w;
        }
        float sv = NORM_VALS ? s_inv[s] : 1.0f;
        #pragma unroll
        for (int qi = 0; qi < Q_CONST; ++qi) {
            float coeff = s_w[qi][s] * sv;
            #pragma unroll
            for (int i = 0; i < 8; ++i) mix[qi][i] += coeff * x[i];
        }
    }

    if constexpr (DO_NORM) {
        #pragma unroll
        for (int qi = 0; qi < Q_CONST; ++qi) {
            float sq = mix[qi][0]*mix[qi][0] + mix[qi][1]*mix[qi][1] + mix[qi][2]*mix[qi][2] + mix[qi][3]*mix[qi][3]
                     + mix[qi][4]*mix[qi][4] + mix[qi][5]*mix[qi][5] + mix[qi][6]*mix[qi][6] + mix[qi][7]*mix[qi][7];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, off);
            if (lane == 0) smem_norm[warp][qi] = sq;
        }
        __syncthreads();
        if (tid < Q_CONST) {
            float sq = 0.0f;
            #pragma unroll
            for (int w = 0; w < 9; ++w) sq += smem_norm[w][tid];
            float inv_m = rsqrtf(sq * inv_H + eps);
            smem_norm[0][tid] = inv_m;
            SAVED_NORM_INV[t * Q_CONST + tid] = inv_m;
        }
        __syncthreads();
        #pragma unroll
        for (int qi = 0; qi < Q_CONST; ++qi) {
            float inv_m = smem_norm[0][qi];
            uint4 nwv = __ldg((const uint4*)(outs.nw[qi] + c0));
            const __nv_bfloat162* np2 = (const __nv_bfloat162*)&nwv;
            uint4 outv;
            __nv_bfloat162* op2 = (__nv_bfloat162*)&outv;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 nw2 = __bfloat1622float2(np2[i]);
                op2[i] = __floats2bfloat162_rn(mix[qi][2*i] * inv_m * nw2.x, mix[qi][2*i+1] * inv_m * nw2.y);
            }
            *(uint4*)((__nv_bfloat16*)outs.ptrs[qi] + t * H + c0) = outv;
        }
    } else {
        #pragma unroll
        for (int qi = 0; qi < Q_CONST; ++qi) {
            float4 a = make_float4(mix[qi][0], mix[qi][1], mix[qi][2], mix[qi][3]);
            float4 b = make_float4(mix[qi][4], mix[qi][5], mix[qi][6], mix[qi][7]);
            *(float4*)((float*)outs.ptrs[qi] + t * H + c0) = a;
            *(float4*)((float*)outs.ptrs[qi] + t * H + c0 + 4) = b;
        }
    }
}

template <int S_CONST, int Q_CONST, bool NORM_VALS, bool DO_NORM>
__global__ void __launch_bounds__(288, 2) attnres_bwd_2304_kernel(
    ArSrcPtrs srcs,
    const float* __restrict__ Q,
    ArGradOutPtrs gouts,
    const float* __restrict__ SAVED_SCALES,
    const float* __restrict__ SAVED_WEIGHTS,
    const float* __restrict__ SAVED_NORM_INV,
    ArGradSrcPtrs gsrcs,
    float* __restrict__ GQ,
    float* __restrict__ GNW,
    int64_t N
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c0 = tid * 8;
    constexpr int H = 2304;
    constexpr float inv_H = 1.0f / 2304.0f;
    constexpr float rescale = 1.0f / 48.0f;

    extern __shared__ float dyn_acc[];
    float* gq_smem = dyn_acc;
    float* gnw_smem = dyn_acc + Q_CONST * H;

    #pragma unroll
    for (int qi = 0; qi < Q_CONST; ++qi) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            gq_smem[qi * H + c0 + i] = 0.0f;
            if constexpr (DO_NORM) gnw_smem[qi * H + c0 + i] = 0.0f;
        }
    }

    __shared__ float smem_norm[9][Q_CONST];
    __shared__ float smem_dw[9][Q_CONST * S_CONST * 2];
    __shared__ float s_dscore[Q_CONST][S_CONST];
    __shared__ float s_dinv_coeff[S_CONST];

    for (int64_t t = blockIdx.x; t < N; t += gridDim.x) {
        float s_inv[S_CONST];
        #pragma unroll
        for (int s = 0; s < S_CONST; ++s) s_inv[s] = SAVED_SCALES[t * S_CONST + s];
        float s_w[Q_CONST][S_CONST];
        #pragma unroll
        for (int qi = 0; qi < Q_CONST; ++qi)
            #pragma unroll
            for (int s = 0; s < S_CONST; ++s) s_w[qi][s] = SAVED_WEIGHTS[(t * Q_CONST + qi) * S_CONST + s];

        uint4 bf16_cache[S_CONST];
        float4 fp32_last_a, fp32_last_b;
        int fp32_idx = -1;
        float dmix[Q_CONST][8];
        if constexpr (DO_NORM) {
            #pragma unroll
            for (int qi = 0; qi < Q_CONST; ++qi)
                #pragma unroll
                for (int i = 0; i < 8; ++i) dmix[qi][i] = 0.0f;
        }

        #pragma unroll
        for (int s = 0; s < S_CONST; ++s) {
            float x[8];
            if (srcs.is_bf16[s]) {
                uint4 v = *(const uint4*)((const __nv_bfloat16*)srcs.ptrs[s] + t * H + c0);
                bf16_cache[s] = v;
                if constexpr (DO_NORM) load_bf16_u4(v, x);
            } else {
                const float* p = (const float*)srcs.ptrs[s] + t * H + c0;
                float4 a = *(const float4*)p, b = *(const float4*)(p + 4);
                fp32_idx = s; fp32_last_a = a; fp32_last_b = b;
                if constexpr (DO_NORM) {
                    x[0]=a.x; x[1]=a.y; x[2]=a.z; x[3]=a.w;
                    x[4]=b.x; x[5]=b.y; x[6]=b.z; x[7]=b.w;
                }
            }
            if constexpr (DO_NORM) {
                float sv = NORM_VALS ? s_inv[s] : 1.0f;
                #pragma unroll
                for (int qi = 0; qi < Q_CONST; ++qi) {
                    float coeff = s_w[qi][s] * sv;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) dmix[qi][i] += coeff * x[i];
                }
            }
        }

        if constexpr (DO_NORM) {
            #pragma unroll
            for (int qi = 0; qi < Q_CONST; ++qi) {
                float im = SAVED_NORM_INV[t * Q_CONST + qi];
                uint4 gv = *(const uint4*)((const __nv_bfloat16*)gouts.ptrs[qi] + t * H + c0);
                uint4 nwv = __ldg((const uint4*)(gouts.nw[qi] + c0));
                float go[8], nw[8];
                load_bf16_u4(gv, go);
                load_bf16_u4(nwv, nw);
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    gnw_smem[qi * H + c0 + i] += go[i] * dmix[qi][i] * im;
                    dot += go[i] * nw[i] * dmix[qi][i];
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);
                if (lane == 0) smem_norm[warp][qi] = dot;
            }
            __syncthreads();
            if (tid < Q_CONST) {
                float dot = 0.0f;
                #pragma unroll
                for (int w = 0; w < 9; ++w) dot += smem_norm[w][tid];
                float im = SAVED_NORM_INV[t * Q_CONST + tid];
                smem_norm[0][tid] = dot * im * im * im * inv_H;
            }
            __syncthreads();
            #pragma unroll
            for (int qi = 0; qi < Q_CONST; ++qi) {
                float c_norm = smem_norm[0][qi];
                float im = SAVED_NORM_INV[t * Q_CONST + qi];
                uint4 gv = *(const uint4*)((const __nv_bfloat16*)gouts.ptrs[qi] + t * H + c0);
                uint4 nwv = __ldg((const uint4*)(gouts.nw[qi] + c0));
                float go[8], nw[8];
                load_bf16_u4(gv, go);
                load_bf16_u4(nwv, nw);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dmix[qi][i] = go[i] * nw[i] * im - dmix[qi][i] * c_norm;
                }
            }
        } else {
            #pragma unroll
            for (int qi = 0; qi < Q_CONST; ++qi) {
                const float* gp = (const float*)gouts.ptrs[qi] + t * H + c0;
                float4 a = *(const float4*)gp;
                float4 b = *(const float4*)(gp + 4);
                dmix[qi][0]=a.x; dmix[qi][1]=a.y; dmix[qi][2]=a.z; dmix[qi][3]=a.w;
                dmix[qi][4]=b.x; dmix[qi][5]=b.y; dmix[qi][6]=b.z; dmix[qi][7]=b.w;
            }
        }

        #pragma unroll
        for (int s = 0; s < S_CONST; ++s) {
            float x[8];
            if (srcs.is_bf16[s]) {
                load_bf16_u4(bf16_cache[s], x);
            } else if (s == fp32_idx) {
                x[0]=fp32_last_a.x; x[1]=fp32_last_a.y; x[2]=fp32_last_a.z; x[3]=fp32_last_a.w;
                x[4]=fp32_last_b.x; x[5]=fp32_last_b.y; x[6]=fp32_last_b.z; x[7]=fp32_last_b.w;
            } else {
                const float* p = (const float*)srcs.ptrs[s] + t * H + c0;
                float4 a = *(const float4*)p, b = *(const float4*)(p + 4);
                x[0]=a.x; x[1]=a.y; x[2]=a.z; x[3]=a.w; x[4]=b.x; x[5]=b.y; x[6]=b.z; x[7]=b.w;
            }
            #pragma unroll
            for (int qi = 0; qi < Q_CONST; ++qi) {
                float4 qa = __ldg((const float4*)(Q + qi * H + c0));
                float4 qb = __ldg((const float4*)(Q + qi * H + c0 + 4));
                float d1 = dmix[qi][0]*x[0] + dmix[qi][1]*x[1] + dmix[qi][2]*x[2] + dmix[qi][3]*x[3]
                         + dmix[qi][4]*x[4] + dmix[qi][5]*x[5] + dmix[qi][6]*x[6] + dmix[qi][7]*x[7];
                float d2 = qa.x*x[0] + qa.y*x[1] + qa.z*x[2] + qa.w*x[3]
                         + qb.x*x[4] + qb.y*x[5] + qb.z*x[6] + qb.w*x[7];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    d1 += __shfl_xor_sync(0xffffffff, d1, off);
                    d2 += __shfl_xor_sync(0xffffffff, d2, off);
                }
                if (lane == 0) {
                    int idx = (qi * S_CONST + s) * 2;
                    smem_dw[warp][idx] = d1;
                    smem_dw[warp][idx + 1] = d2;
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            float dw_raw[Q_CONST][S_CONST];
            float dot_xq[Q_CONST][S_CONST];
            #pragma unroll
            for (int qi = 0; qi < Q_CONST; ++qi) {
                float dot_w = 0.0f;
                #pragma unroll
                for (int s = 0; s < S_CONST; ++s) {
                    int idx = (qi * S_CONST + s) * 2;
                    float r1 = 0.0f, r2 = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < 9; ++w) {
                        r1 += smem_dw[w][idx];
                        r2 += smem_dw[w][idx + 1];
                    }
                    dw_raw[qi][s] = r1;
                    dot_xq[qi][s] = r2;
                    float dw = r1 * (NORM_VALS ? s_inv[s] : 1.0f);
                    dot_w += s_w[qi][s] * dw;
                }
                #pragma unroll
                for (int s = 0; s < S_CONST; ++s) {
                    float dw = dw_raw[qi][s] * (NORM_VALS ? s_inv[s] : 1.0f);
                    s_dscore[qi][s] = s_w[qi][s] * (dw - dot_w) * rescale;
                }
            }
            #pragma unroll
            for (int s = 0; s < S_CONST; ++s) {
                float dinv = 0.0f;
                #pragma unroll
                for (int qi = 0; qi < Q_CONST; ++qi) {
                    dinv += s_dscore[qi][s] * dot_xq[qi][s];
                    if constexpr (NORM_VALS) dinv += dw_raw[qi][s] * s_w[qi][s];
                }
                float ir = s_inv[s];
                s_dinv_coeff[s] = dinv * ir * ir * ir * inv_H;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int s = 0; s < S_CONST; ++s) {
            float x[8];
            if (srcs.is_bf16[s]) {
                load_bf16_u4(bf16_cache[s], x);
            } else if (s == fp32_idx) {
                x[0]=fp32_last_a.x; x[1]=fp32_last_a.y; x[2]=fp32_last_a.z; x[3]=fp32_last_a.w;
                x[4]=fp32_last_b.x; x[5]=fp32_last_b.y; x[6]=fp32_last_b.z; x[7]=fp32_last_b.w;
            } else {
                const float* p = (const float*)srcs.ptrs[s] + t * H + c0;
                float4 a = *(const float4*)p, b = *(const float4*)(p + 4);
                x[0]=a.x; x[1]=a.y; x[2]=a.z; x[3]=a.w; x[4]=b.x; x[5]=b.y; x[6]=b.z; x[7]=b.w;
            }
            float ir = s_inv[s];
            float sv = NORM_VALS ? ir : 1.0f;
            float neg_c = -s_dinv_coeff[s];
            float ds[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) ds[i] = neg_c * x[i];

            #pragma unroll
            for (int qi = 0; qi < Q_CONST; ++qi) {
                float cw = s_w[qi][s] * sv;
                float cq = s_dscore[qi][s] * ir;
                float4 qa = __ldg((const float4*)(Q + qi * H + c0));
                float4 qb = __ldg((const float4*)(Q + qi * H + c0 + 4));
                ds[0] += cw * dmix[qi][0] + cq * qa.x;
                ds[1] += cw * dmix[qi][1] + cq * qa.y;
                ds[2] += cw * dmix[qi][2] + cq * qa.z;
                ds[3] += cw * dmix[qi][3] + cq * qa.w;
                ds[4] += cw * dmix[qi][4] + cq * qb.x;
                ds[5] += cw * dmix[qi][5] + cq * qb.y;
                ds[6] += cw * dmix[qi][6] + cq * qb.z;
                ds[7] += cw * dmix[qi][7] + cq * qb.w;
                #pragma unroll
                for (int i = 0; i < 8; ++i) gq_smem[qi * H + c0 + i] += cq * x[i];
            }
            if (gsrcs.is_bf16[s]) {
                uint4 ov;
                __nv_bfloat162* op2 = (__nv_bfloat162*)&ov;
                #pragma unroll
                for (int i = 0; i < 4; ++i) op2[i] = __floats2bfloat162_rn(ds[2*i], ds[2*i+1]);
                *(uint4*)((__nv_bfloat16*)gsrcs.ptrs[s] + t * H + c0) = ov;
            } else {
                float4 a = make_float4(ds[0], ds[1], ds[2], ds[3]);
                float4 b = make_float4(ds[4], ds[5], ds[6], ds[7]);
                *(float4*)((float*)gsrcs.ptrs[s] + t * H + c0) = a;
                *(float4*)((float*)gsrcs.ptrs[s] + t * H + c0 + 4) = b;
            }
        }
    }

    #pragma unroll
    for (int qi = 0; qi < Q_CONST; ++qi) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            atomicAdd(GQ + qi * H + c0 + i, gq_smem[qi * H + c0 + i]);
            if constexpr (DO_NORM) atomicAdd(GNW + qi * H + c0 + i, gnw_smem[qi * H + c0 + i]);
        }
    }
}

// ============================================================================
// C++ Dispatch Wrappers
// ============================================================================
void l2clip_fwd(
    torch::Tensor X, c10::optional<torch::Tensor> SCALE, c10::optional<torch::Tensor> TAU,
    torch::Tensor OUT, torch::Tensor NORM, double thr
) {
    int64_t N = X.size(0) * X.size(1);
    int H = (int)X.size(2);
    int D = (int)X.size(3);
    auto st = c10::cuda::getCurrentCUDAStream();
    const float* sc = SCALE.has_value() ? SCALE->data_ptr<float>() : nullptr;
    const float* tau = TAU.has_value() ? TAU->data_ptr<float>() : nullptr;
    if (D == 128) {
        dim3 block(32, 4);
        int blocks = (int)((N * H + 3) / 4);
        l2clip_fwd_d128_kernel<<<blocks, block, 0, st>>>(
            (const __nv_bfloat16*)X.data_ptr(), sc, tau,
            (__nv_bfloat16*)OUT.data_ptr(), NORM.data_ptr<float>(),
            N, H, X.stride(1), (float)thr);
    } else if (D == 16) {
        int threads = 256;
        int blocks = (int)((N * H + threads - 1) / threads);
        l2clip_fwd_d16_kernel<<<blocks, threads, 0, st>>>(
            (const __nv_bfloat16*)X.data_ptr(), sc, tau,
            (__nv_bfloat16*)OUT.data_ptr(), NORM.data_ptr<float>(),
            N, H, X.stride(1), (float)thr);
    }
}

void l2clip_bwd(
    torch::Tensor GO, torch::Tensor X, c10::optional<torch::Tensor> SCALE, c10::optional<torch::Tensor> TAU,
    torch::Tensor NORM, torch::Tensor GX, c10::optional<torch::Tensor> GSCALE, double thr
) {
    int64_t N = X.size(0) * X.size(1);
    int H = (int)X.size(2);
    int D = (int)X.size(3);
    auto st = c10::cuda::getCurrentCUDAStream();
    const float* sc = SCALE.has_value() ? SCALE->data_ptr<float>() : nullptr;
    const float* tau = TAU.has_value() ? TAU->data_ptr<float>() : nullptr;
    float* gsc = GSCALE.has_value() ? GSCALE->data_ptr<float>() : nullptr;
    if (D == 128) {
        dim3 block(32, 4);
        int chunks = min((int)((N + 3) / 4), 128);
        dim3 grid(chunks, H);
        l2clip_bwd_d128_kernel<<<grid, block, 0, st>>>(
            (const __nv_bfloat16*)GO.data_ptr(), (const __nv_bfloat16*)X.data_ptr(),
            sc, tau, NORM.data_ptr<float>(), (__nv_bfloat16*)GX.data_ptr(), gsc,
            N, H, X.stride(1), (float)thr);
    } else if (D == 16) {
        int chunks = min((int)((N + 127) / 128), 64);
        dim3 grid(chunks, H);
        l2clip_bwd_d16_kernel<<<grid, 128, 0, st>>>(
            (const __nv_bfloat16*)GO.data_ptr(), (const __nv_bfloat16*)X.data_ptr(),
            sc, tau, NORM.data_ptr<float>(), (__nv_bfloat16*)GX.data_ptr(), gsc,
            N, H, X.stride(1), (float)thr);
    }
}

void value_norm_fwd(torch::Tensor X, torch::Tensor OUT, torch::Tensor INV_RMS, double eps) {
    int64_t N_rows = X.numel() / 128;
    dim3 block(32, 4);
    int blocks = (int)((N_rows + 3) / 4);
    value_norm_fwd_d128_kernel<<<blocks, block, 0, c10::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)X.data_ptr(), (__nv_bfloat16*)OUT.data_ptr(), INV_RMS.data_ptr<float>(), N_rows, (float)eps);
}

void value_norm_bwd(torch::Tensor GO, torch::Tensor X, torch::Tensor INV_RMS, torch::Tensor GX) {
    int64_t N_rows = X.numel() / 128;
    dim3 block(32, 4);
    int blocks = (int)((N_rows + 3) / 4);
    value_norm_bwd_d128_kernel<<<blocks, block, 0, c10::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)GO.data_ptr(), (const __nv_bfloat16*)X.data_ptr(),
        INV_RMS.data_ptr<float>(), (__nv_bfloat16*)GX.data_ptr(), N_rows);
}

void accumulate_fwd(torch::Tensor P, torch::Tensor U, torch::Tensor OUT) {
    int64_t N8 = OUT.numel() / 8;
    int blocks = (int)((N8 + 255) / 256);
    auto st = c10::cuda::getCurrentCUDAStream();
    if (P.scalar_type() == torch::kFloat32) {
        accumulate_f32_bf16_kernel<<<blocks, 256, 0, st>>>(
            P.data_ptr<float>(), (const __nv_bfloat16*)U.data_ptr(), OUT.data_ptr<float>(), N8);
    } else {
        accumulate_bf16_bf16_kernel<<<blocks, 256, 0, st>>>(
            (const __nv_bfloat16*)P.data_ptr(), (const __nv_bfloat16*)U.data_ptr(), OUT.data_ptr<float>(), N8);
    }
}

void close_block_fwd(torch::Tensor P, torch::Tensor U, torch::Tensor OUT) {
    int64_t N8 = OUT.numel() / 8;
    int blocks = (int)((N8 + 255) / 256);
    close_block_fwd_kernel<<<blocks, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
        P.data_ptr<float>(), (const __nv_bfloat16*)U.data_ptr(), (__nv_bfloat16*)OUT.data_ptr(), N8);
}

template <int S_CONST, int Q_CONST, bool NORM_VALS, bool DO_NORM>
static void _launch_ar_fwd(
    ArSrcPtrs sp, const float* Q, ArOutPtrs op,
    float* ss, float* sw, float* sni, int64_t N, float eps, cudaStream_t st
) {
    attnres_fwd_2304_kernel<S_CONST, Q_CONST, NORM_VALS, DO_NORM><<<(int)N, 288, 0, st>>>(
        sp, Q, op, ss, sw, sni, N, eps);
}

template <int S_CONST, int Q_CONST, bool NORM_VALS, bool DO_NORM>
static void _launch_ar_bwd(
    ArSrcPtrs sp, const float* Q, ArGradOutPtrs gop,
    const float* ss, const float* sw, const float* sni,
    ArGradSrcPtrs gsp, float* gQ, float* gNW, int64_t N, cudaStream_t st
) {
    size_t sm = (DO_NORM ? 2 : 1) * Q_CONST * 2304 * sizeof(float);
    if (sm > 48000) {
        cudaFuncSetAttribute(attnres_bwd_2304_kernel<S_CONST, Q_CONST, NORM_VALS, DO_NORM>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
    }
    int ctas = min((int)N, 592);
    attnres_bwd_2304_kernel<S_CONST, Q_CONST, NORM_VALS, DO_NORM><<<ctas, 288, sm, st>>>(
        sp, Q, gop, ss, sw, sni, gsp, gQ, gNW, N);
}

#define DISPATCH_AR_SQ(S_VAL, Q_VAL, FN, ...) \
    if (norm_values) { \
        if (do_norm) FN<S_VAL, Q_VAL, true, true>(__VA_ARGS__); \
        else         FN<S_VAL, Q_VAL, true, false>(__VA_ARGS__); \
    } else { \
        if (do_norm) FN<S_VAL, Q_VAL, false, true>(__VA_ARGS__); \
        else         FN<S_VAL, Q_VAL, false, false>(__VA_ARGS__); \
    }

#define DISPATCH_AR_S(S_VAL, FN, ...) \
    switch (num_q) { \
        case 1: DISPATCH_AR_SQ(S_VAL, 1, FN, __VA_ARGS__); break; \
        case 3: DISPATCH_AR_SQ(S_VAL, 3, FN, __VA_ARGS__); break; \
        case 4: DISPATCH_AR_SQ(S_VAL, 4, FN, __VA_ARGS__); break; \
        default: break; \
    }

void attnres_fwd_2304(
    std::vector<torch::Tensor> sources, torch::Tensor Q,
    std::vector<torch::Tensor> outs, std::vector<torch::Tensor> nws,
    torch::Tensor saved_scales, torch::Tensor saved_weights, torch::Tensor saved_norm_inv,
    bool norm_values, bool do_norm, double eps
) {
    int S = (int)sources.size();
    int num_q = (int)Q.size(0);
    int64_t N = sources[0].numel() / 2304;
    if (N == 0) return;
    ArSrcPtrs sp;
    for (int s = 0; s < S; ++s) {
        sp.ptrs[s] = sources[s].data_ptr();
        sp.is_bf16[s] = (sources[s].scalar_type() == torch::kBFloat16);
    }
    ArOutPtrs op;
    for (int qi = 0; qi < num_q; ++qi) {
        op.ptrs[qi] = outs[qi].data_ptr();
        op.nw[qi] = do_norm ? (const __nv_bfloat16*)nws[qi].data_ptr() : nullptr;
    }
    auto st = c10::cuda::getCurrentCUDAStream();
    float* sni = do_norm ? saved_norm_inv.data_ptr<float>() : nullptr;
    switch (S) {
        case 1: DISPATCH_AR_S(1, _launch_ar_fwd, sp, Q.data_ptr<float>(), op, saved_scales.data_ptr<float>(), saved_weights.data_ptr<float>(), sni, N, (float)eps, st); break;
        case 2: DISPATCH_AR_S(2, _launch_ar_fwd, sp, Q.data_ptr<float>(), op, saved_scales.data_ptr<float>(), saved_weights.data_ptr<float>(), sni, N, (float)eps, st); break;
        case 3: DISPATCH_AR_S(3, _launch_ar_fwd, sp, Q.data_ptr<float>(), op, saved_scales.data_ptr<float>(), saved_weights.data_ptr<float>(), sni, N, (float)eps, st); break;
        case 4: DISPATCH_AR_S(4, _launch_ar_fwd, sp, Q.data_ptr<float>(), op, saved_scales.data_ptr<float>(), saved_weights.data_ptr<float>(), sni, N, (float)eps, st); break;
        case 5: DISPATCH_AR_S(5, _launch_ar_fwd, sp, Q.data_ptr<float>(), op, saved_scales.data_ptr<float>(), saved_weights.data_ptr<float>(), sni, N, (float)eps, st); break;
        case 6: DISPATCH_AR_S(6, _launch_ar_fwd, sp, Q.data_ptr<float>(), op, saved_scales.data_ptr<float>(), saved_weights.data_ptr<float>(), sni, N, (float)eps, st); break;
        default: break;
    }
}

void attnres_bwd_2304(
    std::vector<torch::Tensor> sources, torch::Tensor Q,
    std::vector<torch::Tensor> gouts, std::vector<torch::Tensor> nws,
    torch::Tensor saved_scales, torch::Tensor saved_weights, torch::Tensor saved_norm_inv,
    std::vector<torch::Tensor> gsrcs, torch::Tensor gQ, torch::Tensor gNW,
    bool norm_values, bool do_norm
) {
    int S = (int)sources.size();
    int num_q = (int)Q.size(0);
    int64_t N = sources[0].numel() / 2304;
    if (N == 0) return;
    ArSrcPtrs sp;
    ArGradSrcPtrs gsp;
    for (int s = 0; s < S; ++s) {
        sp.ptrs[s] = sources[s].data_ptr();
        sp.is_bf16[s] = (sources[s].scalar_type() == torch::kBFloat16);
        gsp.ptrs[s] = gsrcs[s].data_ptr();
        gsp.is_bf16[s] = (gsrcs[s].scalar_type() == torch::kBFloat16);
    }
    ArGradOutPtrs gop;
    for (int qi = 0; qi < num_q; ++qi) {
        gop.ptrs[qi] = gouts[qi].data_ptr();
        gop.nw[qi] = do_norm ? (const __nv_bfloat16*)nws[qi].data_ptr() : nullptr;
    }
    auto st = c10::cuda::getCurrentCUDAStream();
    const float* sni = do_norm ? saved_norm_inv.data_ptr<float>() : nullptr;
    float* gnw_ptr = do_norm ? gNW.data_ptr<float>() : nullptr;
    switch (S) {
        case 1: DISPATCH_AR_S(1, _launch_ar_bwd, sp, Q.data_ptr<float>(), gop, saved_scales.data_ptr<float>(), saved_weights.data_ptr<float>(), sni, gsp, gQ.data_ptr<float>(), gnw_ptr, N, st); break;
        case 2: DISPATCH_AR_S(2, _launch_ar_bwd, sp, Q.data_ptr<float>(), gop, saved_scales.data_ptr<float>(), saved_weights.data_ptr<float>(), sni, gsp, gQ.data_ptr<float>(), gnw_ptr, N, st); break;
        case 3: DISPATCH_AR_S(3, _launch_ar_bwd, sp, Q.data_ptr<float>(), gop, saved_scales.data_ptr<float>(), saved_weights.data_ptr<float>(), sni, gsp, gQ.data_ptr<float>(), gnw_ptr, N, st); break;
        case 4: DISPATCH_AR_S(4, _launch_ar_bwd, sp, Q.data_ptr<float>(), gop, saved_scales.data_ptr<float>(), saved_weights.data_ptr<float>(), sni, gsp, gQ.data_ptr<float>(), gnw_ptr, N, st); break;
        case 5: DISPATCH_AR_S(5, _launch_ar_bwd, sp, Q.data_ptr<float>(), gop, saved_scales.data_ptr<float>(), saved_weights.data_ptr<float>(), sni, gsp, gQ.data_ptr<float>(), gnw_ptr, N, st); break;
        case 6: DISPATCH_AR_S(6, _launch_ar_bwd, sp, Q.data_ptr<float>(), gop, saved_scales.data_ptr<float>(), saved_weights.data_ptr<float>(), sni, gsp, gQ.data_ptr<float>(), gnw_ptr, N, st); break;
        default: break;
    }
}
// ============================================================================
// 5. Online-Softmax Softcapped Cross-Entropy + BF16 Logit Gradient (SM100 HW tanh)
// ============================================================================
__global__ void __launch_bounds__(512, 2) softcap_ce_grad_bf16_kernel(
    const float* __restrict__ LOGITS,
    const int64_t* __restrict__ TARGETS,
    float* __restrict__ LOSSES,
    __nv_bfloat16* __restrict__ GRAD,
    int T, int V_pad, int usable, float softcap, float inv_softcap
) {
    int row = blockIdx.x;
    if (row >= T) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr float LOG2E = 1.4426950408889634f;

    const float* row_logits = LOGITS + (int64_t)row * V_pad;
    __nv_bfloat16* row_grad = GRAD + (int64_t)row * V_pad;
    const int64_t target = TARGETS[row];
    const int usable4 = usable >> 2;

    float m = -1e30f;
    float l = 0.0f;

    for (int idx = tid; idx < usable4; idx += 512) {
        float4 v = ((const float4*)row_logits)[idx];
        float c0 = softcap * hw_tanh_f32(v.x * inv_softcap);
        float c1 = softcap * hw_tanh_f32(v.y * inv_softcap);
        float c2 = softcap * hw_tanh_f32(v.z * inv_softcap);
        float c3 = softcap * hw_tanh_f32(v.w * inv_softcap);
        float m_loc = fmaxf(fmaxf(c0, c1), fmaxf(c2, c3));
        if (m_loc > m) {
            l *= exp2f((m - m_loc) * LOG2E);
            m = m_loc;
        }
        l += exp2f((c0 - m) * LOG2E) + exp2f((c1 - m) * LOG2E)
           + exp2f((c2 - m) * LOG2E) + exp2f((c3 - m) * LOG2E);
    }
    int tail_start = usable4 << 2;
    if (tid == 0 && tail_start < usable) {
        for (int col = tail_start; col < usable; ++col) {
            float c = softcap * hw_tanh_f32(row_logits[col] * inv_softcap);
            if (c > m) { l *= exp2f((m - c) * LOG2E); m = c; }
            l += exp2f((c - m) * LOG2E);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_xor_sync(0xffffffff, m, off);
        float ol = __shfl_xor_sync(0xffffffff, l, off);
        float nm = fmaxf(m, om);
        l = l * exp2f((m - nm) * LOG2E) + ol * exp2f((om - nm) * LOG2E);
        m = nm;
    }
    __shared__ float sm_m[16];
    __shared__ float sm_l[16];
    if (lane == 0) { sm_m[warp] = m; sm_l[warp] = l; }
    __syncthreads();
    if (warp == 0) {
        float wm = (lane < 16) ? sm_m[lane] : -1e30f;
        float wl = (lane < 16) ? sm_l[lane] : 0.0f;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            float om = __shfl_xor_sync(0xffffffff, wm, off);
            float ol = __shfl_xor_sync(0xffffffff, wl, off);
            float nm = fmaxf(wm, om);
            wl = wl * exp2f((wm - nm) * LOG2E) + ol * exp2f((om - nm) * LOG2E);
            wm = nm;
        }
        if (lane == 0) {
            sm_m[0] = wm;
            sm_l[0] = 1.0f / wl;
            float lse = wm + logf(wl);
            float tgt_c = softcap * hw_tanh_f32(row_logits[target] * inv_softcap);
            LOSSES[row] = lse - tgt_c;
        }
    }
    __syncthreads();
    float gm = sm_m[0];
    float inv_l = sm_l[0];

    for (int idx = tid; idx < usable4; idx += 512) {
        float4 v = ((const float4*)row_logits)[idx];
        float s0 = hw_tanh_f32(v.x * inv_softcap);
        float s1 = hw_tanh_f32(v.y * inv_softcap);
        float s2 = hw_tanh_f32(v.z * inv_softcap);
        float s3 = hw_tanh_f32(v.w * inv_softcap);
        float p0 = exp2f((softcap * s0 - gm) * LOG2E) * inv_l;
        float p1 = exp2f((softcap * s1 - gm) * LOG2E) * inv_l;
        float p2 = exp2f((softcap * s2 - gm) * LOG2E) * inv_l;
        float p3 = exp2f((softcap * s3 - gm) * LOG2E) * inv_l;
        int col = idx << 2;
        if (target >= col && target < col + 4) {
            int r = (int)(target - col);
            if (r == 0) p0 -= 1.0f;
            else if (r == 1) p1 -= 1.0f;
            else if (r == 2) p2 -= 1.0f;
            else p3 -= 1.0f;
        }
        uint64_t out_raw;
        __nv_bfloat162* op2 = (__nv_bfloat162*)&out_raw;
        op2[0] = __floats2bfloat162_rn(p0 * (1.0f - s0 * s0), p1 * (1.0f - s1 * s1));
        op2[1] = __floats2bfloat162_rn(p2 * (1.0f - s2 * s2), p3 * (1.0f - s3 * s3));
        ((uint64_t*)row_grad)[idx] = out_raw;
    }
    for (int col = tail_start + tid; col < V_pad; col += 512) {
        if (col < usable) {
            float s = hw_tanh_f32(row_logits[col] * inv_softcap);
            float p = exp2f((softcap * s - gm) * LOG2E) * inv_l;
            if (col == target) p -= 1.0f;
            row_grad[col] = __float2bfloat16(p * (1.0f - s * s));
        } else {
            row_grad[col] = __float2bfloat16(0.0f);
        }
    }
}

void softcap_ce_grad_bf16(
    torch::Tensor logits, torch::Tensor targets, torch::Tensor losses, torch::Tensor grad,
    double softcap, int usable
) {
    int T = (int)logits.size(0);
    int V_pad = (int)logits.size(1);
    if (T == 0 || V_pad == 0) return;
    softcap_ce_grad_bf16_kernel<<<T, 512, 0, c10::cuda::getCurrentCUDAStream()>>>(
        logits.data_ptr<float>(), targets.data_ptr<int64_t>(),
        losses.data_ptr<float>(), (__nv_bfloat16*)grad.data_ptr(),
        T, V_pad, usable, (float)softcap, (float)(1.0 / softcap)
    );
}

// ============================================================================
// 6. Wave 6-D: Zero-Atomic Token-Centric SM100 MoE Permute / Gather / Reduce
// ============================================================================
__global__ void moe_build_inv_map_and_token_ids_kernel(
    const int64_t* __restrict__ sorted_pos,
    int32_t* __restrict__ inv_idx,
    int32_t* __restrict__ sorted_token_ids,
    int64_t M,
    int topk
) {
    int64_t r = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r < M) {
        int64_t pos = sorted_pos[r];
        inv_idx[pos] = (int32_t)r;
        sorted_token_ids[r] = (int32_t)(pos / topk);
    }
}

void moe_build_inv_map_and_token_ids(
    torch::Tensor sorted_pos,
    torch::Tensor inv_idx,
    torch::Tensor sorted_token_ids,
    int topk
) {
    const int64_t M = sorted_pos.size(0);
    if (M == 0) return;
    const int threads = 256;
    const int blocks = (int)((M + threads - 1) / threads);
    moe_build_inv_map_and_token_ids_kernel<<<blocks, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        sorted_pos.data_ptr<int64_t>(),
        inv_idx.data_ptr<int32_t>(),
        sorted_token_ids.data_ptr<int32_t>(),
        M,
        topk
    );
}

__global__ void __launch_bounds__(512, 2) moe_row_gather_bf16_kernel(
    const uint4* __restrict__ x,
    const int32_t* __restrict__ row_ids,
    uint4* __restrict__ out,
    int64_t M,
    int H8
) {
    const int64_t r = (int64_t)blockIdx.x;
    if (r >= M) return;
    const int64_t src_row = (int64_t)row_ids[r];
    const uint4* src_ptr = x + src_row * (int64_t)H8;
    uint4* dst_ptr = out + r * (int64_t)H8;
    for (int c = threadIdx.x; c < H8; c += blockDim.x) {
        dst_ptr[c] = src_ptr[c];
    }
}

void moe_row_gather_bf16(
    torch::Tensor x,
    torch::Tensor row_ids,
    torch::Tensor out
) {
    const int64_t M = row_ids.size(0);
    const int H = (int)x.size(1);
    if (M == 0 || H == 0) return;
    const int H8 = H >> 3;
    const int threads = (H8 <= 512 && (H8 & 31) == 0) ? H8 : 256;
    moe_row_gather_bf16_kernel<<<(unsigned int)M, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        (const uint4*)x.data_ptr(),
        row_ids.data_ptr<int32_t>(),
        (uint4*)out.data_ptr(),
        M,
        H8
    );
}

__global__ void __launch_bounds__(512, 2) moe_token_centric_reduce_bf16_kernel(
    const uint4* __restrict__ src,
    const int32_t* __restrict__ inv_idx,
    uint4* __restrict__ out,
    int64_t N,
    int topk,
    int H8
) {
    const int64_t t = (int64_t)blockIdx.x;
    if (t >= N) return;
    __shared__ int32_t s_valid[32];
    __shared__ int32_t s_cnt;
    if (threadIdx.x == 0) {
        const int32_t* row_inv = inv_idx + t * (int64_t)topk;
        int cnt = 0;
        #pragma unroll 8
        for (int k = 0; k < topk; ++k) {
            int32_t r = row_inv[k];
            if (r >= 0) {
                s_valid[cnt++] = r;
            }
        }
        s_cnt = cnt;
    }
    __syncthreads();
    const int cnt = s_cnt;
    uint4* dst_ptr = out + t * (int64_t)H8;
    if (cnt == 0) {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int c = threadIdx.x; c < H8; c += blockDim.x) {
            dst_ptr[c] = z;
        }
        return;
    }
    if (cnt == 1) {
        const uint4* src_ptr = src + (int64_t)s_valid[0] * (int64_t)H8;
        for (int c = threadIdx.x; c < H8; c += blockDim.x) {
            dst_ptr[c] = src_ptr[c];
        }
        return;
    }
    for (int c = threadIdx.x; c < H8; c += blockDim.x) {
        float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
        float acc4 = 0.f, acc5 = 0.f, acc6 = 0.f, acc7 = 0.f;
        for (int i = 0; i < cnt; ++i) {
            uint4 v = src[(int64_t)s_valid[i] * (int64_t)H8 + c];
            const __nv_bfloat162* p2 = (const __nv_bfloat162*)&v;
            float2 f0 = __bfloat1622float2(p2[0]);
            float2 f1 = __bfloat1622float2(p2[1]);
            float2 f2 = __bfloat1622float2(p2[2]);
            float2 f3 = __bfloat1622float2(p2[3]);
            acc0 += f0.x; acc1 += f0.y;
            acc2 += f1.x; acc3 += f1.y;
            acc4 += f2.x; acc5 += f2.y;
            acc6 += f3.x; acc7 += f3.y;
        }
        uint4 out_v;
        __nv_bfloat162* op2 = (__nv_bfloat162*)&out_v;
        op2[0] = __floats2bfloat162_rn(acc0, acc1);
        op2[1] = __floats2bfloat162_rn(acc2, acc3);
        op2[2] = __floats2bfloat162_rn(acc4, acc5);
        op2[3] = __floats2bfloat162_rn(acc6, acc7);
        dst_ptr[c] = out_v;
    }
}

void moe_token_centric_reduce_bf16(
    torch::Tensor src,
    torch::Tensor inv_idx,
    torch::Tensor out
) {
    const int64_t N = inv_idx.size(0);
    const int topk = (int)inv_idx.size(1);
    const int H = (int)out.size(1);
    if (N == 0 || H == 0) return;
    const int H8 = H >> 3;
    const int threads = (H8 <= 512 && (H8 & 31) == 0) ? H8 : 256;
    moe_token_centric_reduce_bf16_kernel<<<(unsigned int)N, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        (const uint4*)src.data_ptr(),
        inv_idx.data_ptr<int32_t>(),
        (uint4*)out.data_ptr(),
        N,
        topk,
        H8
    );
}

// ============================================================================
// 7. Wave 8-B: Exact 288-Thread (288x8 = 2304) SM100 MessageController Kernels
//    Eliminates 44% BLOCK_H=4096 Triton masking, register spills, & gnw_part.
// ============================================================================
__device__ __forceinline__ void mc_load_vec8(const void* base, bool is_bf16, int64_t off, float x[8]) {
    if (is_bf16) {
        uint4 v = *(const uint4*)((const __nv_bfloat16*)base + off);
        load_bf16_u4(v, x);
    } else {
        const float* p = (const float*)base + off;
        float4 a = *(const float4*)p;
        float4 b = *(const float4*)(p + 4);
        x[0]=a.x; x[1]=a.y; x[2]=a.z; x[3]=a.w;
        x[4]=b.x; x[5]=b.y; x[6]=b.z; x[7]=b.w;
    }
}

__device__ __forceinline__ void mc_store_bf16_vec8(__nv_bfloat16* base, int64_t off, const float x[8]) {
    uint4 v;
    __nv_bfloat162* p2 = (__nv_bfloat162*)&v;
    p2[0] = __floats2bfloat162_rn(x[0], x[1]);
    p2[1] = __floats2bfloat162_rn(x[2], x[3]);
    p2[2] = __floats2bfloat162_rn(x[4], x[5]);
    p2[3] = __floats2bfloat162_rn(x[6], x[7]);
    *(uint4*)(base + off) = v;
}

__device__ __forceinline__ void mc_store_vec8(void* base, bool is_bf16, int64_t off, const float x[8]) {
    if (is_bf16) {
        mc_store_bf16_vec8((__nv_bfloat16*)base, off, x);
    } else {
        float* p = (float*)base + off;
        *(float4*)p = make_float4(x[0], x[1], x[2], x[3]);
        *(float4*)(p + 4) = make_float4(x[4], x[5], x[6], x[7]);
    }
}

__device__ __forceinline__ float mc_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ float mc_sum9(const float sm[9]) {
    return (sm[0] + sm[1] + sm[2]) + (sm[3] + sm[4] + sm[5]) + (sm[6] + sm[7] + sm[8]);
}

__global__ void __launch_bounds__(288, 4) mc3_norm_fwd_2304_kernel(
    const void* __restrict__ D, bool d_bf16,
    const void* __restrict__ M0, bool m0_bf16,
    const void* __restrict__ M1, bool m1_bf16,
    const void* __restrict__ M2, bool m2_bf16,
    __nv_bfloat16* __restrict__ DN,
    __nv_bfloat16* __restrict__ MN,
    float* __restrict__ INV_D,
    float* __restrict__ INV_M,
    int64_t N
) {
    const int64_t row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c0 = tid * 8;
    constexpr int64_t H = 2304;
    constexpr float inv_H = 1.0f / 2304.0f;
    const int64_t nh = N * H;
    const int64_t row_off = row * H + c0;

    __shared__ float smem[4][9];

    const void* ptrs[4] = {D, M0, M1, M2};
    const bool is_bf[4] = {d_bf16, m0_bf16, m1_bf16, m2_bf16};

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float x[8];
        mc_load_vec8(ptrs[k], is_bf[k], row_off, x);
        float sq = x[0]*x[0] + x[1]*x[1] + x[2]*x[2] + x[3]*x[3]
                 + x[4]*x[4] + x[5]*x[5] + x[6]*x[6] + x[7]*x[7];
        sq = mc_warp_sum(sq);
        if (lane == 0) smem[k][warp] = sq;
        __syncthreads();
        float inv = rsqrtf(mc_sum9(smem[k]) * inv_H + 1e-6f);
        if (tid == 0) {
            if (k == 0) INV_D[row] = inv;
            else INV_M[(k - 1) * N + row] = inv;
        }
        float y[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) y[i] = x[i] * inv;
        if (k == 0) mc_store_bf16_vec8(DN, row_off, y);
        else mc_store_bf16_vec8(MN, (k - 1) * nh + row_off, y);
    }
}

__global__ void __launch_bounds__(288, 4) mc3_gate_rms_fwd_2304_kernel(
    const void* __restrict__ D, bool d_bf16,
    const void* __restrict__ M0, bool m0_bf16,
    const void* __restrict__ M1, bool m1_bf16,
    const void* __restrict__ M2, bool m2_bf16,
    const __nv_bfloat16* __restrict__ GP_BAT,
    const __nv_bfloat16* __restrict__ NW,
    __nv_bfloat16* __restrict__ OUT0,
    __nv_bfloat16* __restrict__ OUT1,
    __nv_bfloat16* __restrict__ OUT2,
    float* __restrict__ INV_C,
    int64_t N, float eps
) {
    const int64_t row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c0 = tid * 8;
    constexpr int64_t H = 2304;
    constexpr float inv_H = 1.0f / 2304.0f;
    const int64_t row_off = row * H + c0;
    const int64_t stride_gp_b = N * (2 * H);

    __shared__ float smem[3][9];

    float d[8], nw[8];
    mc_load_vec8(D, d_bf16, row_off, d);
    load_bf16_u4(__ldg((const uint4*)(NW + c0)), nw);

    const void* m_ptrs[3] = {M0, M1, M2};
    const bool m_bf[3] = {m0_bf16, m1_bf16, m2_bf16};
    __nv_bfloat16* o_ptrs[3] = {OUT0, OUT1, OUT2};

    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        float m[8], gp[8], fp[8], c[8];
        mc_load_vec8(m_ptrs[k], m_bf[k], row_off, m);
        int64_t gp_off = k * stride_gp_b + row * (2 * H) + c0;
        load_bf16_u4(*(const uint4*)(GP_BAT + gp_off), gp);
        load_bf16_u4(*(const uint4*)(GP_BAT + gp_off + H), fp);
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float g = hw_tanh_f32(gp[i]);
            float f = hw_tanh_f32(fp[i]);
            float ci = (1.0f - f) * d[i] + g * m[i];
            c[i] = ci;
            sq += ci * ci;
        }
        sq = mc_warp_sum(sq);
        if (lane == 0) smem[k][warp] = sq;
        __syncthreads();
        float ic = rsqrtf(mc_sum9(smem[k]) * inv_H + eps);
        if (tid == 0) INV_C[k * N + row] = ic;
        float y[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) y[i] = c[i] * ic * nw[i];
        mc_store_bf16_vec8(o_ptrs[k], row_off, y);
    }
}

__global__ void __launch_bounds__(288, 2) mc3_gate_rms_bwd_2304_kernel(
    const void* __restrict__ GO0, bool go0_bf16,
    const void* __restrict__ GO1, bool go1_bf16,
    const void* __restrict__ GO2, bool go2_bf16,
    const void* __restrict__ D, bool d_bf16,
    const void* __restrict__ M0, bool m0_bf16,
    const void* __restrict__ M1, bool m1_bf16,
    const void* __restrict__ M2, bool m2_bf16,
    const __nv_bfloat16* __restrict__ GP_BAT,
    const __nv_bfloat16* __restrict__ NW,
    const float* __restrict__ INV_C,
    float* __restrict__ GD,
    float* __restrict__ GM0,
    float* __restrict__ GM1,
    float* __restrict__ GM2,
    __nv_bfloat16* __restrict__ GGP_BAT,
    float* __restrict__ GNW,
    int64_t N
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c0 = tid * 8;
    constexpr int64_t H = 2304;
    constexpr float inv_H = 1.0f / 2304.0f;
    const int64_t stride_gp_b = N * (2 * H);

    __shared__ float smem[3][9];

    uint4 nw_u4 = __ldg((const uint4*)(NW + c0));
    float gnw_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const void* go_ptrs[3] = {GO0, GO1, GO2};
    const bool go_bf[3] = {go0_bf16, go1_bf16, go2_bf16};
    const void* m_ptrs[3] = {M0, M1, M2};
    const bool m_bf[3] = {m0_bf16, m1_bf16, m2_bf16};
    float* gm_ptrs[3] = {GM0, GM1, GM2};

    for (int64_t row = blockIdx.x; row < N; row += gridDim.x) {
        const int64_t row_off = row * H + c0;
        float d[8];
        mc_load_vec8(D, d_bf16, row_off, d);
        float gd_sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            float m[8], cn[8], gon[8], nw[8];
            load_bf16_u4(nw_u4, nw);
            mc_load_vec8(go_ptrs[k], go_bf[k], row_off, gon);
            mc_load_vec8(m_ptrs[k], m_bf[k], row_off, m);
            int64_t gp_off = k * stride_gp_b + row * (2 * H) + c0;
            uint4 gp_u4 = *(const uint4*)(GP_BAT + gp_off);
            uint4 fp_u4 = *(const uint4*)(GP_BAT + gp_off + H);
            float ic = INV_C[k * N + row];

            const __nv_bfloat162* gp2 = (const __nv_bfloat162*)&gp_u4;
            const __nv_bfloat162* fp2 = (const __nv_bfloat162*)&fp_u4;
            float dot = 0.0f;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 gf_g = __bfloat1622float2(gp2[p]);
                float2 gf_f = __bfloat1622float2(fp2[p]);
                int i0 = 2 * p, i1 = 2 * p + 1;
                float g0 = hw_tanh_f32(gf_g.x), f0 = hw_tanh_f32(gf_f.x);
                float g1 = hw_tanh_f32(gf_g.y), f1 = hw_tanh_f32(gf_f.y);
                float c0v = ((1.0f - f0) * d[i0] + g0 * m[i0]) * ic;
                float c1v = ((1.0f - f1) * d[i1] + g1 * m[i1]) * ic;
                cn[i0] = c0v; cn[i1] = c1v;
                gnw_acc[i0] += gon[i0] * c0v;
                gnw_acc[i1] += gon[i1] * c1v;
                gon[i0] *= nw[i0];
                gon[i1] *= nw[i1];
                dot += gon[i0] * c0v + gon[i1] * c1v;
            }
            dot = mc_warp_sum(dot);
            if (lane == 0) smem[k][warp] = dot;
            __syncthreads();
            float mean_dot = mc_sum9(smem[k]) * inv_H;

            uint4 gg_u4, gf_u4;
            __nv_bfloat162* gg2 = (__nv_bfloat162*)&gg_u4;
            __nv_bfloat162* gf2 = (__nv_bfloat162*)&gf_u4;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 gf_g = __bfloat1622float2(gp2[p]);
                float2 gf_f = __bfloat1622float2(fp2[p]);
                int i0 = 2 * p, i1 = 2 * p + 1;
                float g0 = hw_tanh_f32(gf_g.x), f0 = hw_tanh_f32(gf_f.x);
                float g1 = hw_tanh_f32(gf_g.y), f1 = hw_tanh_f32(gf_f.y);
                float gc0 = (gon[i0] - cn[i0] * mean_dot) * ic;
                float gc1 = (gon[i1] - cn[i1] * mean_dot) * ic;
                gd_sum[i0] += gc0 * (1.0f - f0);
                gd_sum[i1] += gc1 * (1.0f - f1);
                cn[i0] = gc0 * g0;
                cn[i1] = gc1 * g1;
                gg2[p] = __floats2bfloat162_rn(gc0 * m[i0] * (1.0f - g0 * g0), gc1 * m[i1] * (1.0f - g1 * g1));
                gf2[p] = __floats2bfloat162_rn(-gc0 * d[i0] * (1.0f - f0 * f0), -gc1 * d[i1] * (1.0f - f1 * f1));
            }
            mc_store_vec8(gm_ptrs[k], false, row_off, cn);
            *(uint4*)(GGP_BAT + gp_off) = gg_u4;
            *(uint4*)(GGP_BAT + gp_off + H) = gf_u4;
        }
        mc_store_vec8(GD, false, row_off, gd_sum);
    }

    if (GNW != nullptr) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) atomicAdd(GNW + c0 + i, gnw_acc[i]);
    }
}

__global__ void __launch_bounds__(288, 4) mc3_norm_bwd_2304_kernel(
    const void* __restrict__ GD_N, bool gdn_bf16,
    const void* __restrict__ GM_N_BAT, bool gmn_bf16,
    const void* __restrict__ D, bool d_bf16,
    const void* __restrict__ M0, bool m0_bf16,
    const void* __restrict__ M1, bool m1_bf16,
    const void* __restrict__ M2, bool m2_bf16,
    const float* __restrict__ INV_D,
    const float* __restrict__ INV_M,
    const float* __restrict__ GD,
    const float* __restrict__ GM0,
    const float* __restrict__ GM1,
    const float* __restrict__ GM2,
    void* __restrict__ GD_DST, bool gd_dst_bf16,
    void* __restrict__ GM0_DST, bool gm0_dst_bf16,
    void* __restrict__ GM1_DST, bool gm1_dst_bf16,
    void* __restrict__ GM2_DST, bool gm2_dst_bf16,
    int64_t N
) {
    const int64_t row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c0 = tid * 8;
    constexpr int64_t H = 2304;
    constexpr float inv_H = 1.0f / 2304.0f;
    const int64_t nh = N * H;
    const int64_t row_off = row * H + c0;

    __shared__ float smem[4][9];

    const void* x_ptrs[4] = {D, M0, M1, M2};
    const bool x_bf[4] = {d_bf16, m0_bf16, m1_bf16, m2_bf16};
    const float* prev_ptrs[4] = {GD, GM0, GM1, GM2};
    void* dst_ptrs[4] = {GD_DST, GM0_DST, GM1_DST, GM2_DST};
    const bool dst_bf[4] = {gd_dst_bf16, gm0_dst_bf16, gm1_dst_bf16, gm2_dst_bf16};

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float x[8], gn[8], prev[8];
        mc_load_vec8(x_ptrs[k], x_bf[k], row_off, x);
        if (k == 0) mc_load_vec8(GD_N, gdn_bf16, row_off, gn);
        else mc_load_vec8(GM_N_BAT, gmn_bf16, (k - 1) * nh + row_off, gn);
        mc_load_vec8(prev_ptrs[k], false, row_off, prev);
        float inv = (k == 0) ? INV_D[row] : INV_M[(k - 1) * N + row];

        float dot = 0.0f;
        float xn[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            xn[i] = x[i] * inv;
            dot += gn[i] * xn[i];
        }
        dot = mc_warp_sum(dot);
        if (lane == 0) smem[k][warp] = dot;
        __syncthreads();
        float mean_dot = mc_sum9(smem[k]) * inv_H;

        float out[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) out[i] = prev[i] + (gn[i] - xn[i] * mean_dot) * inv;
        mc_store_vec8(dst_ptrs[k], dst_bf[k], row_off, out);
    }
}

__global__ void __launch_bounds__(288, 4) mc1_norm_cat_fwd_2304_kernel(
    const void* __restrict__ D, bool d_bf16,
    const void* __restrict__ M, bool m_bf16,
    __nv_bfloat16* __restrict__ OUT,
    float* __restrict__ INV_D,
    float* __restrict__ INV_M,
    int64_t N
) {
    const int64_t row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c0 = tid * 8;
    constexpr int64_t H = 2304;
    constexpr float inv_H = 1.0f / 2304.0f;
    const int64_t row_off = row * H + c0;
    const int64_t out_base = row * (2 * H) + c0;

    __shared__ float smem[2][9];
    const void* ptrs[2] = {D, M};
    const bool is_bf[2] = {d_bf16, m_bf16};

    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        float x[8];
        mc_load_vec8(ptrs[k], is_bf[k], row_off, x);
        float sq = x[0]*x[0] + x[1]*x[1] + x[2]*x[2] + x[3]*x[3]
                 + x[4]*x[4] + x[5]*x[5] + x[6]*x[6] + x[7]*x[7];
        sq = mc_warp_sum(sq);
        if (lane == 0) smem[k][warp] = sq;
        __syncthreads();
        float inv = rsqrtf(mc_sum9(smem[k]) * inv_H + 1e-6f);
        if (tid == 0) {
            if (k == 0) INV_D[row] = inv;
            else INV_M[row] = inv;
        }
        float y[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) y[i] = x[i] * inv;
        mc_store_bf16_vec8(OUT, out_base + k * H, y);
    }
}

__global__ void __launch_bounds__(288, 4) mc1_gate_rms_fwd_2304_kernel(
    const void* __restrict__ D, bool d_bf16,
    const void* __restrict__ M, bool m_bf16,
    const __nv_bfloat16* __restrict__ GP,
    const __nv_bfloat16* __restrict__ NW,
    __nv_bfloat16* __restrict__ OUT,
    float* __restrict__ INV_C,
    int64_t N, float eps
) {
    const int64_t row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c0 = tid * 8;
    constexpr int64_t H = 2304;
    constexpr float inv_H = 1.0f / 2304.0f;
    const int64_t row_off = row * H + c0;
    const int64_t gp_off = row * (2 * H) + c0;

    __shared__ float smem[9];
    float d[8], m[8], gp[8], fp[8], nw[8], c[8];
    mc_load_vec8(D, d_bf16, row_off, d);
    mc_load_vec8(M, m_bf16, row_off, m);
    load_bf16_u4(*(const uint4*)(GP + gp_off), gp);
    load_bf16_u4(*(const uint4*)(GP + gp_off + H), fp);
    load_bf16_u4(__ldg((const uint4*)(NW + c0)), nw);

    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float g = hw_tanh_f32(gp[i]);
        float f = hw_tanh_f32(fp[i]);
        float ci = (1.0f - f) * d[i] + g * m[i];
        c[i] = ci;
        sq += ci * ci;
    }
    sq = mc_warp_sum(sq);
    if (lane == 0) smem[warp] = sq;
    __syncthreads();
    float ic = rsqrtf(mc_sum9(smem) * inv_H + eps);
    if (tid == 0) INV_C[row] = ic;
    float y[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) y[i] = c[i] * ic * nw[i];
    mc_store_bf16_vec8(OUT, row_off, y);
}

__global__ void __launch_bounds__(288, 2) mc1_gate_rms_bwd_2304_kernel(
    const void* __restrict__ GO, bool go_bf16,
    const void* __restrict__ D, bool d_bf16,
    const void* __restrict__ M, bool m_bf16,
    const __nv_bfloat16* __restrict__ GP,
    const __nv_bfloat16* __restrict__ NW,
    const float* __restrict__ INV_C,
    float* __restrict__ GD,
    float* __restrict__ GM,
    __nv_bfloat16* __restrict__ GGP,
    float* __restrict__ GNW,
    int64_t N
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c0 = tid * 8;
    constexpr int64_t H = 2304;
    constexpr float inv_H = 1.0f / 2304.0f;

    __shared__ float smem[2][9];
    uint4 nw_u4 = __ldg((const uint4*)(NW + c0));
    float gnw_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    int parity = 0;
    for (int64_t row = blockIdx.x; row < N; row += gridDim.x) {
        const int64_t row_off = row * H + c0;
        const int64_t gp_off = row * (2 * H) + c0;
        float d[8], m[8], cn[8], gon[8], nw[8];
        load_bf16_u4(nw_u4, nw);
        mc_load_vec8(GO, go_bf16, row_off, gon);
        mc_load_vec8(D, d_bf16, row_off, d);
        mc_load_vec8(M, m_bf16, row_off, m);
        uint4 gp_u4 = *(const uint4*)(GP + gp_off);
        uint4 fp_u4 = *(const uint4*)(GP + gp_off + H);
        float ic = INV_C[row];

        const __nv_bfloat162* gp2 = (const __nv_bfloat162*)&gp_u4;
        const __nv_bfloat162* fp2 = (const __nv_bfloat162*)&fp_u4;
        float dot = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 gf_g = __bfloat1622float2(gp2[p]);
            float2 gf_f = __bfloat1622float2(fp2[p]);
            int i0 = 2 * p, i1 = 2 * p + 1;
            float g0 = hw_tanh_f32(gf_g.x), f0 = hw_tanh_f32(gf_f.x);
            float g1 = hw_tanh_f32(gf_g.y), f1 = hw_tanh_f32(gf_f.y);
            float c0v = ((1.0f - f0) * d[i0] + g0 * m[i0]) * ic;
            float c1v = ((1.0f - f1) * d[i1] + g1 * m[i1]) * ic;
            cn[i0] = c0v; cn[i1] = c1v;
            gnw_acc[i0] += gon[i0] * c0v;
            gnw_acc[i1] += gon[i1] * c1v;
            gon[i0] *= nw[i0];
            gon[i1] *= nw[i1];
            dot += gon[i0] * c0v + gon[i1] * c1v;
        }
        dot = mc_warp_sum(dot);
        if (lane == 0) smem[parity][warp] = dot;
        __syncthreads();
        float mean_dot = mc_sum9(smem[parity]) * inv_H;
        parity ^= 1;

        uint4 gg_u4, gf_u4;
        __nv_bfloat162* gg2 = (__nv_bfloat162*)&gg_u4;
        __nv_bfloat162* gf2 = (__nv_bfloat162*)&gf_u4;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 gf_g = __bfloat1622float2(gp2[p]);
            float2 gf_f = __bfloat1622float2(fp2[p]);
            int i0 = 2 * p, i1 = 2 * p + 1;
            float g0 = hw_tanh_f32(gf_g.x), f0 = hw_tanh_f32(gf_f.x);
            float g1 = hw_tanh_f32(gf_g.y), f1 = hw_tanh_f32(gf_f.y);
            float gc0 = (gon[i0] - cn[i0] * mean_dot) * ic;
            float gc1 = (gon[i1] - cn[i1] * mean_dot) * ic;
            gon[i0] = gc0 * (1.0f - f0);
            gon[i1] = gc1 * (1.0f - f1);
            cn[i0] = gc0 * g0;
            cn[i1] = gc1 * g1;
            gg2[p] = __floats2bfloat162_rn(gc0 * m[i0] * (1.0f - g0 * g0), gc1 * m[i1] * (1.0f - g1 * g1));
            gf2[p] = __floats2bfloat162_rn(-gc0 * d[i0] * (1.0f - f0 * f0), -gc1 * d[i1] * (1.0f - f1 * f1));
        }
        mc_store_vec8(GD, false, row_off, gon);
        mc_store_vec8(GM, false, row_off, cn);
        *(uint4*)(GGP + gp_off) = gg_u4;
        *(uint4*)(GGP + gp_off + H) = gf_u4;
    }

    if (GNW != nullptr) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) atomicAdd(GNW + c0 + i, gnw_acc[i]);
    }
}

__global__ void __launch_bounds__(288, 4) mc1_norm_cat_bwd_2304_kernel(
    const void* __restrict__ GNORM, bool gnorm_bf16,
    const void* __restrict__ D, bool d_bf16,
    const void* __restrict__ M, bool m_bf16,
    const float* __restrict__ INV_D,
    const float* __restrict__ INV_M,
    const float* __restrict__ GD,
    const float* __restrict__ GM,
    void* __restrict__ GD_OUT, bool gd_out_bf16,
    void* __restrict__ GM_OUT, bool gm_out_bf16,
    int64_t N
) {
    const int64_t row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c0 = tid * 8;
    constexpr int64_t H = 2304;
    constexpr float inv_H = 1.0f / 2304.0f;
    const int64_t row_off = row * H + c0;
    const int64_t gn_base = row * (2 * H) + c0;

    __shared__ float smem[2][9];
    const void* x_ptrs[2] = {D, M};
    const bool x_bf[2] = {d_bf16, m_bf16};
    const float* prev_ptrs[2] = {GD, GM};
    void* dst_ptrs[2] = {GD_OUT, GM_OUT};
    const bool dst_bf[2] = {gd_out_bf16, gm_out_bf16};

    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        float x[8], gn[8], prev[8];
        mc_load_vec8(x_ptrs[k], x_bf[k], row_off, x);
        mc_load_vec8(GNORM, gnorm_bf16, gn_base + k * H, gn);
        mc_load_vec8(prev_ptrs[k], false, row_off, prev);
        float inv = (k == 0) ? INV_D[row] : INV_M[row];

        float dot = 0.0f;
        float xn[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            xn[i] = x[i] * inv;
            dot += gn[i] * xn[i];
        }
        dot = mc_warp_sum(dot);
        if (lane == 0) smem[k][warp] = dot;
        __syncthreads();
        float mean_dot = mc_sum9(smem[k]) * inv_H;

        float out[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) out[i] = prev[i] + (gn[i] - xn[i] * mean_dot) * inv;
        mc_store_vec8(dst_ptrs[k], dst_bf[k], row_off, out);
    }
}

void mc3_norm_fwd_2304(
    torch::Tensor D, torch::Tensor M0, torch::Tensor M1, torch::Tensor M2,
    torch::Tensor DN, torch::Tensor MN, torch::Tensor INV_D, torch::Tensor INV_M
) {
    int64_t N = D.size(0);
    if (N == 0) return;
    mc3_norm_fwd_2304_kernel<<<(unsigned int)N, 288, 0, c10::cuda::getCurrentCUDAStream()>>>(
        D.data_ptr(), D.scalar_type() == torch::kBFloat16,
        M0.data_ptr(), M0.scalar_type() == torch::kBFloat16,
        M1.data_ptr(), M1.scalar_type() == torch::kBFloat16,
        M2.data_ptr(), M2.scalar_type() == torch::kBFloat16,
        (__nv_bfloat16*)DN.data_ptr(), (__nv_bfloat16*)MN.data_ptr(),
        INV_D.data_ptr<float>(), INV_M.data_ptr<float>(), N
    );
}

void mc3_gate_rms_fwd_2304(
    torch::Tensor D, torch::Tensor M0, torch::Tensor M1, torch::Tensor M2,
    torch::Tensor GP_BAT, torch::Tensor NW,
    torch::Tensor OUT0, torch::Tensor OUT1, torch::Tensor OUT2, torch::Tensor INV_C, double eps
) {
    int64_t N = D.size(0);
    if (N == 0) return;
    mc3_gate_rms_fwd_2304_kernel<<<(unsigned int)N, 288, 0, c10::cuda::getCurrentCUDAStream()>>>(
        D.data_ptr(), D.scalar_type() == torch::kBFloat16,
        M0.data_ptr(), M0.scalar_type() == torch::kBFloat16,
        M1.data_ptr(), M1.scalar_type() == torch::kBFloat16,
        M2.data_ptr(), M2.scalar_type() == torch::kBFloat16,
        (const __nv_bfloat16*)GP_BAT.data_ptr(), (const __nv_bfloat16*)NW.data_ptr(),
        (__nv_bfloat16*)OUT0.data_ptr(), (__nv_bfloat16*)OUT1.data_ptr(), (__nv_bfloat16*)OUT2.data_ptr(),
        INV_C.data_ptr<float>(), N, (float)eps
    );
}

void mc3_gate_rms_bwd_2304(
    torch::Tensor GO0, torch::Tensor GO1, torch::Tensor GO2,
    torch::Tensor D, torch::Tensor M0, torch::Tensor M1, torch::Tensor M2,
    torch::Tensor GP_BAT, torch::Tensor NW, torch::Tensor INV_C,
    torch::Tensor GD, torch::Tensor GM0, torch::Tensor GM1, torch::Tensor GM2,
    torch::Tensor GGP_BAT, c10::optional<torch::Tensor> GNW
) {
    int64_t N = D.size(0);
    if (N == 0) return;
    int ctas = (int)std::min<int64_t>(N, 1184);
    mc3_gate_rms_bwd_2304_kernel<<<(unsigned int)ctas, 288, 0, c10::cuda::getCurrentCUDAStream()>>>(
        GO0.data_ptr(), GO0.scalar_type() == torch::kBFloat16,
        GO1.data_ptr(), GO1.scalar_type() == torch::kBFloat16,
        GO2.data_ptr(), GO2.scalar_type() == torch::kBFloat16,
        D.data_ptr(), D.scalar_type() == torch::kBFloat16,
        M0.data_ptr(), M0.scalar_type() == torch::kBFloat16,
        M1.data_ptr(), M1.scalar_type() == torch::kBFloat16,
        M2.data_ptr(), M2.scalar_type() == torch::kBFloat16,
        (const __nv_bfloat16*)GP_BAT.data_ptr(), (const __nv_bfloat16*)NW.data_ptr(),
        INV_C.data_ptr<float>(),
        GD.data_ptr<float>(), GM0.data_ptr<float>(), GM1.data_ptr<float>(), GM2.data_ptr<float>(),
        (__nv_bfloat16*)GGP_BAT.data_ptr(),
        (GNW.has_value() && GNW->numel() > 0) ? GNW->data_ptr<float>() : nullptr,
        N
    );
}

void mc3_norm_bwd_2304(
    torch::Tensor GD_N, torch::Tensor GM_N_BAT,
    torch::Tensor D, torch::Tensor M0, torch::Tensor M1, torch::Tensor M2,
    torch::Tensor INV_D, torch::Tensor INV_M,
    torch::Tensor GD, torch::Tensor GM0, torch::Tensor GM1, torch::Tensor GM2,
    torch::Tensor GD_DST, torch::Tensor GM0_DST, torch::Tensor GM1_DST, torch::Tensor GM2_DST
) {
    int64_t N = D.size(0);
    if (N == 0) return;
    mc3_norm_bwd_2304_kernel<<<(unsigned int)N, 288, 0, c10::cuda::getCurrentCUDAStream()>>>(
        GD_N.data_ptr(), GD_N.scalar_type() == torch::kBFloat16,
        GM_N_BAT.data_ptr(), GM_N_BAT.scalar_type() == torch::kBFloat16,
        D.data_ptr(), D.scalar_type() == torch::kBFloat16,
        M0.data_ptr(), M0.scalar_type() == torch::kBFloat16,
        M1.data_ptr(), M1.scalar_type() == torch::kBFloat16,
        M2.data_ptr(), M2.scalar_type() == torch::kBFloat16,
        INV_D.data_ptr<float>(), INV_M.data_ptr<float>(),
        GD.data_ptr<float>(), GM0.data_ptr<float>(), GM1.data_ptr<float>(), GM2.data_ptr<float>(),
        GD_DST.data_ptr(), GD_DST.scalar_type() == torch::kBFloat16,
        GM0_DST.data_ptr(), GM0_DST.scalar_type() == torch::kBFloat16,
        GM1_DST.data_ptr(), GM1_DST.scalar_type() == torch::kBFloat16,
        GM2_DST.data_ptr(), GM2_DST.scalar_type() == torch::kBFloat16,
        N
    );
}

void mc1_norm_cat_fwd_2304(
    torch::Tensor D, torch::Tensor M, torch::Tensor OUT, torch::Tensor INV_D, torch::Tensor INV_M
) {
    int64_t N = D.size(0);
    if (N == 0) return;
    mc1_norm_cat_fwd_2304_kernel<<<(unsigned int)N, 288, 0, c10::cuda::getCurrentCUDAStream()>>>(
        D.data_ptr(), D.scalar_type() == torch::kBFloat16,
        M.data_ptr(), M.scalar_type() == torch::kBFloat16,
        (__nv_bfloat16*)OUT.data_ptr(), INV_D.data_ptr<float>(), INV_M.data_ptr<float>(), N
    );
}

void mc1_gate_rms_fwd_2304(
    torch::Tensor D, torch::Tensor M, torch::Tensor GP, torch::Tensor NW,
    torch::Tensor OUT, torch::Tensor INV_C, double eps
) {
    int64_t N = D.size(0);
    if (N == 0) return;
    mc1_gate_rms_fwd_2304_kernel<<<(unsigned int)N, 288, 0, c10::cuda::getCurrentCUDAStream()>>>(
        D.data_ptr(), D.scalar_type() == torch::kBFloat16,
        M.data_ptr(), M.scalar_type() == torch::kBFloat16,
        (const __nv_bfloat16*)GP.data_ptr(), (const __nv_bfloat16*)NW.data_ptr(),
        (__nv_bfloat16*)OUT.data_ptr(), INV_C.data_ptr<float>(), N, (float)eps
    );
}

void mc1_gate_rms_bwd_2304(
    torch::Tensor GO, torch::Tensor D, torch::Tensor M,
    torch::Tensor GP, torch::Tensor NW, torch::Tensor INV_C,
    torch::Tensor GD, torch::Tensor GM, torch::Tensor GGP, c10::optional<torch::Tensor> GNW
) {
    int64_t N = D.size(0);
    if (N == 0) return;
    int ctas = (int)std::min<int64_t>(N, 1184);
    mc1_gate_rms_bwd_2304_kernel<<<(unsigned int)ctas, 288, 0, c10::cuda::getCurrentCUDAStream()>>>(
        GO.data_ptr(), GO.scalar_type() == torch::kBFloat16,
        D.data_ptr(), D.scalar_type() == torch::kBFloat16,
        M.data_ptr(), M.scalar_type() == torch::kBFloat16,
        (const __nv_bfloat16*)GP.data_ptr(), (const __nv_bfloat16*)NW.data_ptr(),
        INV_C.data_ptr<float>(),
        GD.data_ptr<float>(), GM.data_ptr<float>(), (__nv_bfloat16*)GGP.data_ptr(),
        (GNW.has_value() && GNW->numel() > 0) ? GNW->data_ptr<float>() : nullptr,
        N
    );
}

void mc1_norm_cat_bwd_2304(
    torch::Tensor GNORM, torch::Tensor D, torch::Tensor M,
    torch::Tensor INV_D, torch::Tensor INV_M,
    torch::Tensor GD, torch::Tensor GM, torch::Tensor GD_OUT, torch::Tensor GM_OUT
) {
    int64_t N = D.size(0);
    if (N == 0) return;
    mc1_norm_cat_bwd_2304_kernel<<<(unsigned int)N, 288, 0, c10::cuda::getCurrentCUDAStream()>>>(
        GNORM.data_ptr(), GNORM.scalar_type() == torch::kBFloat16,
        D.data_ptr(), D.scalar_type() == torch::kBFloat16,
        M.data_ptr(), M.scalar_type() == torch::kBFloat16,
        INV_D.data_ptr<float>(), INV_M.data_ptr<float>(),
        GD.data_ptr<float>(), GM.data_ptr<float>(),
        GD_OUT.data_ptr(), GD_OUT.scalar_type() == torch::kBFloat16,
        GM_OUT.data_ptr(), GM_OUT.scalar_type() == torch::kBFloat16,
        N
    );
}

"""

_CPP_DECL = """
void swiglu_hw_tanh_fwd(torch::Tensor gate_up, torch::Tensor weights, torch::Tensor out,
                        c10::optional<torch::Tensor> group_amax, c10::optional<torch::Tensor> row_offs,
                        double gcap, double ucap);
void swiglu_hw_tanh_bwd(torch::Tensor gate_up, torch::Tensor weights, torch::Tensor grad_out,
                        torch::Tensor grad_gate_up, c10::optional<torch::Tensor> grad_weights,
                        double gcap, double ucap);
void l2clip_fwd(torch::Tensor X, c10::optional<torch::Tensor> SCALE, c10::optional<torch::Tensor> TAU,
                torch::Tensor OUT, torch::Tensor NORM, double thr);
void l2clip_bwd(torch::Tensor GO, torch::Tensor X, c10::optional<torch::Tensor> SCALE, c10::optional<torch::Tensor> TAU,
                torch::Tensor NORM, torch::Tensor GX, c10::optional<torch::Tensor> GSCALE, double thr);
void value_norm_fwd(torch::Tensor X, torch::Tensor OUT, torch::Tensor INV_RMS, double eps);
void value_norm_bwd(torch::Tensor GO, torch::Tensor X, torch::Tensor INV_RMS, torch::Tensor GX);
void accumulate_fwd(torch::Tensor P, torch::Tensor U, torch::Tensor OUT);
void close_block_fwd(torch::Tensor P, torch::Tensor U, torch::Tensor OUT);
void attnres_fwd_2304(std::vector<torch::Tensor> sources, torch::Tensor Q,
                      std::vector<torch::Tensor> outs, std::vector<torch::Tensor> nws,
                      torch::Tensor saved_scales, torch::Tensor saved_weights, torch::Tensor saved_norm_inv,
                      bool norm_values, bool do_norm, double eps);
void attnres_bwd_2304(std::vector<torch::Tensor> sources, torch::Tensor Q,
                      std::vector<torch::Tensor> gouts, std::vector<torch::Tensor> nws,
                      torch::Tensor saved_scales, torch::Tensor saved_weights, torch::Tensor saved_norm_inv,
                      std::vector<torch::Tensor> gsrcs, torch::Tensor gQ, torch::Tensor gNW,
                      bool norm_values, bool do_norm);
void softcap_ce_grad_bf16(torch::Tensor logits, torch::Tensor targets, torch::Tensor losses, torch::Tensor grad, double softcap, int usable);
void moe_build_inv_map_and_token_ids(torch::Tensor sorted_pos, torch::Tensor inv_idx, torch::Tensor sorted_token_ids, int topk);
void moe_row_gather_bf16(torch::Tensor x, torch::Tensor row_ids, torch::Tensor out);
void moe_token_centric_reduce_bf16(torch::Tensor src, torch::Tensor inv_idx, torch::Tensor out);
void mc3_norm_fwd_2304(torch::Tensor D, torch::Tensor M0, torch::Tensor M1, torch::Tensor M2,
                       torch::Tensor DN, torch::Tensor MN, torch::Tensor INV_D, torch::Tensor INV_M);
void mc3_gate_rms_fwd_2304(torch::Tensor D, torch::Tensor M0, torch::Tensor M1, torch::Tensor M2,
                           torch::Tensor GP_BAT, torch::Tensor NW,
                           torch::Tensor OUT0, torch::Tensor OUT1, torch::Tensor OUT2, torch::Tensor INV_C, double eps);
void mc3_gate_rms_bwd_2304(torch::Tensor GO0, torch::Tensor GO1, torch::Tensor GO2,
                           torch::Tensor D, torch::Tensor M0, torch::Tensor M1, torch::Tensor M2,
                           torch::Tensor GP_BAT, torch::Tensor NW, torch::Tensor INV_C,
                           torch::Tensor GD, torch::Tensor GM0, torch::Tensor GM1, torch::Tensor GM2,
                           torch::Tensor GGP_BAT, c10::optional<torch::Tensor> GNW);
void mc3_norm_bwd_2304(torch::Tensor GD_N, torch::Tensor GM_N_BAT,
                       torch::Tensor D, torch::Tensor M0, torch::Tensor M1, torch::Tensor M2,
                       torch::Tensor INV_D, torch::Tensor INV_M,
                       torch::Tensor GD, torch::Tensor GM0, torch::Tensor GM1, torch::Tensor GM2,
                       torch::Tensor GD_DST, torch::Tensor GM0_DST, torch::Tensor GM1_DST, torch::Tensor GM2_DST);
void mc1_norm_cat_fwd_2304(torch::Tensor D, torch::Tensor M, torch::Tensor OUT, torch::Tensor INV_D, torch::Tensor INV_M);
void mc1_gate_rms_fwd_2304(torch::Tensor D, torch::Tensor M, torch::Tensor GP, torch::Tensor NW,
                           torch::Tensor OUT, torch::Tensor INV_C, double eps);
void mc1_gate_rms_bwd_2304(torch::Tensor GO, torch::Tensor D, torch::Tensor M,
                           torch::Tensor GP, torch::Tensor NW, torch::Tensor INV_C,
                           torch::Tensor GD, torch::Tensor GM, torch::Tensor GGP, c10::optional<torch::Tensor> GNW);
void mc1_norm_cat_bwd_2304(torch::Tensor GNORM, torch::Tensor D, torch::Tensor M,
                           torch::Tensor INV_D, torch::Tensor INV_M,
                           torch::Tensor GD, torch::Tensor GM, torch::Tensor GD_OUT, torch::Tensor GM_OUT);
"""


def get_sm100_kernels() -> Any | None:
    """Lazy-compile/load SM100 CUDA kernels once per process; returns None if not SM100 or build fails."""
    global _CUDA_MOD, _CUDA_LOAD_FAILED
    if _CUDA_MOD is not None:
        return _CUDA_MOD
    if _CUDA_LOAD_FAILED or os.environ.get("INKLING2_DISABLE_CUDA_KERNELS", "0") == "1":
        return None
    if not torch.cuda.is_available():
        return None
    cap = torch.cuda.get_device_capability()
    if cap[0] < 10:
        return None
    try:
        import fcntl
        from torch.utils.cpp_extension import load_inline

        h = hashlib.sha256(_CUDA_SRC.encode()).hexdigest()[:12]
        cache_root = Path(os.environ.get("INKLING2_CUDA_CACHE_DIR", "/tmp/inkling2_sm100_cuda_cache"))
        build_dir = cache_root / f"sm100_kernels_{h}"
        build_dir.mkdir(parents=True, exist_ok=True)
        lock_path = build_dir / ".build.lock"
        with open(lock_path, "w") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            _CUDA_MOD = load_inline(
                name=f"inkling2_sm100_{h}",
                cpp_sources=_CPP_DECL,
                cuda_sources=_CUDA_SRC,
                functions=[
                    "swiglu_hw_tanh_fwd",
                    "swiglu_hw_tanh_bwd",
                    "l2clip_fwd",
                    "l2clip_bwd",
                    "value_norm_fwd",
                    "value_norm_bwd",
                    "accumulate_fwd",
                    "close_block_fwd",
                    "attnres_fwd_2304",
                    "attnres_bwd_2304",
                    "softcap_ce_grad_bf16",
                    "moe_build_inv_map_and_token_ids",
                    "moe_row_gather_bf16",
                    "moe_token_centric_reduce_bf16",
                    "mc3_norm_fwd_2304",
                    "mc3_gate_rms_fwd_2304",
                    "mc3_gate_rms_bwd_2304",
                    "mc3_norm_bwd_2304",
                    "mc1_norm_cat_fwd_2304",
                    "mc1_gate_rms_fwd_2304",
                    "mc1_gate_rms_bwd_2304",
                    "mc1_norm_cat_bwd_2304",
                ],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_100a,code=sm_100a", "--use_fast_math"],
                build_directory=str(build_dir),
                verbose=False,
            )
            fcntl.flock(lf, fcntl.LOCK_UN)
        return _CUDA_MOD
    except Exception:
        _CUDA_LOAD_FAILED = True
        return None
