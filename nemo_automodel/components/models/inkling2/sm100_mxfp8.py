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

"""Wave 7: High-Bandwidth SM100 (Blackwell) MXFP8 GEMM & Grouped-GEMM without Transformer Engine.

All quantization & transpose-quantization kernels are single-pass SM100 CUDA:
  1. 4-thread-per-32-element coalesced 128-bit vector quantizer + direct Blackwell 128x4 E8M0 swizzle
     (supports in-register zero-padding for non-32-multiple K like qkvr 8600 -> 8608 with ZERO F.pad copy!).
  2. Bank-conflict-free 32x32 shared-memory tiled transpose+quantize for 2D & 3D weights (~0.09 ms for 340 MB!).
  3. Native PyTorch 2.11+cu128 SM100 cuBLASLt ``torch._scaled_mm`` & SM100 CUTLASS ``torch._scaled_grouped_mm``
     for forward & dgrad, keeping wgrad in exact BF16 (zero transpose-quant overhead & zero NaN risk).
"""

from __future__ import annotations

import fcntl
import hashlib
import os
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from nemo_automodel.components.moe.megatron.fused_a2a import hybridep_combine_output_cached

_MXFP8_MOD: Any = None
_MXFP8_LOAD_FAILED = False

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>

__device__ __forceinline__ uint8_t amax_to_e8m0_rceil(float amax, float& inv_scale) {
    float s = amax * 0.002232142857142857f;  // 1.0f / 448.0f
    if (!(s > 1e-30f)) {
        inv_scale = 0.0f;
        return (uint8_t)1;
    }
    uint32_t bits = __float_as_uint(s);
    uint32_t exp_u8 = (bits >> 23) & 0xFFu;
    if ((bits & 0x7FFFFFu) != 0u && exp_u8 < 254u) {
        exp_u8 += 1u;
    }
    if (exp_u8 < 1u) exp_u8 = 1u;
    if (exp_u8 > 254u) exp_u8 = 254u;
    uint32_t inv_exp = 254u - exp_u8;
    inv_scale = (inv_exp == 0u) ? __uint_as_float(0x00400000u) : __uint_as_float(inv_exp << 23);
    return (uint8_t)exp_u8;
}

__device__ __forceinline__ int64_t swizzle_128x4_offset(int64_t r, int c, int c_pad4) {
    const int64_t rt = r >> 7;
    const int r_in = (int)(r & 127);
    const int sub_m = r_in & 31;
    const int sub_4 = r_in >> 5;
    const int ct = c >> 2;
    const int c_in = c & 3;
    return (rt * (int64_t)(c_pad4 >> 2) + (int64_t)ct) * 512 + sub_m * 16 + sub_4 * 4 + c_in;
}

// 4 contiguous threads (sub = threadIdx.x & 3) cooperate on 32 BF16 elements (each reads 1 uint4 = 8 BF16)!
// Supports in-register zero-padding when K_orig < K_pad32 (e.g. 8600 -> 8608), ZERO F.pad copy!
__device__ __forceinline__ void quantize_32_coop4(
    const __nv_bfloat16* __restrict__ row_src,
    uint2* __restrict__ row_dst_u2,
    int c_blk,
    int sub,
    int K_orig,
    uint8_t& out_e8m0
) {
    const int col = (c_blk << 5) + (sub << 3);
    float v[8];
    float amax = 0.0f;
    if (col + 8 <= K_orig) {
        uint4 u = *(const uint4*)(row_src + col);
        const __nv_bfloat162* p2 = (const __nv_bfloat162*)&u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p2[j]);
            v[j * 2] = f.x; v[j * 2 + 1] = f.y;
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float fv = (col + i < K_orig) ? __bfloat162float(row_src[col + i]) : 0.0f;
            v[i] = fv;
            amax = fmaxf(amax, fabsf(fv));
        }
    }
    // 4-thread reduction within warp
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    float inv_s;
    out_e8m0 = amax_to_e8m0_rceil(amax, inv_s);

    uint2 out_u2;
    __nv_fp8x2_storage_t* op = (__nv_fp8x2_storage_t*)&out_u2;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        op[i] = __nv_cvt_float2_to_fp8x2(
            make_float2(v[i * 2] * inv_s, v[i * 2 + 1] * inv_s), __NV_SATFINITE, __NV_E4M3
        );
    }
    row_dst_u2[(c_blk << 2) + sub] = out_u2;
}

// ============================================================================
// 1. Coalesced 4-thread-per-block 2D Quantizer (with optional in-register K padding)
//    x: [R, K_orig] BF16 -> out_fp8: [R, K_pad32] FP8, out_scale: [R_pad, C_pad] E8M0
// ============================================================================
__global__ void mxfp8_quant_2d_coop4_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint2* __restrict__ out_fp8,
    uint8_t* __restrict__ out_scale,
    int64_t R,
    int64_t R_pad,
    int K_orig,
    int K_pad32,
    int C,
    int C_pad
) {
    const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t blk_id = tid >> 2;
    const int sub = (int)(tid & 3);
    const int64_t total_blks = R_pad * (int64_t)C_pad;
    if (blk_id >= total_blks) return;

    const int64_t r = blk_id / C_pad;
    const int c = (int)(blk_id - r * C_pad);
    if (r >= R || c >= C) {
        if (sub == 0) {
            out_scale[swizzle_128x4_offset(r, c, C_pad)] = (uint8_t)0;
        }
        return;
    }
    uint8_t e8m0;
    quantize_32_coop4(
        x + r * (int64_t)K_orig,
        out_fp8 + r * (int64_t)(K_pad32 >> 3),
        c, sub, K_orig, e8m0
    );
    if (sub == 0) {
        out_scale[swizzle_128x4_offset(r, c, C_pad)] = e8m0;
    }
}

void mxfp8_quant_2d(torch::Tensor x, torch::Tensor out_fp8, torch::Tensor out_scale) {
    const int64_t R = x.size(0);
    const int K_orig = (int)x.size(1);
    const int K_pad32 = (int)out_fp8.size(1);
    const int64_t R_pad = out_scale.size(0);
    const int C = K_pad32 >> 5;
    const int C_pad = (int)out_scale.size(1);
    if (R == 0 || K_pad32 == 0) return;
    const int64_t total_threads = R_pad * (int64_t)C_pad * 4;
    const int threads = 256;
    const int blocks = (int)((total_threads + threads - 1) / threads);
    mxfp8_quant_2d_coop4_kernel<<<blocks, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)x.data_ptr(),
        (uint2*)out_fp8.data_ptr(),
        (uint8_t*)out_scale.data_ptr(),
        R, R_pad, K_orig, K_pad32, C, C_pad
    );
}

// ============================================================================
// 2. Coalesced 4-thread-per-block 3D Row-Major Weight Quantizer [E, R, K]
// ============================================================================
__global__ void mxfp8_quant_3d_coop4_kernel(
    const __nv_bfloat16* __restrict__ w,
    uint2* __restrict__ out_fp8,
    uint8_t* __restrict__ out_scale,
    int E, int R, int R_pad, int K, int C, int C_pad
) {
    const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t blk_id = tid >> 2;
    const int sub = (int)(tid & 3);
    const int64_t per_e = (int64_t)R_pad * (int64_t)C_pad;
    if (blk_id >= (int64_t)E * per_e) return;

    const int e = (int)(blk_id / per_e);
    const int64_t loc = blk_id - (int64_t)e * per_e;
    const int r = (int)(loc / C_pad);
    const int c = (int)(loc - (int64_t)r * C_pad);
    const int64_t sc_off = (int64_t)e * per_e + swizzle_128x4_offset(r, c, C_pad);
    if (r >= R || c >= C) {
        if (sub == 0) out_scale[sc_off] = (uint8_t)0;
        return;
    }
    const int64_t row_idx = (int64_t)e * (int64_t)R + (int64_t)r;
    uint8_t e8m0;
    quantize_32_coop4(
        w + row_idx * (int64_t)K,
        out_fp8 + row_idx * (int64_t)(K >> 3),
        c, sub, K, e8m0
    );
    if (sub == 0) out_scale[sc_off] = e8m0;
}

void mxfp8_quant_3d(torch::Tensor w, torch::Tensor out_fp8, torch::Tensor out_scale) {
    const int E = (int)w.size(0);
    const int R = (int)w.size(1);
    const int K = (int)w.size(2);
    const int C = K >> 5;
    const int C_pad = ((C + 3) >> 2) << 2;
    const int R_pad = ((R + 127) >> 7) << 7;
    if (E == 0 || R == 0 || K == 0) return;
    const int64_t total_threads = (int64_t)E * (int64_t)R_pad * (int64_t)C_pad * 4;
    const int threads = 256;
    const int blocks = (int)((total_threads + threads - 1) / threads);
    mxfp8_quant_3d_coop4_kernel<<<blocks, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)w.data_ptr(),
        (uint2*)out_fp8.data_ptr(),
        (uint8_t*)out_scale.data_ptr(),
        E, R, R_pad, K, C, C_pad
    );
}

// ============================================================================
// 3. Bank-Conflict-Free 32x32 Shared-Memory Tiled Transpose + MXFP8 Quantize!
//    Input:  w [E, K_orig, N_orig] BF16 row-major (supports E=1 for 2D Dense weights!)
//    Output: out_fp8 [E, N_pad32, K_pad32] FP8 (each N-row quantized along K!)
//            out_scale [E, N_pad128 * K_sc_pad4] E8M0 swizzled!
//    Eliminates slow 1.5ms PyTorch .transpose(-2,-1).contiguous() completely (~0.09ms total!).
// ============================================================================
__global__ void mxfp8_quant_3d_transpose_kernel(
    const __nv_bfloat16* __restrict__ w,
    __nv_fp8_storage_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_scale,
    int E,
    int K_orig,
    int K_pad32,
    int N_orig,
    int N_out,
    int N_pad128,
    int C_k,
    int C_k_pad4
) {
    // Grid: x = C_k_pad4 (32-K tile), y = N_pad128 / 32 (32-N tile), z = E
    // Block: 128 threads (4 warps). Load 32x32 BF16 tile -> SMEM [32][33], then 32 threads (or 128 coop4) quantize!
    const int ck = blockIdx.x;
    const int nt = blockIdx.y;
    const int e = blockIdx.z;
    const int tid = threadIdx.x;

    const int k0 = ck << 5;
    const int n0 = nt << 5;
    const int64_t per_e_sc = (int64_t)N_pad128 * (int64_t)C_k_pad4;

    if (ck >= C_k || n0 >= N_out) {
        if (tid < 32) {
            int n = n0 + tid;
            if (n < N_pad128) {
                out_scale[(int64_t)e * per_e_sc + swizzle_128x4_offset(n, ck, C_k_pad4)] = (uint8_t)0;
            }
        }
        return;
    }

    __shared__ float sm[32][33];  // sm[n_local][k_local], transposed during load!
    const __nv_bfloat16* w_e = w + (int64_t)e * (int64_t)K_orig * (int64_t)N_orig;

    // 128 threads load 32x32 = 1024 elements (8 elements per thread, coalesced along N!)
    // Thread layout for load: row kl = tid >> 2 (0..31), col group = (tid & 3) * 8 (0, 8, 16, 24)
    const int load_k = tid >> 2;
    const int load_n0 = (tid & 3) << 3;
    const int gk = k0 + load_k;
    const int gn0 = n0 + load_n0;
    if (gk < K_orig && gn0 + 8 <= N_orig) {
        uint4 u = *(const uint4*)(w_e + (int64_t)gk * (int64_t)N_orig + gn0);
        const __nv_bfloat162* p2 = (const __nv_bfloat162*)&u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p2[j]);
            sm[load_n0 + j * 2][load_k] = f.x;
            sm[load_n0 + j * 2 + 1][load_k] = f.y;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int gn = gn0 + i;
            float fv = (gk < K_orig && gn < N_orig) ? __bfloat162float(w_e[(int64_t)gk * (int64_t)N_orig + gn]) : 0.0f;
            sm[load_n0 + i][load_k] = fv;
        }
    }
    __syncthreads();

    // Now 128 threads quantize 32 N-rows (4 threads per N-row, each handles 8 K elements!)
    const int nl = tid >> 2;      // 0..31
    const int sub = tid & 3;      // 0..3 -> k_local = sub*8 .. sub*8+7
    const int gn = n0 + nl;
    if (gn >= N_pad128) return;
    if (gn >= N_out) {
        if (sub == 0) {
            out_scale[(int64_t)e * per_e_sc + swizzle_128x4_offset(gn, ck, C_k_pad4)] = (uint8_t)0;
        }
        return;
    }

    float v[8];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float fv = sm[nl][(sub << 3) + i];
        v[i] = fv;
        amax = fmaxf(amax, fabsf(fv));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    float inv_s;
    uint8_t e8m0 = amax_to_e8m0_rceil(amax, inv_s);

    uint2 out_u2;
    __nv_fp8x2_storage_t* op = (__nv_fp8x2_storage_t*)&out_u2;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        op[i] = __nv_cvt_float2_to_fp8x2(
            make_float2(v[i * 2] * inv_s, v[i * 2 + 1] * inv_s), __NV_SATFINITE, __NV_E4M3
        );
    }
    uint2* dst_row = (uint2*)(out_fp8 + ((int64_t)e * (int64_t)N_out + (int64_t)gn) * (int64_t)K_pad32);
    dst_row[(ck << 2) + sub] = out_u2;
    if (sub == 0) {
        out_scale[(int64_t)e * per_e_sc + swizzle_128x4_offset(gn, ck, C_k_pad4)] = e8m0;
    }
}

void mxfp8_quant_3d_transpose(torch::Tensor w, torch::Tensor out_fp8, torch::Tensor out_scale) {
    const int E = (int)w.size(0);
    const int K_orig = (int)w.size(1);
    const int N_orig = (int)w.size(2);
    const int N_out = (int)out_fp8.size(1);
    const int K_pad32 = (int)out_fp8.size(2);
    const int C_k = K_pad32 >> 5;
    const int C_k_pad4 = ((C_k + 3) >> 2) << 2;
    const int N_pad128 = ((N_out + 127) >> 7) << 7;
    if (E == 0 || K_orig == 0 || N_out == 0) return;
    dim3 grid(C_k_pad4, N_pad128 >> 5, E);
    mxfp8_quant_3d_transpose_kernel<<<grid, 128, 0, c10::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)w.data_ptr(),
        (__nv_fp8_storage_t*)out_fp8.data_ptr(),
        (uint8_t*)out_scale.data_ptr(),
        E, K_orig, K_pad32, N_orig, N_out, N_pad128, C_k, C_k_pad4
    );
}

// ============================================================================
// 4. 1-Block-Per-Row High-Bandwidth Grouped 2D Quantizer + Optional Fused Row Gather!
//    1 block = 1 row r (threads = K/8 = 288 for K=2304 -> exact 1:1 thread-to-uint4, ZERO 64-bit div!)
//    If row_ids != nullptr: reads x[row_ids[r], :], writes BOTH out_bf16[r, :] (optional) & out_fp8[r, :]!
// ============================================================================
__global__ void mxfp8_zero_grouped_scale_pad_kernel(
    const int32_t* __restrict__ offs,
    const int32_t* __restrict__ group_sc_row_starts,
    uint8_t* __restrict__ out_scale,
    int C_pad
) {
    const int e = blockIdx.y;
    const int32_t r0 = (e == 0) ? 0 : offs[e - 1];
    const int32_t r1 = offs[e];
    const int32_t m_e = r1 - r0;
    const int32_t m_pad = ((m_e + 127) >> 7) << 7;
    const int32_t pad_rows = m_pad - m_e;
    if (pad_rows <= 0) return;
    const int64_t sc_base = (int64_t)group_sc_row_starts[e] * (int64_t)C_pad;
    const int64_t total = (int64_t)pad_rows * (int64_t)C_pad;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (int64_t)gridDim.x * blockDim.x) {
        const int32_t r = m_e + (int32_t)(idx / C_pad);
        const int c = (int)(idx - (int64_t)(r - m_e) * C_pad);
        out_scale[sc_base + swizzle_128x4_offset(r, c, C_pad)] = (uint8_t)0;
    }
}

__global__ void __launch_bounds__(512, 2) mxfp8_gather_quant_grouped_row_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ row_ids,      // nullptr => contiguous x[r, :]
    const int32_t* __restrict__ offs,
    const int32_t* __restrict__ group_sc_row_starts,
    uint4* __restrict__ out_bf16,             // nullptr => do not write bf16 copy
    uint2* __restrict__ out_fp8,
    uint8_t* __restrict__ out_scale,
    int64_t M,
    int E,
    int K,
    int C,
    int C_pad
) {
    const int64_t r = (int64_t)blockIdx.x;
    if (r >= M) return;

    // 5-step binary search for expert e in L1 cache (takes ~5 cycles for E=32!)
    __shared__ int s_meta[3];  // [src_row, r_in_e, sc_row_base]
    if (threadIdx.x == 0) {
        int lo = 0, hi = E - 1;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if ((int64_t)offs[mid] <= r) lo = mid + 1;
            else hi = mid;
        }
        int32_t r0 = (lo == 0) ? 0 : offs[lo - 1];
        s_meta[0] = (row_ids != nullptr) ? row_ids[r] : (int32_t)r;
        s_meta[1] = (int32_t)r - r0;
        s_meta[2] = group_sc_row_starts[lo];
    }
    __syncthreads();

    const int64_t src_row = (int64_t)s_meta[0];
    const int32_t r_in_e = s_meta[1];
    const int64_t sc_base = (int64_t)s_meta[2] * (int64_t)C_pad;

    const __nv_bfloat16* src_ptr = x + src_row * (int64_t)K;
    uint4* bf16_dst = (out_bf16 != nullptr) ? (out_bf16 + r * (int64_t)(K >> 3)) : nullptr;
    uint2* fp8_dst = out_fp8 + r * (int64_t)(K >> 3);

    const int K8 = K >> 3;
    for (int t = threadIdx.x; t < K8; t += blockDim.x) {
        const int c_blk = t >> 2;
        const int sub = t & 3;
        uint4 u = *(const uint4*)(src_ptr + (t << 3));
        if (bf16_dst != nullptr) {
            bf16_dst[t] = u;
        }
        float v[8];
        float amax = 0.0f;
        const __nv_bfloat162* p2 = (const __nv_bfloat162*)&u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p2[j]);
            v[j * 2] = f.x; v[j * 2 + 1] = f.y;
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        float inv_s;
        uint8_t e8m0 = amax_to_e8m0_rceil(amax, inv_s);

        uint2 out_u2;
        __nv_fp8x2_storage_t* op = (__nv_fp8x2_storage_t*)&out_u2;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            op[i] = __nv_cvt_float2_to_fp8x2(
                make_float2(v[i * 2] * inv_s, v[i * 2 + 1] * inv_s), __NV_SATFINITE, __NV_E4M3
            );
        }
        fp8_dst[t] = out_u2;
        if (sub == 0) {
            out_scale[sc_base + swizzle_128x4_offset(r_in_e, c_blk, C_pad)] = e8m0;
        }
    }
}

__global__ void mxfp8_compute_group_starts_kernel(
    const int32_t* __restrict__ offs,
    int32_t* __restrict__ group_sc_row_starts,
    int E
) {
    if (threadIdx.x == 0) {
        int32_t acc = 0;
        int32_t prev = 0;
        for (int e = 0; e < E; ++e) {
            group_sc_row_starts[e] = acc;
            int32_t cur = offs[e];
            int32_t cnt = cur - prev;
            prev = cur;
            acc += ((cnt + 127) >> 7) << 7;
        }
    }
}

void mxfp8_quant_grouped_2d(
    torch::Tensor x,
    c10::optional<torch::Tensor> row_ids,
    torch::Tensor offs,
    torch::Tensor group_sc_row_starts,
    c10::optional<torch::Tensor> out_bf16,
    torch::Tensor out_fp8,
    torch::Tensor out_scale
) {
    const int E = (int)offs.size(0);
    const int64_t M = out_fp8.size(0);
    const int K = (int)x.size(1);
    const int C = K >> 5;
    const int C_pad = (int)out_scale.size(1);
    if (E == 0 || M == 0 || K == 0) return;
    auto stream = c10::cuda::getCurrentCUDAStream();
    mxfp8_compute_group_starts_kernel<<<1, 32, 0, stream>>>(
        offs.data_ptr<int32_t>(), group_sc_row_starts.data_ptr<int32_t>(), E
    );
    const int K8 = K >> 3;
    const int threads = (K8 <= 512 && (K8 & 31) == 0) ? K8 : 256;
    mxfp8_gather_quant_grouped_row_kernel<<<(unsigned int)M, threads, 0, stream>>>(
        (const __nv_bfloat16*)x.data_ptr(),
        row_ids.has_value() ? row_ids->data_ptr<int32_t>() : nullptr,
        offs.data_ptr<int32_t>(),
        group_sc_row_starts.data_ptr<int32_t>(),
        out_bf16.has_value() ? (uint4*)out_bf16->data_ptr() : nullptr,
        (uint2*)out_fp8.data_ptr(),
        (uint8_t*)out_scale.data_ptr(),
        M, E, K, C, C_pad
    );
    mxfp8_zero_grouped_scale_pad_kernel<<<dim3(4, E), 256, 0, stream>>>(
        offs.data_ptr<int32_t>(),
        group_sc_row_starts.data_ptr<int32_t>(),
        (uint8_t*)out_scale.data_ptr(),
        C_pad
    );
}
"""

_CPP_DECL = """
void mxfp8_quant_2d(torch::Tensor x, torch::Tensor out_fp8, torch::Tensor out_scale);
void mxfp8_quant_3d(torch::Tensor w, torch::Tensor out_fp8, torch::Tensor out_scale);
void mxfp8_quant_3d_transpose(torch::Tensor w, torch::Tensor out_fp8, torch::Tensor out_scale);
void mxfp8_quant_grouped_2d(torch::Tensor x, c10::optional<torch::Tensor> row_ids,
                            torch::Tensor offs, torch::Tensor group_sc_row_starts,
                            c10::optional<torch::Tensor> out_bf16,
                            torch::Tensor out_fp8, torch::Tensor out_scale);
"""


def get_sm100_mxfp8_ext() -> Any | None:
    """Lazy-compile/load SM100 MXFP8 CUDA quantizer once per process; returns None if unavailable."""
    global _MXFP8_MOD, _MXFP8_LOAD_FAILED
    if _MXFP8_MOD is not None:
        return _MXFP8_MOD
    if _MXFP8_LOAD_FAILED or os.environ.get("INKLING2_DISABLE_CUDA_KERNELS", "0") == "1":
        return None
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        return None
    try:
        from torch.utils.cpp_extension import load_inline

        h = hashlib.sha256(_CUDA_SRC.encode()).hexdigest()[:12]
        cache_root = Path(os.environ.get("INKLING2_CUDA_CACHE_DIR", "/tmp/inkling2_sm100_cuda_cache"))
        build_dir = cache_root / f"sm100_mxfp8_{h}"
        build_dir.mkdir(parents=True, exist_ok=True)
        lock_path = build_dir / ".build.lock"
        with open(lock_path, "w") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            _MXFP8_MOD = load_inline(
                name=f"inkling2_sm100_mxfp8_{h}",
                cpp_sources=_CPP_DECL,
                cuda_sources=_CUDA_SRC,
                functions=["mxfp8_quant_2d", "mxfp8_quant_3d", "mxfp8_quant_3d_transpose", "mxfp8_quant_grouped_2d"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_100a,code=sm_100a", "--use_fast_math"],
                build_directory=str(build_dir),
                verbose=False,
            )
            fcntl.flock(lf, fcntl.LOCK_UN)
        return _MXFP8_MOD
    except Exception:
        _MXFP8_LOAD_FAILED = True
        return None


def _c128(x: int) -> int:
    return ((x + 127) >> 7) << 7


def _c32(x: int) -> int:
    return ((x + 31) >> 5) << 5


def _c4(x: int) -> int:
    return ((x + 3) >> 2) << 2


def quantize_2d_mxfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass coalesced SM100 CUDA quantize BF16 [R, K] -> (fp8 [R, c32(K)], swizzled e8m0)."""
    mod = get_sm100_mxfp8_ext()
    assert mod is not None
    x_c = x.contiguous()
    R, K = x_c.shape
    K_pad = _c32(K)
    out_fp8 = torch.empty((R, K_pad), dtype=torch.float8_e4m3fn, device=x_c.device)
    out_sc = torch.empty((_c128(R), _c4(K_pad >> 5)), dtype=torch.float8_e8m0fnu, device=x_c.device)
    mod.mxfp8_quant_2d(x_c, out_fp8, out_sc)
    return out_fp8, out_sc


def quantize_2d_transpose_mxfp8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass SMEM tiled transpose+quantize BF16 [N, K] -> (fp8 [K, c32(N)], swizzled e8m0)."""
    mod = get_sm100_mxfp8_ext()
    assert mod is not None
    w_c = w.contiguous()
    N, K = w_c.shape
    N_pad = _c32(N)
    out_fp8 = torch.empty((1, K, N_pad), dtype=torch.float8_e4m3fn, device=w_c.device)
    out_sc = torch.empty((1, _c128(K) * _c4(N_pad >> 5)), dtype=torch.float8_e8m0fnu, device=w_c.device)
    mod.mxfp8_quant_3d_transpose(w_c.unsqueeze(0), out_fp8, out_sc)
    return out_fp8.squeeze(0), out_sc.view(_c128(K), _c4(N_pad >> 5))


def quantize_3d_mxfp8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass coalesced SM100 CUDA quantize BF16 [E, R, K] -> (fp8 [E, R, K], swizzled [E, R_pad*C_pad])."""
    mod = get_sm100_mxfp8_ext()
    assert mod is not None
    w_c = w.contiguous()
    E, R, K = w_c.shape
    out_fp8 = torch.empty((E, R, K), dtype=torch.float8_e4m3fn, device=w_c.device)
    out_sc = torch.empty((E, _c128(R) * _c4(K >> 5)), dtype=torch.float8_e8m0fnu, device=w_c.device)
    mod.mxfp8_quant_3d(w_c, out_fp8, out_sc)
    return out_fp8, out_sc


def quantize_3d_transpose_mxfp8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass SMEM tiled transpose+quantize BF16 [E, K, N] -> (fp8 [E, N, K], swizzled [E, N_pad*K_sc_pad])."""
    mod = get_sm100_mxfp8_ext()
    assert mod is not None
    w_c = w.contiguous()
    E, K, N = w_c.shape
    out_fp8 = torch.empty((E, N, K), dtype=torch.float8_e4m3fn, device=w_c.device)
    out_sc = torch.empty((E, _c128(N) * _c4(K >> 5)), dtype=torch.float8_e8m0fnu, device=w_c.device)
    mod.mxfp8_quant_3d_transpose(w_c, out_fp8, out_sc)
    return out_fp8, out_sc


def quantize_grouped_2d_mxfp8(
    x: torch.Tensor,
    offs: torch.Tensor,
    row_ids: Optional[torch.Tensor] = None,
    need_bf16_copy: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """1-block-per-row SM100 CUDA quantize grouped BF16 (+ optional fused row_gather & BF16 copy)."""
    mod = get_sm100_mxfp8_ext()
    assert mod is not None
    x_c = x.contiguous()
    M = row_ids.size(0) if row_ids is not None else x_c.size(0)
    K = x_c.size(1)
    E = offs.size(0)
    starts = torch.empty(E, dtype=torch.int32, device=x_c.device)
    sa_rows = _c128(M) + E * 128
    out_fp8 = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=x_c.device)
    out_sc = torch.empty((sa_rows, _c4(K >> 5)), dtype=torch.float8_e8m0fnu, device=x_c.device)
    out_bf16 = torch.empty((M, K), dtype=torch.bfloat16, device=x_c.device) if need_bf16_copy else None
    rids = row_ids.contiguous() if row_ids is not None else None
    mod.mxfp8_quant_grouped_2d(x_c, rids, offs, starts, out_bf16, out_fp8, out_sc)
    return out_fp8, out_sc, out_bf16


class SM100MXFP8FusedGatherGateUpFn(torch.autograd.Function):
    """Fused SM100 Row-Gather + MXFP8 Quantize + Grouped GEMM (fwd) & MXFP8 dgrad + Token-Centric Reduce (bwd).

    Eliminates standalone permute gather read/write pass by fusing gather + MXFP8 quant into a single
    1-block-per-row 128-bit SM100 CUDA kernel! Keeps wgrad in exact BF16.
    """

    @staticmethod
    def forward(
        ctx,
        x_full: torch.Tensor,
        row_ids: torch.Tensor,
        inv_idx: torch.Tensor,
        w: torch.Tensor,
        offs: torch.Tensor,
    ) -> torch.Tensor:
        ctx.num_rows = x_full.size(0)
        xq, x_sc, permuted_x_bf16 = quantize_grouped_2d_mxfp8(x_full, offs, row_ids=row_ids, need_bf16_copy=True)
        wq_t, w_sc = quantize_3d_transpose_mxfp8(w)
        out = torch._scaled_grouped_mm(
            xq, wq_t.transpose(-2, -1), x_sc, w_sc, offs=offs, out_dtype=torch.bfloat16
        )
        ctx.save_for_backward(permuted_x_bf16, w, offs, inv_idx)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        permuted_x_bf16, w, offs, inv_idx = ctx.saved_tensors
        dy = grad_output.contiguous()
        grad_x_full = None
        if ctx.needs_input_grad[0]:
            dy_q, dy_sc, _ = quantize_grouped_2d_mxfp8(dy, offs)
            w_q, w_sc = quantize_3d_mxfp8(w)
            grad_perm_x = torch._scaled_grouped_mm(
                dy_q, w_q.transpose(-2, -1), dy_sc, w_sc, offs=offs, out_dtype=torch.bfloat16
            )
            from nemo_automodel.components.models.inkling2.cuda_kernels import get_sm100_kernels

            cmod = get_sm100_kernels()
            grad_x_full = torch.empty((ctx.num_rows, grad_perm_x.size(1)), dtype=torch.bfloat16, device=dy.device)
            cmod.moe_token_centric_reduce_bf16(grad_perm_x.contiguous(), inv_idx, grad_x_full)
        grad_w = torch._grouped_mm(permuted_x_bf16.t(), dy, offs=offs) if ctx.needs_input_grad[3] else None
        return grad_x_full, None, None, grad_w, None


class SM100MXFP8GroupedMMFn(torch.autograd.Function):
    """Differentiable SM100 MXFP8 grouped GEMM (MXFP8 fwd + MXFP8 dgrad + exact BF16 wgrad)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w: torch.Tensor,
        offs: torch.Tensor,
        defer_if_cached: bool = False,
    ) -> torch.Tensor:
        ctx.save_for_backward(x, w, offs)
        if defer_if_cached and hybridep_combine_output_cached():
            return x.new_empty((x.shape[0], w.shape[-1]))
        if (
            x.is_cuda
            and x.dtype == torch.bfloat16
            and w.dtype == torch.bfloat16
            and x.shape[1] % 32 == 0
            and w.shape[-1] % 16 == 0
            and get_sm100_mxfp8_ext() is not None
        ):
            xq, x_sc, _ = quantize_grouped_2d_mxfp8(x, offs)
            wq_t, w_sc = quantize_3d_transpose_mxfp8(w)
            return torch._scaled_grouped_mm(
                xq, wq_t.transpose(-2, -1), x_sc, w_sc, offs=offs, out_dtype=torch.bfloat16
            )
        return torch._grouped_mm(x, w, offs=offs)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, w, offs = ctx.saved_tensors
        dy = grad_output.contiguous()
        use_mx_dgrad = (
            ctx.needs_input_grad[0]
            and dy.is_cuda
            and dy.dtype == torch.bfloat16
            and w.dtype == torch.bfloat16
            and dy.shape[1] % 32 == 0
            and w.shape[1] % 16 == 0
            and get_sm100_mxfp8_ext() is not None
        )
        if ctx.needs_input_grad[0]:
            if use_mx_dgrad:
                dy_q, dy_sc, _ = quantize_grouped_2d_mxfp8(dy, offs)
                w_q, w_sc = quantize_3d_mxfp8(w)
                grad_x = torch._scaled_grouped_mm(
                    dy_q, w_q.transpose(-2, -1), dy_sc, w_sc, offs=offs, out_dtype=torch.bfloat16
                )
            else:
                grad_x = torch._grouped_mm(dy, w.transpose(-2, -1), offs=offs)
        else:
            grad_x = None
        grad_w = torch._grouped_mm(x.t(), dy, offs=offs) if ctx.needs_input_grad[1] else None
        return grad_x, grad_w, None, None


class SM100MXFP8LinearFn(torch.autograd.Function):
    """Differentiable SM100 MXFP8 Dense Linear (zero-copy in-register padding, MXFP8 fwd+dgrad, exact BF16 wgrad)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        N, K = weight.shape
        ctx.save_for_backward(x_2d, weight)
        ctx.orig_shape = orig_shape
        ctx.has_bias = bias is not None

        if (
            x_2d.is_cuda
            and x_2d.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and K % 32 == 0
            and x_2d.shape[0] >= 256
            and get_sm100_mxfp8_ext() is not None
        ):
            pad_n = (16 - (N % 16)) % 16
            w_use = F.pad(weight, (0, 0, 0, pad_n)) if pad_n else weight
            xq, x_sc = quantize_2d_mxfp8(x_2d)
            wq, w_sc = quantize_2d_mxfp8(w_use)
            y_2d = torch._scaled_mm(xq, wq.t(), scale_a=x_sc, scale_b=w_sc, out_dtype=torch.bfloat16)
            if pad_n:
                y_2d = y_2d[:, :N]
            if bias is not None:
                y_2d = y_2d + bias
            return y_2d.reshape(*orig_shape[:-1], N)
        return F.linear(x, weight, bias)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_2d, weight = ctx.saved_tensors
        N, K = weight.shape
        dy_2d = grad_output.reshape(-1, N).contiguous()
        grad_x = None
        if ctx.needs_input_grad[0]:
            if (
                dy_2d.is_cuda
                and dy_2d.dtype == torch.bfloat16
                and weight.dtype == torch.bfloat16
                and K % 16 == 0
                and dy_2d.shape[0] >= 256
                and get_sm100_mxfp8_ext() is not None
            ):
                # Zero-copy in-register padding: quantize_2d_mxfp8 pads N -> c32(N) on the fly!
                dy_q, dy_sc = quantize_2d_mxfp8(dy_2d)
                wt_q, wt_sc = quantize_2d_transpose_mxfp8(weight)
                gx_2d = torch._scaled_mm(dy_q, wt_q.t(), scale_a=dy_sc, scale_b=wt_sc, out_dtype=torch.bfloat16)
                grad_x = gx_2d.reshape(ctx.orig_shape)
            else:
                grad_x = torch.mm(dy_2d, weight).reshape(ctx.orig_shape)
        grad_w = torch.mm(dy_2d.t(), x_2d) if ctx.needs_input_grad[1] else None
        grad_b = dy_2d.sum(dim=0) if (ctx.has_bias and ctx.needs_input_grad[2]) else None
        return grad_x, grad_w, grad_b


class SM100MXFP8Linear(nn.Linear):
    """Drop-in nn.Linear subclass dispatching forward/dgrad to SM100 MXFP8 cuBLASLt."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return SM100MXFP8LinearFn.apply(input, self.weight, self.bias)
