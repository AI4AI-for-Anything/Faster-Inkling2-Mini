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

"""Fused Triton kernels for Inkling2 MessageController + RMSNorm (1-way and Strike #4 3-way Q/K/V)."""

from __future__ import annotations

import os

import torch

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:
    HAVE_TRITON = False


def _get_cuda_mc_mod(H: int, *tensors: torch.Tensor):
    if H != 2304 or os.environ.get("INKLING2_CUDA_MC", "1") == "0":
        return None
    for t in tensors:
        if t.dtype not in (torch.bfloat16, torch.float32):
            return None
    from .cuda_kernels import get_sm100_kernels

    return get_sm100_kernels()

if HAVE_TRITON:

    @triton.jit
    def _fast_tanh(x, HW_TANH: tl.constexpr):
        if HW_TANH:
            return tl.inline_asm_elementwise(
                "tanh.approx.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1
            )
        s = tl.where(x >= 0.0, 1.0, -1.0)
        e = tl.math.exp2(-2.8853900817779268 * tl.abs(x))
        return s * (1.0 - e) / (1.0 + e)

    @triton.jit
    def _mc_norm_cat_fwd(DEST, MSG, OUT, INV_D, INV_M, H: tl.constexpr, BLOCK_H: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        d = tl.load(DEST + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(MSG + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        inv_d = tl.rsqrt(tl.sum(d * d, axis=0) / H + 1e-6)
        inv_m = tl.rsqrt(tl.sum(m * m, axis=0) / H + 1e-6)
        tl.store(INV_D + row, inv_d)
        tl.store(INV_M + row, inv_m)
        tl.store(OUT + row * (2 * H) + offs, (d * inv_d).to(tl.bfloat16), mask=mask)
        tl.store(OUT + row * (2 * H) + H + offs, (m * inv_m).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _mc_gate_rms_fwd(
        DEST, MSG, GP, NW, OUT, INV_C, eps, H: tl.constexpr, BLOCK_H: tl.constexpr, HW_TANH: tl.constexpr
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        d = tl.load(DEST + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(MSG + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        g_pre = tl.load(GP + row * (2 * H) + offs, mask=mask, other=0.0).to(tl.float32)
        f_pre = tl.load(GP + row * (2 * H) + H + offs, mask=mask, other=0.0).to(tl.float32)
        nw = tl.load(NW + offs, mask=mask, other=0.0).to(tl.float32)
        g = _fast_tanh(g_pre, HW_TANH)
        f = _fast_tanh(f_pre, HW_TANH)
        c = (1.0 - f) * d + g * m
        inv_c = tl.rsqrt(tl.sum(c * c, axis=0) / H + eps)
        tl.store(INV_C + row, inv_c)
        y = c * inv_c * nw
        tl.store(OUT + row * H + offs, y.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _mc_gate_rms_bwd(
        GO,
        DEST,
        MSG,
        GP,
        NW,
        INV_C,
        GD,
        GM,
        GGP,
        GNW_PART,
        N,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
        ROWS_PER_PROG: tl.constexpr,
        HW_TANH: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        nw = tl.load(NW + offs, mask=mask, other=0.0).to(tl.float32)
        gnw_acc = tl.zeros([BLOCK_H], dtype=tl.float32)
        r_start = pid * ROWS_PER_PROG
        r_end = tl.minimum(r_start + ROWS_PER_PROG, N)
        for r in range(r_start, r_end):
            row = r.to(tl.int64)
            go = tl.load(GO + row * H + offs, mask=mask, other=0.0).to(tl.float32)
            d = tl.load(DEST + row * H + offs, mask=mask, other=0.0).to(tl.float32)
            m = tl.load(MSG + row * H + offs, mask=mask, other=0.0).to(tl.float32)
            g_pre = tl.load(GP + row * (2 * H) + offs, mask=mask, other=0.0).to(tl.float32)
            f_pre = tl.load(GP + row * (2 * H) + H + offs, mask=mask, other=0.0).to(tl.float32)
            inv_c = tl.load(INV_C + row).to(tl.float32)
            g = _fast_tanh(g_pre, HW_TANH)
            f = _fast_tanh(f_pre, HW_TANH)
            c = (1.0 - f) * d + g * m
            c_norm = c * inv_c
            gnw_acc += go * c_norm
            go_nw = go * nw
            dot = tl.sum(go_nw * c_norm, axis=0) / H
            gc = (go_nw - c_norm * dot) * inv_c
            tl.store(GD + row * H + offs, gc * (1.0 - f), mask=mask)
            tl.store(GM + row * H + offs, gc * g, mask=mask)
            gg = gc * m * (1.0 - g * g)
            gf = -gc * d * (1.0 - f * f)
            tl.store(GGP + row * (2 * H) + offs, gg.to(tl.bfloat16), mask=mask)
            tl.store(GGP + row * (2 * H) + H + offs, gf.to(tl.bfloat16), mask=mask)
        tl.store(GNW_PART + pid.to(tl.int64) * H + offs, gnw_acc, mask=mask)

    @triton.jit
    def _mc_norm_cat_bwd(
        GNORM, DEST, MSG, INV_D, INV_M, GD, GM, GD_OUT, GM_OUT, H: tl.constexpr, BLOCK_H: tl.constexpr
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        d = tl.load(DEST + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(MSG + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        gd_n = tl.load(GNORM + row * (2 * H) + offs, mask=mask, other=0.0).to(tl.float32)
        gm_n = tl.load(GNORM + row * (2 * H) + H + offs, mask=mask, other=0.0).to(tl.float32)
        inv_d = tl.load(INV_D + row).to(tl.float32)
        inv_m = tl.load(INV_M + row).to(tl.float32)
        dn = d * inv_d
        mn = m * inv_m
        dot_d = tl.sum(gd_n * dn, axis=0) / H
        dot_m = tl.sum(gm_n * mn, axis=0) / H
        gd_prev = tl.load(GD + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        gm_prev = tl.load(GM + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(GD_OUT + row * H + offs, (gd_prev + (gd_n - dn * dot_d) * inv_d).to(GD_OUT.dtype.element_ty), mask=mask)
        tl.store(GM_OUT + row * H + offs, (gm_prev + (gm_n - mn * dot_m) * inv_m).to(GM_OUT.dtype.element_ty), mask=mask)

    # =========================================================================
    # Strike #4: 3-Way Q/K/V Fused MessageController Kernels (read DEST once!)
    # =========================================================================
    @triton.jit
    def _mc3_norm_fwd(
        DEST, M0, M1, M2, DN, MN, INV_D, INV_M, N, H: tl.constexpr, BLOCK_H: tl.constexpr
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        nh = N.to(tl.int64) * H

        d = tl.load(DEST + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        inv_d = tl.rsqrt(tl.sum(d * d, axis=0) / H + 1e-6)
        tl.store(INV_D + row, inv_d)
        tl.store(DN + row * H + offs, (d * inv_d).to(tl.bfloat16), mask=mask)

        m0 = tl.load(M0 + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        inv_m0 = tl.rsqrt(tl.sum(m0 * m0, axis=0) / H + 1e-6)
        tl.store(INV_M + row, inv_m0)
        tl.store(MN + row * H + offs, (m0 * inv_m0).to(tl.bfloat16), mask=mask)

        m1 = tl.load(M1 + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        inv_m1 = tl.rsqrt(tl.sum(m1 * m1, axis=0) / H + 1e-6)
        tl.store(INV_M + N.to(tl.int64) + row, inv_m1)
        tl.store(MN + nh + row * H + offs, (m1 * inv_m1).to(tl.bfloat16), mask=mask)

        m2 = tl.load(M2 + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        inv_m2 = tl.rsqrt(tl.sum(m2 * m2, axis=0) / H + 1e-6)
        tl.store(INV_M + 2 * N.to(tl.int64) + row, inv_m2)
        tl.store(MN + 2 * nh + row * H + offs, (m2 * inv_m2).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _mc3_gate_rms_fwd(
        DEST,
        M0,
        M1,
        M2,
        GP_BAT,
        NW,
        OUT0,
        OUT1,
        OUT2,
        INV_C,
        N,
        eps,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
        HW_TANH: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        n64 = N.to(tl.int64)
        stride_gp_b = n64 * (2 * H)

        d = tl.load(DEST + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        nw = tl.load(NW + offs, mask=mask, other=0.0).to(tl.float32)

        # Way 0
        m0 = tl.load(M0 + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        g0 = _fast_tanh(tl.load(GP_BAT + row * (2 * H) + offs, mask=mask, other=0.0).to(tl.float32), HW_TANH)
        f0 = _fast_tanh(tl.load(GP_BAT + row * (2 * H) + H + offs, mask=mask, other=0.0).to(tl.float32), HW_TANH)
        c0 = (1.0 - f0) * d + g0 * m0
        ic0 = tl.rsqrt(tl.sum(c0 * c0, axis=0) / H + eps)
        tl.store(INV_C + row, ic0)
        tl.store(OUT0 + row * H + offs, (c0 * ic0 * nw).to(tl.bfloat16), mask=mask)

        # Way 1
        m1 = tl.load(M1 + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        g1 = _fast_tanh(tl.load(GP_BAT + stride_gp_b + row * (2 * H) + offs, mask=mask, other=0.0).to(tl.float32), HW_TANH)
        f1 = _fast_tanh(tl.load(GP_BAT + stride_gp_b + row * (2 * H) + H + offs, mask=mask, other=0.0).to(tl.float32), HW_TANH)
        c1 = (1.0 - f1) * d + g1 * m1
        ic1 = tl.rsqrt(tl.sum(c1 * c1, axis=0) / H + eps)
        tl.store(INV_C + n64 + row, ic1)
        tl.store(OUT1 + row * H + offs, (c1 * ic1 * nw).to(tl.bfloat16), mask=mask)

        # Way 2
        m2 = tl.load(M2 + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        g2 = _fast_tanh(tl.load(GP_BAT + 2 * stride_gp_b + row * (2 * H) + offs, mask=mask, other=0.0).to(tl.float32), HW_TANH)
        f2 = _fast_tanh(tl.load(GP_BAT + 2 * stride_gp_b + row * (2 * H) + H + offs, mask=mask, other=0.0).to(tl.float32), HW_TANH)
        c2 = (1.0 - f2) * d + g2 * m2
        ic2 = tl.rsqrt(tl.sum(c2 * c2, axis=0) / H + eps)
        tl.store(INV_C + 2 * n64 + row, ic2)
        tl.store(OUT2 + row * H + offs, (c2 * ic2 * nw).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _mc3_gate_rms_bwd(
        GO0,
        GO1,
        GO2,
        DEST,
        M0,
        M1,
        M2,
        GP_BAT,
        NW,
        INV_C,
        GD,
        GM0,
        GM1,
        GM2,
        GGP_BAT,
        GNW_PART,
        N,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
        ROWS_PER_PROG: tl.constexpr,
        HW_TANH: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        n64 = N.to(tl.int64)
        stride_gp_b = n64 * (2 * H)

        nw = tl.load(NW + offs, mask=mask, other=0.0).to(tl.float32)
        gnw_acc = tl.zeros([BLOCK_H], dtype=tl.float32)
        r_start = pid * ROWS_PER_PROG
        r_end = tl.minimum(r_start + ROWS_PER_PROG, N)
        for r in range(r_start, r_end):
            row = r.to(tl.int64)
            d = tl.load(DEST + row * H + offs, mask=mask, other=0.0).to(tl.float32)
            gd_sum = tl.zeros([BLOCK_H], dtype=tl.float32)

            # Way 0
            go0 = tl.load(GO0 + row * H + offs, mask=mask, other=0.0).to(tl.float32)
            m0 = tl.load(M0 + row * H + offs, mask=mask, other=0.0).to(tl.float32)
            g0 = _fast_tanh(tl.load(GP_BAT + row * (2 * H) + offs, mask=mask, other=0.0).to(tl.float32), HW_TANH)
            f0 = _fast_tanh(tl.load(GP_BAT + row * (2 * H) + H + offs, mask=mask, other=0.0).to(tl.float32), HW_TANH)
            ic0 = tl.load(INV_C + row).to(tl.float32)
            cn0 = ((1.0 - f0) * d + g0 * m0) * ic0
            gnw_acc += go0 * cn0
            gon0 = go0 * nw
            gc0 = (gon0 - cn0 * (tl.sum(gon0 * cn0, axis=0) / H)) * ic0
            gd_sum += gc0 * (1.0 - f0)
            tl.store(GM0 + row * H + offs, gc0 * g0, mask=mask)
            tl.store(GGP_BAT + row * (2 * H) + offs, (gc0 * m0 * (1.0 - g0 * g0)).to(tl.bfloat16), mask=mask)
            tl.store(GGP_BAT + row * (2 * H) + H + offs, (-gc0 * d * (1.0 - f0 * f0)).to(tl.bfloat16), mask=mask)

            # Way 1
            go1 = tl.load(GO1 + row * H + offs, mask=mask, other=0.0).to(tl.float32)
            m1 = tl.load(M1 + row * H + offs, mask=mask, other=0.0).to(tl.float32)
            g1 = _fast_tanh(tl.load(GP_BAT + stride_gp_b + row * (2 * H) + offs, mask=mask, other=0.0).to(tl.float32), HW_TANH)
            f1 = _fast_tanh(tl.load(GP_BAT + stride_gp_b + row * (2 * H) + H + offs, mask=mask, other=0.0).to(tl.float32), HW_TANH)
            ic1 = tl.load(INV_C + n64 + row).to(tl.float32)
            cn1 = ((1.0 - f1) * d + g1 * m1) * ic1
            gnw_acc += go1 * cn1
            gon1 = go1 * nw
            gc1 = (gon1 - cn1 * (tl.sum(gon1 * cn1, axis=0) / H)) * ic1
            gd_sum += gc1 * (1.0 - f1)
            tl.store(GM1 + row * H + offs, gc1 * g1, mask=mask)
            tl.store(GGP_BAT + stride_gp_b + row * (2 * H) + offs, (gc1 * m1 * (1.0 - g1 * g1)).to(tl.bfloat16), mask=mask)
            tl.store(GGP_BAT + stride_gp_b + row * (2 * H) + H + offs, (-gc1 * d * (1.0 - f1 * f1)).to(tl.bfloat16), mask=mask)

            # Way 2
            go2 = tl.load(GO2 + row * H + offs, mask=mask, other=0.0).to(tl.float32)
            m2 = tl.load(M2 + row * H + offs, mask=mask, other=0.0).to(tl.float32)
            g2 = _fast_tanh(tl.load(GP_BAT + 2 * stride_gp_b + row * (2 * H) + offs, mask=mask, other=0.0).to(tl.float32), HW_TANH)
            f2 = _fast_tanh(tl.load(GP_BAT + 2 * stride_gp_b + row * (2 * H) + H + offs, mask=mask, other=0.0).to(tl.float32), HW_TANH)
            ic2 = tl.load(INV_C + 2 * n64 + row).to(tl.float32)
            cn2 = ((1.0 - f2) * d + g2 * m2) * ic2
            gnw_acc += go2 * cn2
            gon2 = go2 * nw
            gc2 = (gon2 - cn2 * (tl.sum(gon2 * cn2, axis=0) / H)) * ic2
            gd_sum += gc2 * (1.0 - f2)
            tl.store(GM2 + row * H + offs, gc2 * g2, mask=mask)
            tl.store(GGP_BAT + 2 * stride_gp_b + row * (2 * H) + offs, (gc2 * m2 * (1.0 - g2 * g2)).to(tl.bfloat16), mask=mask)
            tl.store(GGP_BAT + 2 * stride_gp_b + row * (2 * H) + H + offs, (-gc2 * d * (1.0 - f2 * f2)).to(tl.bfloat16), mask=mask)

            tl.store(GD + row * H + offs, gd_sum, mask=mask)

        tl.store(GNW_PART + pid.to(tl.int64) * H + offs, gnw_acc, mask=mask)

    @triton.jit
    def _mc3_norm_bwd(
        GD_N,
        GM_N_BAT,
        DEST,
        M0,
        M1,
        M2,
        INV_D,
        INV_M,
        GD,
        GM0,
        GM1,
        GM2,
        GD_DST,
        GM0_DST,
        GM1_DST,
        GM2_DST,
        N,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        n64 = N.to(tl.int64)
        nh = n64 * H

        d = tl.load(DEST + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        inv_d = tl.load(INV_D + row).to(tl.float32)
        dn = d * inv_d
        gd_n = tl.load(GD_N + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        dot_d = tl.sum(gd_n * dn, axis=0) / H
        gd_prev = tl.load(GD + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(GD_DST + row * H + offs, (gd_prev + (gd_n - dn * dot_d) * inv_d).to(GD_DST.dtype.element_ty), mask=mask)

        m0 = tl.load(M0 + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        inv_m0 = tl.load(INV_M + row).to(tl.float32)
        mn0 = m0 * inv_m0
        gm_n0 = tl.load(GM_N_BAT + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        dot_m0 = tl.sum(gm_n0 * mn0, axis=0) / H
        gm_p0 = tl.load(GM0 + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(GM0_DST + row * H + offs, (gm_p0 + (gm_n0 - mn0 * dot_m0) * inv_m0).to(GM0_DST.dtype.element_ty), mask=mask)

        m1 = tl.load(M1 + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        inv_m1 = tl.load(INV_M + n64 + row).to(tl.float32)
        mn1 = m1 * inv_m1
        gm_n1 = tl.load(GM_N_BAT + nh + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        dot_m1 = tl.sum(gm_n1 * mn1, axis=0) / H
        gm_p1 = tl.load(GM1 + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(GM1_DST + row * H + offs, (gm_p1 + (gm_n1 - mn1 * dot_m1) * inv_m1).to(GM1_DST.dtype.element_ty), mask=mask)

        m2 = tl.load(M2 + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        inv_m2 = tl.load(INV_M + 2 * n64 + row).to(tl.float32)
        mn2 = m2 * inv_m2
        gm_n2 = tl.load(GM_N_BAT + 2 * nh + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        dot_m2 = tl.sum(gm_n2 * mn2, axis=0) / H
        gm_p2 = tl.load(GM2 + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(GM2_DST + row * H + offs, (gm_p2 + (gm_n2 - mn2 * dot_m2) * inv_m2).to(GM2_DST.dtype.element_ty), mask=mask)


class _FusedMessageControllerNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        dest: torch.Tensor,
        msg: torch.Tensor,
        dw: torch.Tensor,
        gw: torch.Tensor,
        fw: torch.Tensor,
        nw: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        orig_shape = dest.shape
        H = orig_shape[-1]
        N = dest.numel() // H
        block_h = triton.next_power_of_2(H)
        d2 = dest.contiguous().view(N, H)
        m2 = msg.contiguous().view(N, H)
        norm_cat = torch.empty((N, 2 * H), device=dest.device, dtype=torch.bfloat16)
        inv_d = torch.empty(N, device=dest.device, dtype=torch.float32)
        inv_m = torch.empty(N, device=dest.device, dtype=torch.float32)
        cuda_mod = _get_cuda_mc_mod(H, d2, m2)
        if cuda_mod is not None:
            cuda_mod.mc1_norm_cat_fwd_2304(d2, m2, norm_cat, inv_d, inv_m)
        else:
            _mc_norm_cat_fwd[(N,)](d2, m2, norm_cat, inv_d, inv_m, H=H, BLOCK_H=block_h, num_warps=4)
        hidden = norm_cat @ dw.T
        gfw = torch.cat((gw, fw), dim=0)
        gp = (hidden @ gfw.T).contiguous()
        out = torch.empty((N, H), device=dest.device, dtype=torch.bfloat16)
        inv_c = torch.empty(N, device=dest.device, dtype=torch.float32)
        if cuda_mod is not None and gp.dtype == torch.bfloat16 and nw.dtype == torch.bfloat16:
            cuda_mod.mc1_gate_rms_fwd_2304(d2, m2, gp, nw.contiguous(), out, inv_c, float(eps))
        else:
            _mc_gate_rms_fwd[(N,)](
                d2,
                m2,
                gp,
                nw,
                out,
                inv_c,
                eps,
                H=H,
                BLOCK_H=block_h,
                HW_TANH=(torch.cuda.get_device_capability(d2.device)[0] >= 9),
                num_warps=4,
            )
        ctx.save_for_backward(d2, m2, norm_cat, hidden, gp, dw, gfw, nw, inv_d, inv_m, inv_c)
        ctx.orig_shape = orig_shape
        ctx.block_h = block_h
        ctx.dest_dtype = dest.dtype
        ctx.msg_dtype = msg.dtype
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, go: torch.Tensor):
        d2, m2, norm_cat, hidden, gp, dw, gfw, nw, inv_d, inv_m, inv_c = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        H = orig_shape[-1]
        N = d2.shape[0]
        block_h = ctx.block_h
        go2 = go.contiguous().view(N, H)
        gd = torch.empty((N, H), device=d2.device, dtype=torch.float32)
        gm = torch.empty((N, H), device=m2.device, dtype=torch.float32)
        ggp = torch.empty_like(gp)
        cuda_mod = _get_cuda_mc_mod(H, go2, d2, m2)
        if cuda_mod is not None and gp.dtype == torch.bfloat16 and nw.dtype == torch.bfloat16:
            gnw_buf = torch.zeros(H, device=d2.device, dtype=torch.float32) if ctx.needs_input_grad[5] else None
            cuda_mod.mc1_gate_rms_bwd_2304(go2, d2, m2, gp, nw.contiguous(), inv_c, gd, gm, ggp, gnw_buf)
            gnw = gnw_buf.to(nw.dtype) if gnw_buf is not None else None
        else:
            rows_per = 32 if N >= 4096 else 1
            n_prog = (N + rows_per - 1) // rows_per
            gnw_part = torch.empty((n_prog, H), device=d2.device, dtype=torch.float32)
            _mc_gate_rms_bwd[(n_prog,)](
                go2,
                d2,
                m2,
                gp,
                nw,
                inv_c,
                gd,
                gm,
                ggp,
                gnw_part,
                N,
                H=H,
                BLOCK_H=block_h,
                ROWS_PER_PROG=rows_per,
                HW_TANH=(torch.cuda.get_device_capability(d2.device)[0] >= 9),
                num_warps=4,
            )
            gnw = gnw_part.sum(dim=0).to(nw.dtype) if ctx.needs_input_grad[5] else None
        ghidden = ggp @ gfw
        if ctx.needs_input_grad[3] or ctx.needs_input_grad[4]:
            ggfw = ggp.T @ hidden
            ggw, gfw_out = ggfw.chunk(2, dim=0)
            if not ctx.needs_input_grad[3]:
                ggw = None
            if not ctx.needs_input_grad[4]:
                gfw_out = None
        else:
            ggw = gfw_out = None
        gnorm = (ghidden @ dw).contiguous()
        gdw = (ghidden.T @ norm_cat) if ctx.needs_input_grad[2] else None
        gd_dst = gd if ctx.dest_dtype == torch.float32 else torch.empty((N, H), device=d2.device, dtype=ctx.dest_dtype)
        gm_dst = gm if ctx.msg_dtype == torch.float32 else torch.empty((N, H), device=m2.device, dtype=ctx.msg_dtype)
        if cuda_mod is not None and gnorm.dtype in (torch.bfloat16, torch.float32):
            cuda_mod.mc1_norm_cat_bwd_2304(gnorm, d2, m2, inv_d, inv_m, gd, gm, gd_dst, gm_dst)
        else:
            _mc_norm_cat_bwd[(N,)](gnorm, d2, m2, inv_d, inv_m, gd, gm, gd_dst, gm_dst, H=H, BLOCK_H=block_h, num_warps=4)
        gd_out = gd_dst.view(orig_shape) if ctx.needs_input_grad[0] else None
        gm_out = gm_dst.view(orig_shape) if ctx.needs_input_grad[1] else None
        return gd_out, gm_out, gdw, ggw, gfw_out, gnw, None


class _FusedMessageController3WayNorm(torch.autograd.Function):
    """Strike #4: 3-way fused Q/K/V MessageController sharing one destination & norm read."""

    @staticmethod
    def forward(
        ctx,
        dest: torch.Tensor,
        m0: torch.Tensor,
        m1: torch.Tensor,
        m2: torch.Tensor,
        dw0: torch.Tensor,
        dw1: torch.Tensor,
        dw2: torch.Tensor,
        gw0: torch.Tensor,
        gw1: torch.Tensor,
        gw2: torch.Tensor,
        fw0: torch.Tensor,
        fw1: torch.Tensor,
        fw2: torch.Tensor,
        nw: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = dest.shape
        H = orig_shape[-1]
        N = dest.numel() // H
        R = dw0.shape[0]
        block_h = triton.next_power_of_2(H)
        hw_tanh = torch.cuda.get_device_capability(dest.device)[0] >= 9

        d2 = dest.contiguous().view(N, H)
        m0_2 = m0.contiguous().view(N, H)
        m1_2 = m1.contiguous().view(N, H)
        m2_2 = m2.contiguous().view(N, H)

        dn = torch.empty((N, H), device=dest.device, dtype=torch.bfloat16)
        mn = torch.empty((3, N, H), device=dest.device, dtype=torch.bfloat16)
        inv_d = torch.empty(N, device=dest.device, dtype=torch.float32)
        inv_m = torch.empty((3, N), device=dest.device, dtype=torch.float32)
        cuda_mod = _get_cuda_mc_mod(H, d2, m0_2, m1_2, m2_2)
        if cuda_mod is not None:
            cuda_mod.mc3_norm_fwd_2304(d2, m0_2, m1_2, m2_2, dn, mn, inv_d, inv_m)
        else:
            _mc3_norm_fwd[(N,)](d2, m0_2, m1_2, m2_2, dn, mn, inv_d, inv_m, N, H=H, BLOCK_H=block_h, num_warps=4)

        dw_d_cat = torch.cat((dw0[:, :H], dw1[:, :H], dw2[:, :H]), dim=0).contiguous()  # [3R, H]
        dw_m_bat = torch.stack((dw0[:, H:], dw1[:, H:], dw2[:, H:]), dim=0).contiguous()  # [3, R, H]
        hd = (dn @ dw_d_cat.T).view(N, 3, R).permute(1, 0, 2)  # [3, N, R]
        hm = torch.bmm(mn, dw_m_bat.transpose(1, 2))  # [3, N, R]
        hidden_bat = (hd + hm).contiguous()  # [3, N, R]

        gfw_bat = torch.stack(
            (torch.cat((gw0, fw0), dim=0), torch.cat((gw1, fw1), dim=0), torch.cat((gw2, fw2), dim=0)), dim=0
        ).contiguous()  # [3, 2H, R]
        gp_bat = torch.bmm(hidden_bat, gfw_bat.transpose(1, 2)).contiguous()  # [3, N, 2H]

        out0 = torch.empty((N, H), device=dest.device, dtype=torch.bfloat16)
        out1 = torch.empty((N, H), device=dest.device, dtype=torch.bfloat16)
        out2 = torch.empty((N, H), device=dest.device, dtype=torch.bfloat16)
        inv_c = torch.empty((3, N), device=dest.device, dtype=torch.float32)
        if cuda_mod is not None and gp_bat.dtype == torch.bfloat16 and nw.dtype == torch.bfloat16:
            cuda_mod.mc3_gate_rms_fwd_2304(d2, m0_2, m1_2, m2_2, gp_bat, nw.contiguous(), out0, out1, out2, inv_c, float(eps))
        else:
            _mc3_gate_rms_fwd[(N,)](
                d2, m0_2, m1_2, m2_2, gp_bat, nw, out0, out1, out2, inv_c, N, eps,
                H=H, BLOCK_H=block_h, HW_TANH=hw_tanh, num_warps=4,
            )

        ctx.save_for_backward(
            d2, m0_2, m1_2, m2_2, dn, mn, hidden_bat, gp_bat, dw_d_cat, dw_m_bat, gfw_bat, nw, inv_d, inv_m, inv_c
        )
        ctx.orig_shape = orig_shape
        ctx.block_h = block_h
        ctx.hw_tanh = hw_tanh
        ctx.dest_dtype = dest.dtype
        ctx.msg_dtypes = (m0.dtype, m1.dtype, m2.dtype)
        ctx.rank = R
        return out0.view(orig_shape), out1.view(orig_shape), out2.view(orig_shape)

    @staticmethod
    def backward(ctx, go0: torch.Tensor, go1: torch.Tensor, go2: torch.Tensor):
        (
            d2, m0_2, m1_2, m2_2, dn, mn, hidden_bat, gp_bat,
            dw_d_cat, dw_m_bat, gfw_bat, nw, inv_d, inv_m, inv_c,
        ) = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        H = orig_shape[-1]
        N = d2.shape[0]
        R = ctx.rank
        block_h = ctx.block_h
        hw_tanh = ctx.hw_tanh

        go0_2 = go0.contiguous().view(N, H)
        go1_2 = go1.contiguous().view(N, H)
        go2_2 = go2.contiguous().view(N, H)

        gd = torch.empty((N, H), device=d2.device, dtype=torch.float32)
        gm0 = torch.empty((N, H), device=d2.device, dtype=torch.float32)
        gm1 = torch.empty((N, H), device=d2.device, dtype=torch.float32)
        gm2 = torch.empty((N, H), device=d2.device, dtype=torch.float32)
        ggp_bat = torch.empty_like(gp_bat)

        cuda_mod = _get_cuda_mc_mod(H, go0_2, go1_2, go2_2, d2, m0_2, m1_2, m2_2)
        if cuda_mod is not None and gp_bat.dtype == torch.bfloat16 and nw.dtype == torch.bfloat16:
            gnw_buf = torch.zeros(H, device=d2.device, dtype=torch.float32) if ctx.needs_input_grad[13] else None
            cuda_mod.mc3_gate_rms_bwd_2304(
                go0_2, go1_2, go2_2, d2, m0_2, m1_2, m2_2, gp_bat, nw.contiguous(), inv_c,
                gd, gm0, gm1, gm2, ggp_bat, gnw_buf,
            )
            gnw = gnw_buf.to(nw.dtype) if gnw_buf is not None else None
        else:
            rows_per = 32 if N >= 4096 else 1
            n_prog = (N + rows_per - 1) // rows_per
            gnw_part = torch.empty((n_prog, H), device=d2.device, dtype=torch.float32)
            _mc3_gate_rms_bwd[(n_prog,)](
                go0_2, go1_2, go2_2, d2, m0_2, m1_2, m2_2, gp_bat, nw, inv_c,
                gd, gm0, gm1, gm2, ggp_bat, gnw_part, N,
                H=H, BLOCK_H=block_h, ROWS_PER_PROG=rows_per, HW_TANH=hw_tanh, num_warps=4,
            )
            gnw = gnw_part.sum(dim=0).to(nw.dtype) if ctx.needs_input_grad[13] else None

        ghidden_bat = torch.bmm(ggp_bat, gfw_bat)  # [3, N, R]
        if any(ctx.needs_input_grad[7:13]):
            ggfw_bat = torch.bmm(ggp_bat.transpose(1, 2), hidden_bat)  # [3, 2H, R]
            ggw0, gfw0 = ggfw_bat[0].chunk(2, dim=0)
            ggw1, gfw1 = ggfw_bat[1].chunk(2, dim=0)
            ggw2, gfw2 = ggfw_bat[2].chunk(2, dim=0)
            ggw0 = ggw0 if ctx.needs_input_grad[7] else None
            ggw1 = ggw1 if ctx.needs_input_grad[8] else None
            ggw2 = ggw2 if ctx.needs_input_grad[9] else None
            gfw0 = gfw0 if ctx.needs_input_grad[10] else None
            gfw1 = gfw1 if ctx.needs_input_grad[11] else None
            gfw2 = gfw2 if ctx.needs_input_grad[12] else None
        else:
            ggw0 = ggw1 = ggw2 = gfw0 = gfw1 = gfw2 = None

        gh_flat = ghidden_bat.permute(1, 0, 2).reshape(N, 3 * R)
        gd_n = (gh_flat @ dw_d_cat).contiguous()  # [N, H] (already summed over 3 ways)
        gm_n_bat = torch.bmm(ghidden_bat, dw_m_bat).contiguous()  # [3, N, H]

        if any(ctx.needs_input_grad[4:7]):
            gdw_d_cat = gh_flat.T @ dn  # [3R, H]
            gdw_m_bat = torch.bmm(ghidden_bat.transpose(1, 2), mn)  # [3, R, H]
            gdw0 = torch.cat((gdw_d_cat[0:R], gdw_m_bat[0]), dim=1) if ctx.needs_input_grad[4] else None
            gdw1 = torch.cat((gdw_d_cat[R : 2 * R], gdw_m_bat[1]), dim=1) if ctx.needs_input_grad[5] else None
            gdw2 = torch.cat((gdw_d_cat[2 * R : 3 * R], gdw_m_bat[2]), dim=1) if ctx.needs_input_grad[6] else None
        else:
            gdw0 = gdw1 = gdw2 = None

        gd_dst = gd if ctx.dest_dtype == torch.float32 else torch.empty((N, H), device=d2.device, dtype=ctx.dest_dtype)
        gm0_dst = gm0 if ctx.msg_dtypes[0] == torch.float32 else torch.empty((N, H), device=d2.device, dtype=ctx.msg_dtypes[0])
        gm1_dst = gm1 if ctx.msg_dtypes[1] == torch.float32 else torch.empty((N, H), device=d2.device, dtype=ctx.msg_dtypes[1])
        gm2_dst = gm2 if ctx.msg_dtypes[2] == torch.float32 else torch.empty((N, H), device=d2.device, dtype=ctx.msg_dtypes[2])
        if cuda_mod is not None and gd_n.dtype in (torch.bfloat16, torch.float32) and gm_n_bat.dtype in (torch.bfloat16, torch.float32):
            cuda_mod.mc3_norm_bwd_2304(
                gd_n, gm_n_bat, d2, m0_2, m1_2, m2_2, inv_d, inv_m,
                gd, gm0, gm1, gm2, gd_dst, gm0_dst, gm1_dst, gm2_dst,
            )
        else:
            _mc3_norm_bwd[(N,)](
                gd_n, gm_n_bat, d2, m0_2, m1_2, m2_2, inv_d, inv_m,
                gd, gm0, gm1, gm2, gd_dst, gm0_dst, gm1_dst, gm2_dst,
                N, H=H, BLOCK_H=block_h, num_warps=4,
            )

        return (
            gd_dst.view(orig_shape) if ctx.needs_input_grad[0] else None,
            gm0_dst.view(orig_shape) if ctx.needs_input_grad[1] else None,
            gm1_dst.view(orig_shape) if ctx.needs_input_grad[2] else None,
            gm2_dst.view(orig_shape) if ctx.needs_input_grad[3] else None,
            gdw0,
            gdw1,
            gdw2,
            ggw0,
            ggw1,
            ggw2,
            gfw0,
            gfw1,
            gfw2,
            gnw,
            None,
        )


def can_use_triton_mc(
    dest: torch.Tensor,
    msg: torch.Tensor,
    dw: torch.Tensor,
    gw: torch.Tensor,
    fw: torch.Tensor,
    nw: torch.Tensor,
) -> bool:
    return (
        HAVE_TRITON
        and dest.is_cuda
        and dw.dtype == torch.bfloat16
        and gw.dtype == torch.bfloat16
        and fw.dtype == torch.bfloat16
        and nw.dtype == torch.bfloat16
        and dest.shape[-1] <= 4096
        and dest.numel() > 0
    )


def can_use_triton_mc_3way(
    dest: torch.Tensor,
    messages: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    controllers: tuple,
    nw: torch.Tensor,
) -> bool:
    if os.environ.get("INKLING2_MC_3WAY", "1") == "0":
        return False
    if not HAVE_TRITON or not dest.is_cuda or dest.numel() == 0 or dest.shape[-1] > 4096 or nw.dtype != torch.bfloat16:
        return False
    if len(messages) != 3 or len(controllers) != 3:
        return False
    r0 = controllers[0].down_weight.shape[0]
    for msg, ctrl in zip(messages, controllers):
        if msg.shape != dest.shape or not msg.is_cuda:
            return False
        if (
            ctrl.down_weight.dtype != torch.bfloat16
            or ctrl.gain_weight.dtype != torch.bfloat16
            or ctrl.forget_weight.dtype != torch.bfloat16
            or ctrl.down_weight.shape[0] != r0
        ):
            return False
    return True


def fused_control_normalize(
    dest: torch.Tensor,
    msg: torch.Tensor,
    dw: torch.Tensor,
    gw: torch.Tensor,
    fw: torch.Tensor,
    nw: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return _FusedMessageControllerNorm.apply(dest, msg, dw, gw, fw, nw, eps)


def fused_control_normalize_3way(
    dest: torch.Tensor,
    messages: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    controllers: tuple,
    nw: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    c0, c1, c2 = controllers
    return _FusedMessageController3WayNorm.apply(
        dest,
        messages[0],
        messages[1],
        messages[2],
        c0.down_weight,
        c1.down_weight,
        c2.down_weight,
        c0.gain_weight,
        c1.gain_weight,
        c2.gain_weight,
        c0.forget_weight,
        c1.forget_weight,
        c2.forget_weight,
        nw,
        eps,
    )
