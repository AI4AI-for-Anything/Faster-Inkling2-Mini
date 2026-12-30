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

"""SM100 (Blackwell) Triton Gluon tcgen05_mma + TMEM-resident Relative Attention kernels.

Replaces standard Triton HMMA/TMA attention on Blackwell (SM100+) for BF16 head_dim=128:
- Forward (BM=128, BN=128, 8 warps): double-buffered TMEM_S + TMEM-resident P_bf16 + TMA prefetch K/V/P + fused gate_context epilogue.
- Backward dQ/dProf (BM=128, BN=128, 8 warps): TMEM-resident dS_bf16 + overlapping QK/dOV/dSK tcgen05_mma + TMA dProf store.
- Backward dK/dV (BM=64, BN=128, 8 warps): transposed S^T = K@Q^T and dP^T = V@dO^T directly in TMEM, TMEM-resident P^T & dS^T.
"""

from __future__ import annotations

import os
import torch
import triton

try:
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
    from triton.experimental.gluon.language.nvidia.hopper import tma, mbarrier, fence_async_shared
    _tma_async_load = getattr(tma, "async_load", getattr(tma, "async_copy_global_to_shared", None))
    _tma_async_store = getattr(tma, "async_store", getattr(tma, "async_copy_shared_to_global", None))
    from triton.experimental.gluon.language.nvidia.blackwell import (
        TensorMemoryLayout,
        allocate_tensor_memory,
        tcgen05_mma,
    )
    try:
        from triton.experimental.gluon.language.nvidia.blackwell import (
            get_tmem_reg_layout as _get_tmem_reg_layout,
        )
        _HAS_GET_TMEM_REG_LAYOUT = gl.constexpr(True)
    except ImportError:
        _get_tmem_reg_layout = None
        _HAS_GET_TMEM_REG_LAYOUT = gl.constexpr(False)

    HAVE_GLUON_SM100 = True
except Exception:  # pragma: no cover
    HAVE_GLUON_SM100 = False
    _get_tmem_reg_layout = None
    _HAS_GET_TMEM_REG_LAYOUT = False


def can_use_gluon_sm100_attention(q: torch.Tensor, k: torch.Tensor, prof_2d: torch.Tensor, query_offset: int) -> bool:
    """Return True when SM100 Gluon tcgen05_mma kernels can run safely and profitably."""
    if not HAVE_GLUON_SM100 or os.environ.get("INKLING2_DISABLE_GLUON_ATTN", "0") == "1":
        return False
    if not q.is_cuda or q.dtype != torch.bfloat16:
        return False
    if torch.cuda.get_device_capability(q.device)[0] < 10:
        return False
    _, seq_q, _, d = q.shape
    seq_k = k.shape[1]
    # TensorDescriptor 4D strides require contiguous BSHD with D == 128, T >= 128, S >= 128,
    # and profile columns aligned to 128-wide blocks (BN=128 requires query_offset % 64 == 0 & PW >= 256).
    # In Inkling2 _aligned_profiles_tma pads T_PROF to multiple of 128 and shifts by SHIFT*64;
    # for BN=128 TMA loads from prof_2d, check that T % 128 == 0, S % 128 == 0, query_offset % 128 == 0,
    # and prof_2d width is divisible by 16 (TMA 16B alignment) and large enough for BN=128 tiles.
    if d != 128 or seq_q < 128 or seq_k < 128:
        return False
    if seq_q % 128 != 0 or seq_k % 128 != 0 or query_offset % 128 != 0:
        return False
    if prof_2d.shape[2] < 256 or prof_2d.shape[2] % 16 != 0:
        return False
    return True


if HAVE_GLUON_SM100:

    @gluon.jit
    def _gluon_sm100_fwd_gated_kernel(
        q_desc, k_desc, v_desc, p_desc, out_desc, gate_desc, gated_desc,
        SINK, LO, VALID, LSE,
        T, S, T_PROF, OFF, E, scale, SHIFT,
        H: gl.constexpr, KVH: gl.constexpr, D: gl.constexpr,
        BM: gl.constexpr, BN: gl.constexpr, PW: gl.constexpr,
        IS_LOCAL: gl.constexpr,
        FUSE_GATE: gl.constexpr,
    ):  # pragma: no cover
        pid_m = gl.num_programs(0) - 1 - gl.program_id(0)
        pid_bh = gl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        kvh = h // (H // KVH)
        m0 = pid_m * BM

        q_smem_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, D], gl.bfloat16)
        kv_smem_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BN, D], gl.bfloat16)
        p_smem_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, BN], gl.bfloat16)

        smem_q = gl.allocate_shared_memory(gl.bfloat16, [BM, D], q_smem_layout)
        smem_k = gl.allocate_shared_memory(gl.bfloat16, [2, BN, D], kv_smem_layout)
        smem_v = gl.allocate_shared_memory(gl.bfloat16, [2, BN, D], kv_smem_layout)
        smem_p = gl.allocate_shared_memory(gl.bfloat16, [2, BM, BN], p_smem_layout)

        s_tmem_layout: gl.constexpr = TensorMemoryLayout([BM, BN], col_stride=1)
        o_tmem_layout: gl.constexpr = TensorMemoryLayout([BM, D], col_stride=1)
        p_tmem_layout: gl.constexpr = TensorMemoryLayout([BM, BN], col_stride=1)

        tmem_s0 = allocate_tensor_memory(gl.float32, [BM, BN], s_tmem_layout)
        tmem_s1 = allocate_tensor_memory(gl.float32, [BM, BN], s_tmem_layout)
        tmem_o = allocate_tensor_memory(gl.float32, [BM, D], o_tmem_layout)
        tmem_prob0 = allocate_tensor_memory(gl.bfloat16, [BM, BN], p_tmem_layout)
        tmem_prob1 = allocate_tensor_memory(gl.bfloat16, [BM, BN], p_tmem_layout)

        if _HAS_GET_TMEM_REG_LAYOUT:
            s_reg_layout: gl.constexpr = _get_tmem_reg_layout(gl.float32, (BM, BN), s_tmem_layout, gl.num_warps())
            o_reg_layout: gl.constexpr = _get_tmem_reg_layout(gl.float32, (BM, D), o_tmem_layout, gl.num_warps())
            p_reg_layout: gl.constexpr = _get_tmem_reg_layout(gl.bfloat16, (BM, BN), p_tmem_layout, gl.num_warps())
        else:
            s_reg_layout: gl.constexpr = tmem_s0.get_reg_layout()
            o_reg_layout: gl.constexpr = tmem_o.get_reg_layout()
            p_reg_layout: gl.constexpr = tmem_prob0.get_reg_layout()

        bar_q = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
        bar_k = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
        bar_v = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
        bar_s = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
        bar_o = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
        mbarrier.init(bar_q, count=1)
        mbarrier.init(bar_k.index(0), count=1)
        mbarrier.init(bar_k.index(1), count=1)
        mbarrier.init(bar_v.index(0), count=1)
        mbarrier.init(bar_v.index(1), count=1)
        mbarrier.init(bar_s.index(0), count=1)
        mbarrier.init(bar_s.index(1), count=1)
        mbarrier.init(bar_o, count=1)

        q_bytes: gl.constexpr = BM * D * 2
        k_bytes: gl.constexpr = BN * D * 2
        p_bytes: gl.constexpr = BM * BN * 2
        v_bytes: gl.constexpr = BN * D * 2

        mbarrier.expect(bar_q, q_bytes)
        _tma_async_load(q_desc, [b, m0, h, 0], bar_q, smem_q)

        row_layout: gl.constexpr = gl.SliceLayout(1, s_reg_layout)
        col_layout: gl.constexpr = gl.SliceLayout(0, s_reg_layout)
        offs_m = m0 + gl.arange(0, BM, layout=row_layout)
        row_ok = offs_m < T
        row = (b * T + offs_m).to(gl.int64) * H + h
        lo = gl.load(LO + b * T + offs_m, mask=row_ok, other=2147483647)
        hi = offs_m + OFF
        ln2_inv = 1.4426950408889634
        scale_l2 = scale * ln2_inv
        m_i = gl.load(SINK + row, mask=row_ok, other=0.0) * ln2_inv
        l_i = gl.full([BM], 1.0, gl.float32, layout=row_layout)
        tmem_o.store(gl.zeros([BM, D], gl.float32, layout=o_reg_layout))

        kb_lo = gl.min(lo, axis=0) // BN
        q_last = gl.minimum(m0 + BM - 1, T - 1)
        kb_end = gl.minimum(q_last + OFF, S - 1) // BN + 1
        lo_max = gl.max(lo, axis=0)
        kb_all_lo = gl.minimum(gl.maximum(kb_lo, (lo_max + BN - 1) // BN), kb_end)
        kb_all_hi = gl.maximum(gl.minimum(kb_end, (m0 + OFF + 1) // BN), kb_all_lo)
        if IS_LOCAL:
            kb_near = kb_lo
            kb_int_lo = kb_all_lo
        else:
            kb_near = gl.minimum(gl.maximum(gl.maximum(m0 + OFF - (E - 1), 0) // BN, kb_lo), kb_end)
            kb_int_lo = gl.minimum(gl.maximum(kb_near, (gl.maximum(lo_max, (m0 + BM - 1 + OFF) - (E - 1)) + BN - 1) // BN), kb_end)
        kb_int_hi = gl.maximum(gl.minimum(kb_end, (m0 + OFF + 1) // BN), kb_int_lo)
        prof_col_base = SHIFT * 64 - m0

        if kb_lo < kb_end:
            if IS_LOCAL:
                mbarrier.expect(bar_k.index(0), k_bytes + p_bytes)
                _tma_async_load(k_desc, [b, kb_lo * BN, kvh, 0], bar_k.index(0), smem_k.index(0))
                _tma_async_load(p_desc, [pid_bh, m0, kb_lo * BN + prof_col_base], bar_k.index(0), smem_p.index(0))
            else:
                if kb_lo >= kb_near:
                    mbarrier.expect(bar_k.index(0), k_bytes + p_bytes)
                    _tma_async_load(k_desc, [b, kb_lo * BN, kvh, 0], bar_k.index(0), smem_k.index(0))
                    _tma_async_load(p_desc, [pid_bh, m0, kb_lo * BN + prof_col_base], bar_k.index(0), smem_p.index(0))
                else:
                    mbarrier.expect(bar_k.index(0), k_bytes)
                    _tma_async_load(k_desc, [b, kb_lo * BN, kvh, 0], bar_k.index(0), smem_k.index(0))
            mbarrier.expect(bar_v.index(0), v_bytes)
            _tma_async_load(v_desc, [b, kb_lo * BN, kvh, 0], bar_v.index(0), smem_v.index(0))
        if kb_lo + 1 < kb_end:
            if IS_LOCAL:
                mbarrier.expect(bar_k.index(1), k_bytes + p_bytes)
                _tma_async_load(k_desc, [b, (kb_lo + 1) * BN, kvh, 0], bar_k.index(1), smem_k.index(1))
                _tma_async_load(p_desc, [pid_bh, m0, (kb_lo + 1) * BN + prof_col_base], bar_k.index(1), smem_p.index(1))
            else:
                if kb_lo + 1 >= kb_near:
                    mbarrier.expect(bar_k.index(1), k_bytes + p_bytes)
                    _tma_async_load(k_desc, [b, (kb_lo + 1) * BN, kvh, 0], bar_k.index(1), smem_k.index(1))
                    _tma_async_load(p_desc, [pid_bh, m0, (kb_lo + 1) * BN + prof_col_base], bar_k.index(1), smem_p.index(1))
                else:
                    mbarrier.expect(bar_k.index(1), k_bytes)
                    _tma_async_load(k_desc, [b, (kb_lo + 1) * BN, kvh, 0], bar_k.index(1), smem_k.index(1))
            mbarrier.expect(bar_v.index(1), v_bytes)
            _tma_async_load(v_desc, [b, (kb_lo + 1) * BN, kvh, 0], bar_v.index(1), smem_v.index(1))

        mbarrier.wait(bar_q, phase=0)
        if kb_lo < kb_end:
            mbarrier.wait(bar_k.index(0), phase=0)
            tcgen05_mma(smem_q, smem_k.index(0).permute((1, 0)), tmem_s0, use_acc=False, mbarriers=[bar_s.index(0)])

        phase_o = 0
        for kb in range(kb_lo, kb_end):
            step = kb - kb_lo
            cur2 = step & 1
            nxt2 = cur2 ^ 1
            ph2_cur = (step >> 1) & 1
            ph2_nxt = ((step + 1) >> 1) & 1

            mbarrier.wait(bar_s.index(cur2), phase=ph2_cur)
            if cur2 == 0:
                s = tmem_s0.load(s_reg_layout) * scale_l2
            else:
                s = tmem_s1.load(s_reg_layout) * scale_l2

            if IS_LOCAL:
                r = smem_p.index(cur2).load(s_reg_layout).to(gl.float32)
                s = s + r * ln2_inv
            else:
                if kb >= kb_near:
                    r = smem_p.index(cur2).load(s_reg_layout).to(gl.float32)
                    if (kb >= kb_int_lo) & (kb < kb_int_hi):
                        s = s + r * ln2_inv
                    else:
                        offs_n = kb * BN + gl.arange(0, BN, layout=col_layout)
                        in_rel = (offs_n[None, :] >= lo[:, None]) & (offs_n[None, :] <= hi[:, None]) & ((hi[:, None] - offs_n[None, :]) < E)
                        s = s + gl.where(in_rel, r * ln2_inv, 0.0)

            if kb + 2 < kb_end:
                if IS_LOCAL:
                    mbarrier.expect(bar_k.index(cur2), k_bytes + p_bytes)
                    _tma_async_load(k_desc, [b, (kb + 2) * BN, kvh, 0], bar_k.index(cur2), smem_k.index(cur2))
                    _tma_async_load(p_desc, [pid_bh, m0, (kb + 2) * BN + prof_col_base], bar_k.index(cur2), smem_p.index(cur2))
                else:
                    if kb + 2 >= kb_near:
                        mbarrier.expect(bar_k.index(cur2), k_bytes + p_bytes)
                        _tma_async_load(k_desc, [b, (kb + 2) * BN, kvh, 0], bar_k.index(cur2), smem_k.index(cur2))
                        _tma_async_load(p_desc, [pid_bh, m0, (kb + 2) * BN + prof_col_base], bar_k.index(cur2), smem_p.index(cur2))
                    else:
                        mbarrier.expect(bar_k.index(cur2), k_bytes)
                        _tma_async_load(k_desc, [b, (kb + 2) * BN, kvh, 0], bar_k.index(cur2), smem_k.index(cur2))

            if kb + 1 < kb_end:
                mbarrier.wait(bar_k.index(nxt2), phase=ph2_nxt)
                if nxt2 == 0:
                    tcgen05_mma(smem_q, smem_k.index(0).permute((1, 0)), tmem_s0, use_acc=False, mbarriers=[bar_s.index(0)])
                else:
                    tcgen05_mma(smem_q, smem_k.index(1).permute((1, 0)), tmem_s1, use_acc=False, mbarriers=[bar_s.index(1)])

            if (kb < kb_all_lo) | (kb >= kb_all_hi):
                offs_n = kb * BN + gl.arange(0, BN, layout=col_layout)
                allowed = (offs_n[None, :] >= lo[:, None]) & (offs_n[None, :] <= hi[:, None])
                s = gl.where(allowed, s, float("-inf"))
            m_new = gl.maximum(m_i, gl.max(s, axis=1))
            alpha = gl.exp2(m_i - m_new)
            p = gl.exp2(s - m_new[:, None])
            l_i = l_i * alpha + gl.sum(p, axis=1)
            m_i = m_new

            p_bf16 = gl.convert_layout(p.to(gl.bfloat16), p_reg_layout)
            if cur2 == 0:
                tmem_prob0.store(p_bf16)
            else:
                tmem_prob1.store(p_bf16)

            if step > 0:
                mbarrier.wait(bar_o, phase=phase_o)
                phase_o ^= 1
                if kb + 1 < kb_end:
                    mbarrier.expect(bar_v.index(nxt2), v_bytes)
                    _tma_async_load(v_desc, [b, (kb + 1) * BN, kvh, 0], bar_v.index(nxt2), smem_v.index(nxt2))
                alpha_o = gl.convert_layout(alpha, gl.SliceLayout(1, o_reg_layout))
                tmem_o.store(tmem_o.load(o_reg_layout) * alpha_o[:, None])

            mbarrier.wait(bar_v.index(cur2), phase=ph2_cur)
            if cur2 == 0:
                tcgen05_mma(tmem_prob0, smem_v.index(0), tmem_o, use_acc=(step > 0), mbarriers=[bar_o])
            else:
                tcgen05_mma(tmem_prob1, smem_v.index(1), tmem_o, use_acc=(step > 0), mbarriers=[bar_o])

        if kb_lo < kb_end:
            mbarrier.wait(bar_o, phase=phase_o)

        l_o = gl.convert_layout(l_i, gl.SliceLayout(1, o_reg_layout))
        out_f32 = tmem_o.load(o_reg_layout) / l_o[:, None]
        smem_q.store(out_f32.to(gl.bfloat16))
        fence_async_shared()
        _tma_async_store(out_desc, [b, m0, h, 0], smem_q)

        if FUSE_GATE:
            # Reuse smem_k[0] (size [128, 128] == [BM, D]) to load GATE via TMA, compute gated, store via smem_v[0]!
            mbarrier.expect(bar_q, q_bytes)
            _tma_async_load(gate_desc, [b, m0, h, 0], bar_q, smem_k.index(0))
            mbarrier.wait(bar_q, phase=1)
            g_tile = smem_k.index(0).load(o_reg_layout).to(gl.float32)
            sig = 0.5 + 0.5 * gl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f", [0.5 * g_tile], dtype=gl.float32, is_pure=True, pack=1)
            o_row_layout: gl.constexpr = gl.SliceLayout(1, o_reg_layout)
            offs_m_o = m0 + gl.arange(0, BM, layout=o_row_layout)
            val = gl.load(VALID + b * T + offs_m_o, mask=(offs_m_o < T), other=0) != 0
            gated_val = gl.where(val[:, None], out_f32 * sig, 0.0).to(gl.bfloat16)
            smem_v.index(0).store(gated_val)
            fence_async_shared()
            _tma_async_store(gated_desc, [b, m0, h, 0], smem_v.index(0))

        tma.store_wait(0)
        lse = (m_i + gl.log2(l_i)) * 0.6931471805599453
        gl.store(LSE + row, lse, mask=row_ok)


    @gluon.jit
    def _gluon_sm100_bwd_q_kernel(
        q_desc, do_desc, k_desc, v_desc, p_desc, dp_desc, dq_desc,
        LO, LSE, DELTA,
        T, S, T_PROF, OFF, E, scale, SHIFT,
        H: gl.constexpr, KVH: gl.constexpr, D: gl.constexpr,
        BM: gl.constexpr, BN: gl.constexpr, PW: gl.constexpr,
        IS_LOCAL: gl.constexpr,
    ):  # pragma: no cover
        pid_m = gl.num_programs(0) - 1 - gl.program_id(0)
        pid_bh = gl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        kvh = h // (H // KVH)
        m0 = pid_m * BM

        q_lay: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, D], gl.bfloat16)
        kv_lay: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BN, D], gl.bfloat16)
        p_lay: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, BN], gl.bfloat16)

        smem_q = gl.allocate_shared_memory(gl.bfloat16, [BM, D], q_lay)
        smem_do = gl.allocate_shared_memory(gl.bfloat16, [BM, D], q_lay)
        smem_k = gl.allocate_shared_memory(gl.bfloat16, [2, BN, D], kv_lay)
        smem_v = gl.allocate_shared_memory(gl.bfloat16, [2, BN, D], kv_lay)
        smem_p = gl.allocate_shared_memory(gl.bfloat16, [BM, BN], p_lay)

        s_tmem_lay: gl.constexpr = TensorMemoryLayout([BM, BN], col_stride=1)
        dq_tmem_lay: gl.constexpr = TensorMemoryLayout([BM, D], col_stride=1)
        ds_tmem_lay: gl.constexpr = TensorMemoryLayout([BM, BN], col_stride=1)

        tmem_s = allocate_tensor_memory(gl.float32, [BM, BN], s_tmem_lay)
        tmem_dp = allocate_tensor_memory(gl.float32, [BM, BN], s_tmem_lay)
        tmem_dq = allocate_tensor_memory(gl.float32, [BM, D], dq_tmem_lay)
        tmem_ds = allocate_tensor_memory(gl.bfloat16, [BM, BN], ds_tmem_lay)

        if _HAS_GET_TMEM_REG_LAYOUT:
            s_reg_lay: gl.constexpr = _get_tmem_reg_layout(gl.float32, (BM, BN), s_tmem_lay, gl.num_warps())
            dq_reg_lay: gl.constexpr = _get_tmem_reg_layout(gl.float32, (BM, D), dq_tmem_lay, gl.num_warps())
            ds_reg_lay: gl.constexpr = _get_tmem_reg_layout(gl.bfloat16, (BM, BN), ds_tmem_lay, gl.num_warps())
        else:
            s_reg_lay: gl.constexpr = tmem_s.get_reg_layout()
            dq_reg_lay: gl.constexpr = tmem_dq.get_reg_layout()
            ds_reg_lay: gl.constexpr = tmem_ds.get_reg_layout()

        bar_q = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
        bar_kv = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
        bar_p = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
        bar_s = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
        bar_dp = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
        bar_dq = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
        mbarrier.init(bar_q, count=1)
        mbarrier.init(bar_kv.index(0), count=1)
        mbarrier.init(bar_kv.index(1), count=1)
        mbarrier.init(bar_p, count=1)
        mbarrier.init(bar_s, count=1)
        mbarrier.init(bar_dp, count=1)
        mbarrier.init(bar_dq, count=1)

        qdo_bytes: gl.constexpr = BM * D * 2 * 2
        kv_bytes: gl.constexpr = BN * D * 2 * 2
        p_bytes: gl.constexpr = BM * BN * 2

        mbarrier.expect(bar_q, qdo_bytes)
        _tma_async_load(q_desc, [b, m0, h, 0], bar_q, smem_q)
        _tma_async_load(do_desc, [b, m0, h, 0], bar_q, smem_do)

        row_lay: gl.constexpr = gl.SliceLayout(1, s_reg_lay)
        col_lay: gl.constexpr = gl.SliceLayout(0, s_reg_lay)
        offs_m = m0 + gl.arange(0, BM, layout=row_lay)
        row_ok = offs_m < T
        row = (b * T + offs_m).to(gl.int64) * H + h
        lo = gl.load(LO + b * T + offs_m, mask=row_ok, other=2147483647)
        hi = offs_m + OFF
        ln2_inv = 1.4426950408889634
        scale_l2 = scale * ln2_inv
        lse = gl.load(LSE + row, mask=row_ok, other=0.0) * ln2_inv
        delta = gl.load(DELTA + row, mask=row_ok, other=0.0)
        tmem_dq.store(gl.zeros([BM, D], gl.float32, layout=dq_reg_lay))

        kb_lo = gl.min(lo, axis=0) // BN
        q_last = gl.minimum(m0 + BM - 1, T - 1)
        kb_end = gl.minimum(q_last + OFF, S - 1) // BN + 1
        lo_max = gl.max(lo, axis=0)
        kb_all_lo = gl.minimum(gl.maximum(kb_lo, (lo_max + BN - 1) // BN), kb_end)
        kb_all_hi = gl.maximum(gl.minimum(kb_end, (m0 + OFF + 1) // BN), kb_all_lo)
        if IS_LOCAL:
            kb_near = kb_lo
            kb_int_lo = kb_all_lo
        else:
            kb_near = gl.minimum(gl.maximum(gl.maximum(m0 + OFF - (E - 1), 0) // BN, kb_lo), kb_end)
            kb_int_lo = gl.minimum(gl.maximum(kb_near, (gl.maximum(lo_max, (m0 + BM - 1 + OFF) - (E - 1)) + BN - 1) // BN), kb_end)
        kb_int_hi = gl.maximum(gl.minimum(kb_end, (m0 + OFF + 1) // BN), kb_int_lo)
        prof_col_base = SHIFT * 64 - m0

        if kb_lo < kb_end:
            mbarrier.expect(bar_kv.index(0), kv_bytes)
            _tma_async_load(k_desc, [b, kb_lo * BN, kvh, 0], bar_kv.index(0), smem_k.index(0))
            _tma_async_load(v_desc, [b, kb_lo * BN, kvh, 0], bar_kv.index(0), smem_v.index(0))

        mbarrier.wait(bar_q, phase=0)
        ph_s = 0
        ph_dp = 0
        ph_dq = 0
        ph_p = 0

        for kb in range(kb_lo, kb_end):
            step = kb - kb_lo
            cur = step & 1
            nxt = cur ^ 1
            ph_kv = (step >> 1) & 1

            mbarrier.wait(bar_kv.index(cur), phase=ph_kv)
            tcgen05_mma(smem_q, smem_k.index(cur).permute((1, 0)), tmem_s, use_acc=False, mbarriers=[bar_s])
            tcgen05_mma(smem_do, smem_v.index(cur).permute((1, 0)), tmem_dp, use_acc=False, mbarriers=[bar_dp])

            need_p = True if IS_LOCAL else (kb >= kb_near)
            if need_p:
                tma.store_wait(0)
                mbarrier.expect(bar_p, p_bytes)
                _tma_async_load(p_desc, [pid_bh, m0, kb * BN + prof_col_base], bar_p, smem_p)

            if kb + 1 < kb_end:
                if step > 0:
                    mbarrier.wait(bar_dq, phase=ph_dq)
                    ph_dq ^= 1
                mbarrier.expect(bar_kv.index(nxt), kv_bytes)
                _tma_async_load(k_desc, [b, (kb + 1) * BN, kvh, 0], bar_kv.index(nxt), smem_k.index(nxt))
                _tma_async_load(v_desc, [b, (kb + 1) * BN, kvh, 0], bar_kv.index(nxt), smem_v.index(nxt))
            else:
                if step > 0:
                    mbarrier.wait(bar_dq, phase=ph_dq)
                    ph_dq ^= 1

            mbarrier.wait(bar_s, phase=ph_s)
            ph_s ^= 1
            s = tmem_s.load(s_reg_lay) * scale_l2

            is_int = (kb >= kb_int_lo) & (kb < kb_int_hi)
            if IS_LOCAL:
                mbarrier.wait(bar_p, phase=ph_p)
                ph_p ^= 1
                r = smem_p.load(s_reg_lay).to(gl.float32)
                s = s + r * ln2_inv
                if is_int:
                    p = gl.exp2(s - lse[:, None])
                else:
                    offs_n = kb * BN + gl.arange(0, BN, layout=col_lay)
                    allowed = (offs_n[None, :] >= lo[:, None]) & (offs_n[None, :] <= hi[:, None])
                    p = gl.where(allowed, gl.exp2(s - lse[:, None]), 0.0)
            else:
                if need_p:
                    mbarrier.wait(bar_p, phase=ph_p)
                    ph_p ^= 1
                    r = smem_p.load(s_reg_lay).to(gl.float32)
                    if is_int:
                        s = s + r * ln2_inv
                        p = gl.exp2(s - lse[:, None])
                    else:
                        offs_n = kb * BN + gl.arange(0, BN, layout=col_lay)
                        allowed = (offs_n[None, :] >= lo[:, None]) & (offs_n[None, :] <= hi[:, None])
                        in_rel = allowed & ((hi[:, None] - offs_n[None, :]) < E)
                        s = s + gl.where(in_rel, r * ln2_inv, 0.0)
                        p = gl.where(allowed, gl.exp2(s - lse[:, None]), 0.0)
                else:
                    if (kb >= kb_all_lo) & (kb < kb_all_hi):
                        p = gl.exp2(s - lse[:, None])
                    else:
                        offs_n = kb * BN + gl.arange(0, BN, layout=col_lay)
                        allowed = (offs_n[None, :] >= lo[:, None]) & (offs_n[None, :] <= hi[:, None])
                        p = gl.where(allowed, gl.exp2(s - lse[:, None]), 0.0)

            mbarrier.wait(bar_dp, phase=ph_dp)
            ph_dp ^= 1
            dp = tmem_dp.load(s_reg_lay)
            ds = p * (dp - delta[:, None])
            ds_bf16 = ds.to(gl.bfloat16)

            tmem_ds.store(gl.convert_layout(ds_bf16, ds_reg_lay))
            tcgen05_mma(tmem_ds, smem_k.index(cur), tmem_dq, use_acc=(step > 0), mbarriers=[bar_dq])

            if need_p:
                if IS_LOCAL | is_int:
                    smem_p.store(ds_bf16)
                else:
                    offs_n = kb * BN + gl.arange(0, BN, layout=col_lay)
                    in_rel = (offs_n[None, :] >= lo[:, None]) & (offs_n[None, :] <= hi[:, None]) & ((hi[:, None] - offs_n[None, :]) < E)
                    smem_p.store(gl.where(in_rel, ds, 0.0).to(gl.bfloat16))
                fence_async_shared()
                _tma_async_store(dp_desc, [pid_bh, m0, kb * BN + prof_col_base], smem_p)

        if kb_lo < kb_end:
            mbarrier.wait(bar_dq, phase=ph_dq)
        tma.store_wait(0)
        dq_out = (tmem_dq.load(dq_reg_lay) * scale).to(gl.bfloat16)
        smem_q.store(dq_out)
        fence_async_shared()
        _tma_async_store(dq_desc, [b, m0, h, 0], smem_q)
        tma.store_wait(0)


    @gluon.jit
    def _gluon_sm100_bwd_k_kernel(
        q_desc, do_desc, k_desc, v_desc, p_desc, dk_desc, dv_desc,
        LO, LAST, LSE, DELTA,
        T, S, T_PROF, OFF, E, scale, SHIFT,
        H: gl.constexpr, KVH: gl.constexpr, D: gl.constexpr,
        BM: gl.constexpr, BN: gl.constexpr, PW: gl.constexpr,
        IS_LOCAL: gl.constexpr,
    ):  # pragma: no cover
        pid_n = gl.program_id(0)
        pid_bk = gl.program_id(1)
        b = pid_bk // KVH
        kvh = pid_bk % KVH
        n0 = pid_n * BN

        kv_lay: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BN, D], gl.bfloat16)
        q_lay: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, D], gl.bfloat16)
        p_lay: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, BN], gl.bfloat16)

        smem_k = gl.allocate_shared_memory(gl.bfloat16, [BN, D], kv_lay)
        smem_v = gl.allocate_shared_memory(gl.bfloat16, [BN, D], kv_lay)
        smem_q = gl.allocate_shared_memory(gl.bfloat16, [2, BM, D], q_lay)
        smem_do = gl.allocate_shared_memory(gl.bfloat16, [2, BM, D], q_lay)
        smem_p = gl.allocate_shared_memory(gl.bfloat16, [2, BM, BN], p_lay)

        st_tmem_lay: gl.constexpr = TensorMemoryLayout([BN, BM], col_stride=1)
        dk_tmem_lay: gl.constexpr = TensorMemoryLayout([BN, D], col_stride=1)
        pt_tmem_lay: gl.constexpr = TensorMemoryLayout([BN, BM], col_stride=1)

        tmem_st = allocate_tensor_memory(gl.float32, [BN, BM], st_tmem_lay)
        tmem_dpt = allocate_tensor_memory(gl.float32, [BN, BM], st_tmem_lay)
        tmem_dk = allocate_tensor_memory(gl.float32, [BN, D], dk_tmem_lay)
        tmem_dv = allocate_tensor_memory(gl.float32, [BN, D], dk_tmem_lay)
        tmem_pt = allocate_tensor_memory(gl.bfloat16, [BN, BM], pt_tmem_lay)
        tmem_dst = allocate_tensor_memory(gl.bfloat16, [BN, BM], pt_tmem_lay)

        if _HAS_GET_TMEM_REG_LAYOUT:
            st_reg_lay: gl.constexpr = _get_tmem_reg_layout(gl.float32, (BN, BM), st_tmem_lay, gl.num_warps())
            dk_reg_lay: gl.constexpr = _get_tmem_reg_layout(gl.float32, (BN, D), dk_tmem_lay, gl.num_warps())
            pt_reg_lay: gl.constexpr = _get_tmem_reg_layout(gl.bfloat16, (BN, BM), pt_tmem_lay, gl.num_warps())
        else:
            st_reg_lay: gl.constexpr = tmem_st.get_reg_layout()
            dk_reg_lay: gl.constexpr = tmem_dk.get_reg_layout()
            pt_reg_lay: gl.constexpr = tmem_pt.get_reg_layout()

        bar_kv = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
        bar_q = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
        bar_s = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
        bar_dp = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
        bar_dkv = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
        mbarrier.init(bar_kv, count=1)
        mbarrier.init(bar_q.index(0), count=1)
        mbarrier.init(bar_q.index(1), count=1)
        mbarrier.init(bar_s, count=1)
        mbarrier.init(bar_dp, count=1)
        mbarrier.init(bar_dkv, count=1)

        kv_bytes: gl.constexpr = BN * D * 2 * 2
        qdo_bytes: gl.constexpr = BM * D * 2 * 2
        p_bytes: gl.constexpr = BM * BN * 2

        mbarrier.expect(bar_kv, kv_bytes)
        _tma_async_load(k_desc, [b, n0, kvh, 0], bar_kv, smem_k)
        _tma_async_load(v_desc, [b, n0, kvh, 0], bar_kv, smem_v)

        row_lay: gl.constexpr = gl.SliceLayout(1, st_reg_lay)
        col_lay: gl.constexpr = gl.SliceLayout(0, st_reg_lay)
        offs_n = n0 + gl.arange(0, BN, layout=row_lay)
        col_ok = offs_n < S
        last = gl.load(LAST + b * S + offs_n, mask=col_ok, other=-1)
        last_min = gl.min(last, axis=0)
        last_max = gl.max(last, axis=0)
        qb_lo = gl.maximum(n0 - OFF, 0) // BM
        qb_end = (gl.minimum(last_max, T - 1) + BM) // BM
        if IS_LOCAL:
            qb_far = qb_end
        else:
            qb_far = gl.minimum(gl.maximum(gl.maximum(n0 + BN - 1 + E - OFF + BM - 1, 0) // BM, qb_lo), qb_end)
        qb_all_lo = gl.minimum(gl.maximum(qb_lo, (n0 + BN - 1 - OFF + BM - 1) // BM), qb_end)
        qb_all_hi = gl.maximum(gl.minimum(qb_end, (gl.minimum(last_min, T - 1) + 1) // BM), qb_all_lo)
        qb_int_lo = gl.minimum(qb_all_lo, qb_far)
        m_hi_lim = gl.minimum(last_min, gl.minimum(T - 1, n0 + E - 1 - OFF))
        qb_int_hi = gl.maximum(gl.minimum(qb_far, (m_hi_lim + 1) // BM), qb_int_lo)

        ln2_inv = 1.4426950408889634
        scale_l2 = scale * ln2_inv
        tmem_dk.store(gl.zeros([BN, D], gl.float32, layout=dk_reg_lay))
        tmem_dv.store(gl.zeros([BN, D], gl.float32, layout=dk_reg_lay))

        mbarrier.wait(bar_kv, phase=0)

        ph_s = 0
        ph_dp = 0
        ph_dkv = 0
        step_global = 0
        ph_q0 = 0
        ph_q1 = 0
        gqa: gl.constexpr = H // KVH

        # Strike #6B: hoist first tile prefetch (g=0, qb=qb_lo) outside GQA loop for continuous cross-head prefetch
        if qb_lo < qb_end:
            h0 = kvh * gqa
            pid_bh0 = b * H + h0
            m_first = qb_lo * BM
            bs_first = (m_first // 128) * 128
            if IS_LOCAL:
                mbarrier.expect(bar_q.index(0), qdo_bytes + p_bytes)
                _tma_async_load(q_desc, [b, m_first, h0, 0], bar_q.index(0), smem_q.index(0))
                _tma_async_load(do_desc, [b, m_first, h0, 0], bar_q.index(0), smem_do.index(0))
                _tma_async_load(p_desc, [pid_bh0, m_first, n0 - bs_first + SHIFT * 64], bar_q.index(0), smem_p.index(0))
            else:
                if qb_lo < qb_far:
                    mbarrier.expect(bar_q.index(0), qdo_bytes + p_bytes)
                    _tma_async_load(q_desc, [b, m_first, h0, 0], bar_q.index(0), smem_q.index(0))
                    _tma_async_load(do_desc, [b, m_first, h0, 0], bar_q.index(0), smem_do.index(0))
                    _tma_async_load(p_desc, [pid_bh0, m_first, n0 - bs_first + SHIFT * 64], bar_q.index(0), smem_p.index(0))
                else:
                    mbarrier.expect(bar_q.index(0), qdo_bytes)
                    _tma_async_load(q_desc, [b, m_first, h0, 0], bar_q.index(0), smem_q.index(0))
                    _tma_async_load(do_desc, [b, m_first, h0, 0], bar_q.index(0), smem_do.index(0))

        for g in range(gqa):
            h = kvh * gqa + g
            pid_bh = b * H + h

            for qb in range(qb_lo, qb_end):
                cur = step_global & 1
                nxt = cur ^ 1
                if cur == 0:
                    mbarrier.wait(bar_q.index(0), phase=ph_q0)
                    ph_q0 ^= 1
                else:
                    mbarrier.wait(bar_q.index(1), phase=ph_q1)
                    ph_q1 ^= 1

                tcgen05_mma(smem_k, smem_q.index(cur).permute((1, 0)), tmem_st, use_acc=False, mbarriers=[bar_s])
                tcgen05_mma(smem_v, smem_do.index(cur).permute((1, 0)), tmem_dpt, use_acc=False, mbarriers=[bar_dp])

                if step_global > 0:
                    mbarrier.wait(bar_dkv, phase=ph_dkv)
                    ph_dkv ^= 1

                # Cross-GQA prefetch: either next qb in same head or qb_lo of next GQA head (h + 1)
                has_nxt_in_g = qb + 1 < qb_end
                has_nxt_g = (qb + 1 >= qb_end) & (g + 1 < gqa)
                if has_nxt_in_g | has_nxt_g:
                    if has_nxt_in_g:
                        qb_nxt = qb + 1
                        h_nxt = h
                    else:
                        qb_nxt = qb_lo
                        h_nxt = h + 1
                    pid_bh_nxt = b * H + h_nxt
                    m_nxt = qb_nxt * BM
                    bs_nxt = (m_nxt // 128) * 128
                    if IS_LOCAL:
                        mbarrier.expect(bar_q.index(nxt), qdo_bytes + p_bytes)
                        _tma_async_load(q_desc, [b, m_nxt, h_nxt, 0], bar_q.index(nxt), smem_q.index(nxt))
                        _tma_async_load(do_desc, [b, m_nxt, h_nxt, 0], bar_q.index(nxt), smem_do.index(nxt))
                        _tma_async_load(p_desc, [pid_bh_nxt, m_nxt, n0 - bs_nxt + SHIFT * 64], bar_q.index(nxt), smem_p.index(nxt))
                    else:
                        if qb_nxt < qb_far:
                            mbarrier.expect(bar_q.index(nxt), qdo_bytes + p_bytes)
                            _tma_async_load(q_desc, [b, m_nxt, h_nxt, 0], bar_q.index(nxt), smem_q.index(nxt))
                            _tma_async_load(do_desc, [b, m_nxt, h_nxt, 0], bar_q.index(nxt), smem_do.index(nxt))
                            _tma_async_load(p_desc, [pid_bh_nxt, m_nxt, n0 - bs_nxt + SHIFT * 64], bar_q.index(nxt), smem_p.index(nxt))
                        else:
                            mbarrier.expect(bar_q.index(nxt), qdo_bytes)
                            _tma_async_load(q_desc, [b, m_nxt, h_nxt, 0], bar_q.index(nxt), smem_q.index(nxt))
                            _tma_async_load(do_desc, [b, m_nxt, h_nxt, 0], bar_q.index(nxt), smem_do.index(nxt))

                m0 = qb * BM
                offs_m = m0 + gl.arange(0, BM, layout=col_lay)
                row_ok = offs_m < T
                row = (b * T + offs_m).to(gl.int64) * H + h
                lse = gl.load(LSE + row, mask=row_ok, other=0.0) * ln2_inv
                delta = gl.load(DELTA + row, mask=row_ok, other=0.0)

                is_int = (qb >= qb_int_lo) & (qb < qb_int_hi)
                is_all = (qb >= qb_all_lo) & (qb < qb_all_hi)
                # Strike #6B: hoist SMEM relative-bias load before waiting on bar_s to hide latency behind MMA
                if IS_LOCAL:
                    rt_l2 = smem_p.index(cur).permute((1, 0)).load(st_reg_lay).to(gl.float32) * ln2_inv
                    mbarrier.wait(bar_s, phase=ph_s)
                    ph_s ^= 1
                    st = tmem_st.load(st_reg_lay) * scale_l2 + rt_l2
                    if is_int:
                        pt = gl.exp2(st - lse[None, :])
                    else:
                        lo = gl.load(LO + b * T + offs_m, mask=row_ok, other=2147483647)
                        hi = offs_m + OFF
                        allowed = (offs_n[:, None] >= lo[None, :]) & (offs_n[:, None] <= hi[None, :])
                        pt = gl.where(allowed, gl.exp2(st - lse[None, :]), 0.0)
                else:
                    if qb < qb_far:
                        rt_l2 = smem_p.index(cur).permute((1, 0)).load(st_reg_lay).to(gl.float32) * ln2_inv
                        mbarrier.wait(bar_s, phase=ph_s)
                        ph_s ^= 1
                        st = tmem_st.load(st_reg_lay) * scale_l2
                        if is_int:
                            pt = gl.exp2((st + rt_l2) - lse[None, :])
                        else:
                            lo = gl.load(LO + b * T + offs_m, mask=row_ok, other=2147483647)
                            hi = offs_m + OFF
                            allowed = (offs_n[:, None] >= lo[None, :]) & (offs_n[:, None] <= hi[None, :])
                            in_rel = allowed & ((hi[None, :] - offs_n[:, None]) < E)
                            st = st + gl.where(in_rel, rt_l2, 0.0)
                            pt = gl.where(allowed, gl.exp2(st - lse[None, :]), 0.0)
                    else:
                        mbarrier.wait(bar_s, phase=ph_s)
                        ph_s ^= 1
                        st = tmem_st.load(st_reg_lay) * scale_l2
                        if is_all:
                            pt = gl.exp2(st - lse[None, :])
                        else:
                            lo = gl.load(LO + b * T + offs_m, mask=row_ok, other=2147483647)
                            hi = offs_m + OFF
                            allowed = (offs_n[:, None] >= lo[None, :]) & (offs_n[:, None] <= hi[None, :])
                            pt = gl.where(allowed, gl.exp2(st - lse[None, :]), 0.0)

                tmem_pt.store(gl.convert_layout(pt.to(gl.bfloat16), pt_reg_lay))
                tcgen05_mma(tmem_pt, smem_do.index(cur), tmem_dv, use_acc=(step_global > 0))

                mbarrier.wait(bar_dp, phase=ph_dp)
                ph_dp ^= 1
                dpt = tmem_dpt.load(st_reg_lay)
                dst = pt * (dpt - delta[None, :])
                tmem_dst.store(gl.convert_layout(dst.to(gl.bfloat16), pt_reg_lay))
                tcgen05_mma(tmem_dst, smem_q.index(cur), tmem_dk, use_acc=(step_global > 0), mbarriers=[bar_dkv])
                step_global += 1

        if step_global > 0:
            mbarrier.wait(bar_dkv, phase=ph_dkv)

        dk_out = (tmem_dk.load(dk_reg_lay) * scale).to(gl.bfloat16)
        dv_out = tmem_dv.load(dk_reg_lay).to(gl.bfloat16)
        smem_k.store(dk_out)
        smem_v.store(dv_out)
        fence_async_shared()
        _tma_async_store(dk_desc, [b, n0, kvh, 0], smem_k)
        _tma_async_store(dv_desc, [b, n0, kvh, 0], smem_v)
        tma.store_wait(0)


def launch_gluon_sm100_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    prof_2d: torch.Tensor,
    sink: torch.Tensor,
    first: torch.Tensor,
    out_bf16: torch.Tensor,
    lse: torch.Tensor,
    *,
    gate_4d: torch.Tensor | None,
    valid: torch.Tensor | None,
    gated_4d: torch.Tensor | None,
    query_offset: int,
    extent: int,
    scale: float,
    shift: int,
    is_local: bool,
) -> None:
    batch, sequence, heads, width = q.shape
    keys, kv_heads = k.shape[1], k.shape[2]
    lay4d_128 = gl.NVMMASharedLayout.get_default_for([1, 128, 1, 128], gl.bfloat16)
    lay3d_128 = gl.NVMMASharedLayout.get_default_for([1, 128, 128], gl.bfloat16)
    q_desc = TensorDescriptor.from_tensor(q, [1, 128, 1, 128], lay4d_128)
    k_desc = TensorDescriptor.from_tensor(k, [1, 128, 1, 128], lay4d_128)
    v_desc = TensorDescriptor.from_tensor(v, [1, 128, 1, 128], lay4d_128)
    p_desc = TensorDescriptor.from_tensor(prof_2d, [1, 128, 128], lay3d_128)
    out_desc = TensorDescriptor.from_tensor(out_bf16, [1, 128, 1, 128], lay4d_128)
    fuse_gate = gate_4d is not None and gated_4d is not None and valid is not None
    gate_desc = TensorDescriptor.from_tensor(gate_4d if fuse_gate else q, [1, 128, 1, 128], lay4d_128)
    gated_desc = TensorDescriptor.from_tensor(gated_4d if fuse_gate else out_bf16, [1, 128, 1, 128], lay4d_128)
    valid_arg = valid if fuse_gate else first
    _gluon_sm100_fwd_gated_kernel[(triton.cdiv(sequence, 128), batch * heads)](
        q_desc, k_desc, v_desc, p_desc, out_desc, gate_desc, gated_desc,
        sink, first, valid_arg, lse,
        sequence, keys, prof_2d.shape[1], query_offset, extent, scale, shift,
        H=heads, KVH=kv_heads, D=width, BM=128, BN=128, PW=prof_2d.shape[2],
        IS_LOCAL=is_local, FUSE_GATE=fuse_gate,
        num_warps=8,
    )


def launch_gluon_sm100_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    prof_2d: torch.Tensor,
    dprof_2d: torch.Tensor,
    first: torch.Tensor,
    last: torch.Tensor,
    lse: torch.Tensor,
    do: torch.Tensor,
    delta: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    *,
    query_offset: int,
    extent: int,
    scale: float,
    shift: int,
    is_local: bool,
) -> None:
    batch, sequence, heads, width = q.shape
    keys, kv_heads = k.shape[1], k.shape[2]
    lay4d_128 = gl.NVMMASharedLayout.get_default_for([1, 128, 1, 128], gl.bfloat16)
    lay3d_128 = gl.NVMMASharedLayout.get_default_for([1, 128, 128], gl.bfloat16)
    lay4d_64 = gl.NVMMASharedLayout.get_default_for([1, 64, 1, 128], gl.bfloat16)
    lay3d_64 = gl.NVMMASharedLayout.get_default_for([1, 64, 128], gl.bfloat16)

    q_desc128 = TensorDescriptor.from_tensor(q, [1, 128, 1, 128], lay4d_128)
    do_desc128 = TensorDescriptor.from_tensor(do, [1, 128, 1, 128], lay4d_128)
    k_desc128 = TensorDescriptor.from_tensor(k, [1, 128, 1, 128], lay4d_128)
    v_desc128 = TensorDescriptor.from_tensor(v, [1, 128, 1, 128], lay4d_128)
    p_desc128 = TensorDescriptor.from_tensor(prof_2d, [1, 128, 128], lay3d_128)
    dp_desc128 = TensorDescriptor.from_tensor(dprof_2d, [1, 128, 128], lay3d_128)
    dq_desc128 = TensorDescriptor.from_tensor(dq, [1, 128, 1, 128], lay4d_128)

    _gluon_sm100_bwd_q_kernel[(triton.cdiv(sequence, 128), batch * heads)](
        q_desc128, do_desc128, k_desc128, v_desc128, p_desc128, dp_desc128, dq_desc128,
        first, lse, delta,
        sequence, keys, prof_2d.shape[1], query_offset, extent, scale, shift,
        H=heads, KVH=kv_heads, D=width, BM=128, BN=128, PW=prof_2d.shape[2],
        IS_LOCAL=is_local, num_warps=8,
    )

    q_desc64 = TensorDescriptor.from_tensor(q, [1, 64, 1, 128], lay4d_64)
    do_desc64 = TensorDescriptor.from_tensor(do, [1, 64, 1, 128], lay4d_64)
    p_desc64 = TensorDescriptor.from_tensor(prof_2d, [1, 64, 128], lay3d_64)
    dk_desc128 = TensorDescriptor.from_tensor(dk, [1, 128, 1, 128], lay4d_128)
    dv_desc128 = TensorDescriptor.from_tensor(dv, [1, 128, 1, 128], lay4d_128)

    _gluon_sm100_bwd_k_kernel[(triton.cdiv(keys, 128), batch * kv_heads)](
        q_desc64, do_desc64, k_desc128, v_desc128, p_desc64, dk_desc128, dv_desc128,
        first, last, lse, delta,
        sequence, keys, prof_2d.shape[1], query_offset, extent, scale, shift,
        H=heads, KVH=kv_heads, D=width, BM=64, BN=128, PW=prof_2d.shape[2],
        IS_LOCAL=is_local, num_warps=8,
    )
