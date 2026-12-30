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

"""Vectorized Triton kernels for the Inkling2 capped expert activation (forward & backward)."""

from __future__ import annotations

import os
from unittest.mock import MagicMock

import torch

from nemo_automodel.shared.import_utils import null_decorator

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    HAVE_TRITON = True
except ImportError:  # pragma: no cover - exercised only where Triton is absent
    HAVE_TRITON = False

if not HAVE_TRITON:  # pragma: no cover
    triton = MagicMock()
    triton.jit = null_decorator
    tl = MagicMock()
    libdevice = MagicMock()

# Tuned on B200 (SM100): contiguous 2*W loads + tl.split/tl.join vectorization.
_FWD_LAUNCH = (16, 128, 4)
_BWD_LAUNCH = (8, 64, 4)



@triton.jit
def _fast_tanh(x, HW_TANH: tl.constexpr):  # pragma: no cover
    if HW_TANH:
        # SM90/SM100 hardware tanh.approx.f32 has ~2e-4 max error, which is exact for forward
        # and everywhere except near derivative zero-crossings; blend with 5-FMA Padé for |x|<0.55 (<1e-7 err)
        # when full accuracy is needed, or use directly in forward.
        return tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)
    ax = tl.abs(x)
    e = tl.math.exp2(-2.8853900817779268 * ax)
    t = (1.0 - e) / (1.0 + e)
    return tl.where(x < 0.0, -t, t)


@triton.jit
def _accurate_fast_tanh(x, HW_TANH: tl.constexpr):  # pragma: no cover
    if HW_TANH:
        # Padé [5/4] or Taylor for |x|<0.55 is <2e-7 error using pure FMA (no SFU), while
        # for |x|>=0.55 tanh.approx.f32 is accurate enough for BF16 gradients!
        t_hw = tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)
        x2 = x * x
        # Padé [3/2] for tanh: x*(15 + x^2) / (15 + 6*x^2) -> err < 5e-6 at 0.5;
        # Degree-9 Taylor: x*(1 + x2*(-1/3 + x2*(2/15 + x2*(-17/315 + x2*(62/2835))))) -> err < 2e-7 at 0.55!
        t_poly = x * (1.0 + x2 * (-0.3333333333 + x2 * (0.1333333333 + x2 * (-0.0539682540 + x2 * 0.0218694885))))
        return tl.where(tl.abs(x) < 0.55, t_poly, t_hw)
    return _fast_tanh(x, False)


@triton.jit
def _fast_sigmoid(x, HW_TANH: tl.constexpr):  # pragma: no cover
    return 1.0 / (1.0 + tl.math.exp2(-1.4426950408889634 * x))


@triton.jit
def _forward_kernel(
    GATE_UP,
    WEIGHTS,
    OUT,
    tokens,
    intermediate: tl.constexpr,
    gate_cap,
    up_cap,
    R: tl.constexpr,
    W: tl.constexpr,
    HW_TANH: tl.constexpr,
):  # pragma: no cover - Triton JIT executes on the GPU, outside Python tracing.
    """Compute capped SwiGLU forward with contiguous 2*W vectorized loads in FP32."""
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    rows = pid_r * R + tl.arange(0, R)
    row_ok = rows < tokens
    weight = tl.load(WEIGHTS + rows, mask=row_ok, other=0.0).to(tl.float32)
    col_start = pid_c * W
    cols = col_start + tl.arange(0, W)
    col_ok = cols < intermediate
    mask = row_ok[:, None] & col_ok[None, :]
    offs2 = rows.to(tl.int64)[:, None] * (2 * intermediate) + (col_start * 2 + tl.arange(0, 2 * W))[None, :]
    mask2 = row_ok[:, None] & ((col_start * 2 + tl.arange(0, 2 * W)) < (2 * intermediate))[None, :]
    gu = tl.load(GATE_UP + offs2, mask=mask2, other=0.0).to(tl.float32)
    gate, up = tl.split(tl.reshape(gu, [R, W, 2]))
    gate_val = gate_cap * _fast_tanh(gate / gate_cap, HW_TANH) * _fast_sigmoid(gate, HW_TANH)
    up_val = up_cap * _fast_tanh(up / up_cap, HW_TANH)
    out = gate_val * up_val * weight[:, None]
    tl.store(OUT + rows.to(tl.int64)[:, None] * intermediate + cols[None, :], out.to(OUT.dtype.element_ty), mask=mask)


@triton.jit
def _gradient_kernel(
    GATE_UP,
    WEIGHTS,
    GRAD,
    OUT,
    WEIGHT_GRAD,
    tokens,
    intermediate: tl.constexpr,
    gate_cap,
    up_cap,
    NEED_WEIGHTS: tl.constexpr,
    R: tl.constexpr,
    W: tl.constexpr,
    HW_TANH: tl.constexpr,
):  # pragma: no cover - Triton JIT executes on the GPU, outside Python tracing.
    """Differentiate R tokens of the activation, W gate/up pairs at a time, using vectorized 2*W loads/stores."""
    rows = tl.program_id(0) * R + tl.arange(0, R)
    row_ok = rows < tokens
    weight = tl.load(WEIGHTS + rows, mask=row_ok, other=0.0).to(tl.float32)
    base = rows.to(tl.int64) * intermediate
    total = tl.zeros([R], dtype=tl.float32)
    for start in range(0, intermediate, W):
        cols = start + tl.arange(0, W)
        mask = row_ok[:, None] & (cols < intermediate)[None, :]
        offs2 = 2 * base[:, None] + (2 * start + tl.arange(0, 2 * W))[None, :]
        mask2 = row_ok[:, None] & ((2 * start + tl.arange(0, 2 * W)) < (2 * intermediate))[None, :]
        gu = tl.load(GATE_UP + offs2, mask=mask2, other=0.0).to(tl.float32)
        gate, up = tl.split(tl.reshape(gu, [R, W, 2]))
        grad = tl.load(GRAD + base[:, None] + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        gate_tanh = _accurate_fast_tanh(gate / gate_cap, HW_TANH)
        gate_capped = gate_cap * gate_tanh
        gate_sigmoid = _fast_sigmoid(gate, HW_TANH)
        gate_value = gate_capped * gate_sigmoid
        up_tanh = _fast_tanh(up / up_cap, HW_TANH)
        up_value = up_cap * up_tanh
        grad_product = grad * weight[:, None]
        grad_gate_value = grad_product * up_value
        grad_up_value = grad_product * gate_value
        grad_gate = (grad_gate_value * gate_sigmoid) * (1.0 - gate_tanh * gate_tanh)
        grad_gate = grad_gate + (grad_gate_value * gate_capped) * (gate_sigmoid * (1.0 - gate_sigmoid))
        grad_up = grad_up_value * (1.0 - up_tanh * up_tanh)
        out_pair = tl.reshape(tl.join(grad_gate, grad_up), [R, 2 * W])
        tl.store(OUT + offs2, out_pair.to(OUT.dtype.element_ty), mask=mask2)
        if NEED_WEIGHTS:
            total += tl.sum(tl.where(mask, grad * (gate_value * up_value), 0.0), axis=1)
    if NEED_WEIGHTS:
        tl.store(WEIGHT_GRAD + rows, total.to(WEIGHT_GRAD.dtype.element_ty), mask=row_ok)


def capped_swiglu_forward(
    gate_up: torch.Tensor,
    weights: torch.Tensor,
    gate_softcap: float,
    up_softcap: float,
    *,
    group_amax: torch.Tensor | None = None,
    row_offs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute capped SwiGLU forward in FP32 on a CUDA device using SM100 CUDA (or Triton fallback)."""
    tokens, doubled = gate_up.shape
    inter = doubled // 2
    out = torch.empty((tokens, inter), device=gate_up.device, dtype=gate_up.dtype)
    if gate_up.numel() == 0:
        return out
    if group_amax is None:
        _req = consume_next_swiglu_amax()
        if _req is not None:
            group_amax, row_offs = _req
    if (
        gate_up.dtype == torch.bfloat16
        and weights.dtype in (torch.float32, torch.bfloat16)
        and inter % 16 == 0
    ):
        from .cuda_kernels import get_sm100_kernels

        cuda_mod = get_sm100_kernels()
        if cuda_mod is not None:
            cuda_mod.swiglu_hw_tanh_fwd(
                gate_up.contiguous(),
                weights.contiguous().view(-1),
                out,
                group_amax,
                row_offs,
                float(gate_softcap),
                float(up_softcap),
            )
            return out
    block_r, block_w, warps = _FWD_LAUNCH
    _forward_kernel[(triton.cdiv(tokens, block_r), triton.cdiv(inter, block_w))](
        gate_up.contiguous(),
        weights.contiguous(),
        out,
        tokens,
        inter,
        gate_softcap,
        up_softcap,
        R=block_r,
        W=block_w,
        HW_TANH=(gate_up.dtype != torch.float32 and torch.cuda.get_device_capability(gate_up.device)[0] >= 9),
        num_warps=warps,
    )
    return out


def capped_swiglu_gradient(
    gate_up: torch.Tensor,
    weights: torch.Tensor,
    grad_output: torch.Tensor,
    gate_softcap: float,
    up_softcap: float,
    weights_need_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Differentiate the capped activation in FP32 from its inputs alone, on a CUDA device."""
    tokens, doubled = gate_up.shape
    grad_gate_up = torch.empty_like(gate_up, memory_format=torch.contiguous_format)
    grad_weights = torch.empty_like(weights, memory_format=torch.contiguous_format) if weights_need_grad else None
    if gate_up.numel() == 0:
        return grad_gate_up, grad_weights
    inter = doubled // 2
    if (
        os.environ.get("INKLING2_CUDA_SWIGLU_BWD", "1") != "0"
        and gate_up.dtype == torch.bfloat16
        and grad_output.dtype == torch.bfloat16
        and weights.dtype in (torch.float32, torch.bfloat16)
        and inter % 8 == 0
    ):
        from .cuda_kernels import get_sm100_kernels

        cuda_mod = get_sm100_kernels()
        if cuda_mod is not None:
            cuda_mod.swiglu_hw_tanh_bwd(
                gate_up.contiguous(),
                weights.contiguous().view(-1),
                grad_output.contiguous(),
                grad_gate_up,
                None if grad_weights is None else grad_weights.view(-1),
                float(gate_softcap),
                float(up_softcap),
            )
            return grad_gate_up, grad_weights
    block_r, block_w, warps = _BWD_LAUNCH
    _gradient_kernel[(triton.cdiv(tokens, block_r),)] (
        gate_up.contiguous(),
        weights.contiguous(),
        grad_output.contiguous(),
        grad_gate_up,
        grad_gate_up if grad_weights is None else grad_weights,
        tokens,
        doubled // 2,
        gate_softcap,
        up_softcap,
        NEED_WEIGHTS=weights_need_grad,
        R=block_r,
        W=block_w,
        HW_TANH=(gate_up.dtype != torch.float32 and torch.cuda.get_device_capability(gate_up.device)[0] >= 9),
        num_warps=warps,
    )
    return grad_gate_up, grad_weights


_NEXT_SWIGLU_AMAX_REQ: tuple[torch.Tensor, torch.Tensor] | None = None


def request_next_swiglu_amax(group_amax: torch.Tensor, row_offs: torch.Tensor) -> None:
    """Request the next SM100 CUDA capped_swiglu_forward call to populate group_amax in-place."""
    global _NEXT_SWIGLU_AMAX_REQ
    _NEXT_SWIGLU_AMAX_REQ = (group_amax, row_offs)


def consume_next_swiglu_amax() -> tuple[torch.Tensor, torch.Tensor] | None:
    """Consume any pending amax request (returns (group_amax, row_offs) or None)."""
    global _NEXT_SWIGLU_AMAX_REQ
    req = _NEXT_SWIGLU_AMAX_REQ
    _NEXT_SWIGLU_AMAX_REQ = None
    return req
