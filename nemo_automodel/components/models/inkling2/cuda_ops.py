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

"""Autograd wrappers for SM100 CUDA Inkling2 primitives (L2Clip, ValueNorm, Accumulate/CloseBlock, AttnRes)."""

from __future__ import annotations

import os
import torch

from .cuda_kernels import get_sm100_kernels


def _enabled() -> bool:
    return os.environ.get("INKLING2_DISABLE_CUDA_OPS", "0") != "1"


def can_use_cuda_l2clip(x: torch.Tensor, scale: torch.Tensor | None, tau: torch.Tensor | None) -> bool:
    if not _enabled() or not x.is_cuda or x.dtype != torch.bfloat16 or x.ndim != 4:
        return False
    b, t, h, d = x.shape
    if d not in (128, 16) or b * t == 0:
        return False
    if x.stride(3) != 1 or x.stride(2) != d or x.stride(0) != t * x.stride(1):
        return False
    if (x.stride(1) * 2) % 16 != 0 or (x.data_ptr() % 16) != 0:
        return False
    if scale is not None and (scale.dtype != torch.float32 or not scale.is_contiguous()):
        return False
    if tau is not None and (tau.dtype != torch.float32 or not tau.is_contiguous() or tau.shape != (b, t)):
        return False
    return get_sm100_kernels() is not None


class _CudaL2ClipFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        x: torch.Tensor,
        scale: torch.Tensor | None,
        tau: torch.Tensor | None,
        threshold: float,
    ) -> torch.Tensor:
        mod = get_sm100_kernels()
        b, t, h, d = x.shape
        out = torch.empty((b, t, h, d), device=x.device, dtype=x.dtype)
        norm = torch.empty((b * t * h,), device=x.device, dtype=torch.float32)
        mod.l2clip_fwd(x, scale, tau, out, norm, float(threshold))
        ctx.save_for_backward(x, scale, tau, norm)
        ctx.threshold = float(threshold)
        return out

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx, grad_out: torch.Tensor):
        x, scale, tau, norm = ctx.saved_tensors
        mod = get_sm100_kernels()
        go = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        b, t, h, d = x.shape
        gx = torch.empty((b, t, h, d), device=x.device, dtype=x.dtype)
        gscale = torch.zeros_like(scale) if (scale is not None and ctx.needs_input_grad[1]) else None
        mod.l2clip_bwd(go, x, scale, tau, norm, gx, gscale, ctx.threshold)
        return gx, gscale, None, None


def cuda_l2clip(x: torch.Tensor, scale: torch.Tensor | None, threshold: float, tau: torch.Tensor | None) -> torch.Tensor:
    return _CudaL2ClipFn.apply(x, scale, tau, threshold)


def can_use_cuda_value_norm(x: torch.Tensor) -> bool:
    if not _enabled() or not x.is_cuda or x.dtype != torch.bfloat16 or x.shape[-1] != 128 or not x.is_contiguous():
        return False
    return x.numel() > 0 and get_sm100_kernels() is not None


class _CudaValueNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx, x: torch.Tensor, eps: float) -> torch.Tensor:
        mod = get_sm100_kernels()
        out = torch.empty_like(x)
        inv_rms = torch.empty((x.numel() // 128,), device=x.device, dtype=torch.float32)
        mod.value_norm_fwd(x, out, inv_rms, float(eps))
        ctx.save_for_backward(x, inv_rms)
        return out

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx, grad_out: torch.Tensor):
        x, inv_rms = ctx.saved_tensors
        mod = get_sm100_kernels()
        go = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        gx = torch.empty_like(x)
        mod.value_norm_bwd(go, x, inv_rms, gx)
        return gx, None


def cuda_value_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    return _CudaValueNormFn.apply(x, eps)


def can_use_cuda_accum_close(partial: torch.Tensor, update: torch.Tensor) -> bool:
    if not _enabled() or not partial.is_cuda or not update.is_cuda:
        return False
    if update.dtype != torch.bfloat16 or partial.dtype not in (torch.float32, torch.bfloat16):
        return False
    if not partial.is_contiguous() or not update.is_contiguous() or partial.shape != update.shape:
        return False
    if partial.numel() == 0 or (partial.numel() % 8) != 0:
        return False
    return get_sm100_kernels() is not None


class _CudaAccumulateFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx, partial: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        mod = get_sm100_kernels()
        out = torch.empty(partial.shape, device=partial.device, dtype=torch.float32)
        mod.accumulate_fwd(partial, update, out)
        ctx.p_dtype = partial.dtype
        ctx.u_dtype = update.dtype
        return out

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx, grad_out: torch.Tensor):
        gp = grad_out if ctx.p_dtype == grad_out.dtype else grad_out.to(ctx.p_dtype)
        gu = grad_out if ctx.u_dtype == grad_out.dtype else grad_out.to(ctx.u_dtype)
        return gp, gu


class _CudaCloseBlockFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx, partial: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        mod = get_sm100_kernels()
        out = torch.empty_like(update)
        mod.close_block_fwd(partial, update, out)
        ctx.p_dtype = partial.dtype
        return out

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx, grad_out: torch.Tensor):
        gp = grad_out.to(ctx.p_dtype) if ctx.p_dtype != grad_out.dtype else grad_out
        return gp, grad_out


def cuda_accumulate(partial: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
    return _CudaAccumulateFn.apply(partial, update)


def cuda_close_block(partial: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
    return _CudaCloseBlockFn.apply(partial, update)


def can_use_cuda_attnres(
    sources: tuple[torch.Tensor, ...],
    queries: torch.Tensor,
    norm_weights: tuple[torch.Tensor, ...] | None,
) -> bool:
    if not _enabled() or os.environ.get("INKLING2_DISABLE_CUDA_ATTNRES", "0") == "1":
        return False
    s_cnt = len(sources)
    if s_cnt < 1 or s_cnt > 6:
        return False
    if not queries.is_cuda or queries.dtype != torch.float32 or not queries.is_contiguous():
        return False
    if queries.ndim != 2 or queries.shape[1] != 2304 or queries.shape[0] not in (1, 3, 4):
        return False
    ref_shape = sources[0].shape
    if ref_shape[-1] != 2304 or sources[0].numel() == 0:
        return False
    fp32_count = 0
    for s in sources:
        if not s.is_cuda or not s.is_contiguous() or s.shape != ref_shape:
            return False
        if s.dtype == torch.float32:
            fp32_count += 1
        elif s.dtype != torch.bfloat16:
            return False
    if fp32_count > 1:
        return False
    if norm_weights is not None:
        if len(norm_weights) != queries.shape[0]:
            return False
        for nw in norm_weights:
            if not nw.is_cuda or nw.dtype != torch.bfloat16 or not nw.is_contiguous() or nw.shape != (2304,):
                return False
    return get_sm100_kernels() is not None


class _CudaAttnResFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        num_sources: int,
        num_q: int,
        norm_values: bool,
        do_norm: bool,
        eps: float,
        queries: torch.Tensor,
        *tensors: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        sources = list(tensors[:num_sources])
        nws = list(tensors[num_sources:]) if do_norm else []
        mod = get_sm100_kernels()
        shape = sources[0].shape
        n_tok = sources[0].numel() // 2304
        device = queries.device
        out_dtype = torch.bfloat16 if do_norm else torch.float32
        outs = [torch.empty(shape, device=device, dtype=out_dtype) for _ in range(num_q)]
        saved_scales = torch.empty((n_tok, num_sources), device=device, dtype=torch.float32)
        saved_weights = torch.empty((n_tok, num_q, num_sources), device=device, dtype=torch.float32)
        saved_norm_inv = torch.empty((n_tok, num_q), device=device, dtype=torch.float32) if do_norm else torch.empty(0, device=device, dtype=torch.float32)
        mod.attnres_fwd_2304(
            sources, queries, outs, nws, saved_scales, saved_weights, saved_norm_inv,
            bool(norm_values), bool(do_norm), float(eps) if eps is not None else float(torch.finfo(torch.float32).eps),
        )
        ctx.save_for_backward(queries, saved_scales, saved_weights, saved_norm_inv, *sources, *nws)
        ctx.meta = (num_sources, num_q, bool(norm_values), bool(do_norm))
        return tuple(outs)

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx, *grad_outs: torch.Tensor):
        num_sources, num_q, norm_values, do_norm = ctx.meta
        saved = ctx.saved_tensors
        queries, saved_scales, saved_weights, saved_norm_inv = saved[0], saved[1], saved[2], saved[3]
        sources = list(saved[4 : 4 + num_sources])
        nws = list(saved[4 + num_sources :]) if do_norm else []
        gouts = [g if g.is_contiguous() else g.contiguous() for g in grad_outs]
        gsrcs = [torch.empty_like(s) for s in sources]
        gQ = torch.zeros_like(queries)
        gNW = torch.zeros((num_q, 2304), device=queries.device, dtype=torch.float32) if do_norm else torch.empty(0, device=queries.device, dtype=torch.float32)
        mod = get_sm100_kernels()
        mod.attnres_bwd_2304(
            sources, queries, gouts, nws, saved_scales, saved_weights, saved_norm_inv,
            gsrcs, gQ, gNW, norm_values, do_norm,
        )
        gnw_outs = tuple(gNW[i].to(torch.bfloat16) for i in range(num_q)) if do_norm else ()
        return (None, None, None, None, None, gQ, *gsrcs, *gnw_outs)


def cuda_attnres(
    sources: tuple[torch.Tensor, ...],
    queries: torch.Tensor,
    *,
    normalize_values: bool,
    norm_weights: tuple[torch.Tensor, ...] | None = None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, ...]:
    do_norm = norm_weights is not None
    args = (*sources, *(norm_weights if do_norm else ()))
    return _CudaAttnResFn.apply(len(sources), queries.shape[0], normalize_values, do_norm, eps, queries, *args)
