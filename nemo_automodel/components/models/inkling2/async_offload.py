# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Async pinned-CPU activation offload & lookahead H2D prefetch for Inkling-2 Loop training.

Supports three zero-drift Loop-activation memory reducers:
  1. Strike #9 ``MoEDispatchNVFP4Cache`` (``grouped_x`` NVFP4 tensor offload) -> cache all 48 visits.
  2. ``attention_replay`` ``(out_bf16, lse)`` offload -> fit ``reuse_attention_on_recompute=True`` with R=192.
  3. Pass-level Non-MoE activation offload (via ``saved_tensors_hooks``) -> pair with ``MOE_ONLY_AC=loop``.
"""

from __future__ import annotations

import os
from typing import Any

import torch
from torch.utils._python_dispatch import _disable_current_modes

_OFFLOAD_STREAM: torch.cuda.Stream | None = None
_PREFETCH_STREAM: torch.cuda.Stream | None = None
_DIAG_LOGGED: set[str] = set()

# Pinned host buffer pool keyed by dtype -> list of (bucket_numel, done_event | None, flat_cpu_tensor)
# Best-fit reuse prevents unbounded cudaHostAlloc fragmentation on dynamic MoE shapes.
_PINNED_POOL: dict[torch.dtype, list[tuple[int, torch.cuda.Event | None, torch.Tensor]]] = {}


def _get_streams(device: torch.device) -> tuple[torch.cuda.Stream, torch.cuda.Stream]:
    global _OFFLOAD_STREAM, _PREFETCH_STREAM
    if _OFFLOAD_STREAM is None:
        _OFFLOAD_STREAM = torch.cuda.Stream(device=device)
    if _PREFETCH_STREAM is None:
        _PREFETCH_STREAM = torch.cuda.Stream(device=device)
    return _OFFLOAD_STREAM, _PREFETCH_STREAM


def _bucket_numel(numel: int) -> int:
    # Align to 8M elements (8 MiB uint8 / 16 MiB bf16) for compact best-fit reuse across dynamic MoE shapes
    align = 8 << 20
    return ((numel + align - 1) // align) * align


def alloc_pinned_view(shape: tuple[int, ...], dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(view_cpu, backing_1d_cpu)`` from best-fit pinned pool (syncing prior H2D user)."""
    numel = 1
    for d in shape:
        numel *= d
    req = max(numel, 1)
    plist = _PINNED_POOL.get(dtype)
    if plist:
        max_accept = max(int(req * 1.45), req + (16 << 20))
        best_i = -1
        best_sz = 1 << 60
        for i, (sz, _ev, _buf) in enumerate(plist):
            if req <= sz <= max_accept and sz < best_sz:
                best_sz = sz
                best_i = i
        if best_i >= 0:
            _sz, ev, backing = plist.pop(best_i)
            if ev is not None:
                ev.synchronize()
            return backing[:numel].view(shape), backing
    bucket = _bucket_numel(req)
    backing = torch.empty((bucket,), dtype=dtype, pin_memory=True)
    return backing[:numel].view(shape), backing


def recycle_pinned(backing: torch.Tensor, dtype: torch.dtype, h2d_ev: torch.cuda.Event | None) -> None:
    """Return a 1D pinned buffer to the pool, tagged with the H2D event that must finish before reuse."""
    _PINNED_POOL.setdefault(dtype, []).append((int(backing.numel()), h2d_ev, backing))


def async_offload_tensor(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...], torch.dtype, torch.device, torch.cuda.Event]:
    """Start async D2H copy of CUDA tensor ``t`` on the offload stream and allow GPU storage release."""
    with _disable_current_modes():
        src = t if t.is_contiguous() else t.contiguous()
        dev = src.device
        off_s, _ = _get_streams(dev)
        comp_s = torch.cuda.current_stream(dev)
        ready_ev = torch.cuda.Event()
        ready_ev.record(comp_s)

        cpu_view, backing = alloc_pinned_view(tuple(src.shape), src.dtype)
        with torch.cuda.stream(off_s):
            off_s.wait_event(ready_ev)
            cpu_view.copy_(src, non_blocking=True)
            src.record_stream(off_s)
            d2h_ev = torch.cuda.Event()
            d2h_ev.record(off_s)
        return cpu_view, backing, tuple(src.shape), src.dtype, dev, d2h_ev


class OffloadedTensorHandle:
    """One asynchronously offloaded CUDA tensor with lookahead H2D prefetch support."""

    __slots__ = ("cpu_view", "backing", "shape", "dtype", "device", "d2h_ev", "gpu_tensor", "h2d_ev")

    def __init__(self, t: torch.Tensor) -> None:
        (
            self.cpu_view,
            self.backing,
            self.shape,
            self.dtype,
            self.device,
            self.d2h_ev,
        ) = async_offload_tensor(t)
        self.gpu_tensor: torch.Tensor | None = None
        self.h2d_ev: torch.cuda.Event | None = None

    def prefetch(self) -> None:
        if self.gpu_tensor is not None or self.cpu_view is None:
            return
        with _disable_current_modes():
            _, pre_s = _get_streams(self.device)
            with torch.cuda.stream(pre_s):
                pre_s.wait_event(self.d2h_ev)
                gpu = torch.empty(self.shape, dtype=self.dtype, device=self.device)
                gpu.copy_(self.cpu_view, non_blocking=True)
                ev = torch.cuda.Event()
                ev.record(pre_s)
            self.gpu_tensor = gpu
            self.h2d_ev = ev

    def restore(self) -> torch.Tensor:
        with _disable_current_modes():
            if self.gpu_tensor is None:
                self.prefetch()
            assert self.gpu_tensor is not None and self.h2d_ev is not None
            comp_s = torch.cuda.current_stream(self.device)
            comp_s.wait_event(self.h2d_ev)
            gpu = self.gpu_tensor
            gpu.record_stream(comp_s)
            backing = self.backing
            dtype = self.dtype
            ev = self.h2d_ev
            # Release references immediately and recycle pinned buffer once H2D completes
            self.gpu_tensor = None
            self.cpu_view = None
            self.backing = None
            self.h2d_ev = None
            self.d2h_ev = None
            recycle_pinned(backing, dtype, ev)
            return gpu


class OffloadedGroupedTensorRecord:
    """Async offloaded Strike #9 record ``(grouped_x, probs_clone, num_rows)``."""

    _CANDIDATE_ATTRS = (
        "rowwise_data",
        "columnwise_data",
        "scale_inv",
        "columnwise_scale_inv",
        "data",
        "data_t",
        "_rowwise_data",
        "_columnwise_data",
        "_scale_inv",
        "_columnwise_scale_inv",
    )

    def __init__(self, grouped_x: Any, probs_clone: torch.Tensor | None, num_rows: int, min_bytes: int = 1 << 20) -> None:
        self.grouped_x = grouped_x
        self.num_rows = num_rows
        self.attr_handles: list[tuple[str, OffloadedTensorHandle]] = []
        self.probs_handle: OffloadedTensorHandle | None = None
        self.probs_gpu: torch.Tensor | None = None
        self._restored = False

        checked: set[str] = set()
        candidates: list[str] = []
        if hasattr(grouped_x, "__dict__"):
            candidates.extend(grouped_x.__dict__.keys())
        candidates.extend(self._CANDIDATE_ATTRS)

        offloaded_bytes = 0
        kept_attrs: list[str] = []
        for attr in candidates:
            if attr in checked:
                continue
            checked.add(attr)
            try:
                val = getattr(grouped_x, attr, None)
            except Exception:
                continue
            if isinstance(val, torch.Tensor) and val.is_cuda:
                nbytes = val.numel() * val.element_size()
                if nbytes >= min_bytes:
                    try:
                        setattr(grouped_x, attr, None)
                    except Exception:
                        try:
                            setattr(grouped_x, attr, val.new_empty((0,)))
                        except Exception:
                            kept_attrs.append(f"{attr}({nbytes/1e6:.1f}MB:ro)")
                            continue
                    self.attr_handles.append((attr, OffloadedTensorHandle(val)))
                    offloaded_bytes += nbytes
                else:
                    kept_attrs.append(f"{attr}({nbytes/1e3:.0f}KB)")

        if probs_clone is not None and probs_clone.is_cuda and probs_clone.numel() * probs_clone.element_size() >= min_bytes:
            self.probs_handle = OffloadedTensorHandle(probs_clone)
            offloaded_bytes += probs_clone.numel() * probs_clone.element_size()
        else:
            self.probs_gpu = probs_clone

        if "s9" not in _DIAG_LOGGED and int(os.environ.get("RANK", "0")) == 0:
            _DIAG_LOGGED.add("s9")
            print(
                f"[S9_OFFLOAD_DIAG] type={type(grouped_x).__name__} offloaded={offloaded_bytes/(1024**2):.1f}MiB "
                f"attrs={[a for a, _ in self.attr_handles]} kept={kept_attrs[:8]}",
                flush=True,
            )

    def prefetch(self) -> None:
        if self._restored:
            return
        for _, h in self.attr_handles:
            h.prefetch()
        if self.probs_handle is not None:
            self.probs_handle.prefetch()

    def restore(self) -> tuple[Any, torch.Tensor | None, int]:
        if not self._restored:
            for attr, h in self.attr_handles:
                setattr(self.grouped_x, attr, h.restore())
            if self.probs_handle is not None:
                self.probs_gpu = self.probs_handle.restore()
                self.probs_handle = None
            self.attr_handles.clear()
            self._restored = True
        gx, pr, nr = self.grouped_x, self.probs_gpu, self.num_rows
        self.grouped_x = None
        self.probs_gpu = None
        return (gx, pr, nr)


# Global LIFO stacks for lookahead H2D prefetching during backward
_S9_OFFLOAD_STACK: list[OffloadedGroupedTensorRecord] = []
_ATTN_OFFLOAD_STACK: list[tuple[OffloadedTensorHandle, torch.Tensor]] = []


def s9_register_offload(rec: OffloadedGroupedTensorRecord) -> None:
    _S9_OFFLOAD_STACK.append(rec)


def s9_prefetch_ahead(depth: int = 2) -> None:
    # Pop any already-restored entries from top, then prefetch next `depth` entries
    while _S9_OFFLOAD_STACK and _S9_OFFLOAD_STACK[-1]._restored:
        _S9_OFFLOAD_STACK.pop()
    n = len(_S9_OFFLOAD_STACK)
    for idx in range(n - 1, max(-1, n - 1 - depth), -1):
        _S9_OFFLOAD_STACK[idx].prefetch()


def s9_reset_stack() -> None:
    _S9_OFFLOAD_STACK.clear()


def attn_register_offload(handle: OffloadedTensorHandle, lse: torch.Tensor) -> None:
    _ATTN_OFFLOAD_STACK.append((handle, lse))


def attn_prefetch_ahead(depth: int = 2) -> None:
    while _ATTN_OFFLOAD_STACK and _ATTN_OFFLOAD_STACK[-1][0].cpu_view is None and _ATTN_OFFLOAD_STACK[-1][0].gpu_tensor is None:
        _ATTN_OFFLOAD_STACK.pop()
    n = len(_ATTN_OFFLOAD_STACK)
    for idx in range(n - 1, max(-1, n - 1 - depth), -1):
        _ATTN_OFFLOAD_STACK[idx][0].prefetch()


# Pass-level Non-MoE activation offload stack (grouped by visit_group_id)
_ACT_GROUPS: list[list[OffloadedTensorHandle]] = []


class AsyncPassActivationOffload(torch.autograd.graph.saved_tensors_hooks):
    """Saved-tensor hook offloading large raw CUDA activation tensors (>= min_bytes) asynchronously.

    Skips nn.Parameters, TE tensor subclasses (e.g. NVFP4Tensor), and tensors < min_bytes (64 MiB default)
    so model weights, FSDP views, and compact metadata stay untouched on GPU.
    """

    def __init__(self, min_bytes: int = 64 << 20, prefetch_groups: int = 2) -> None:
        self._group: list[OffloadedTensorHandle] = []
        self._group_idx: int = -1
        self._min_bytes = min_bytes
        self._prefetch_groups = prefetch_groups
        self._offloaded_bytes = 0

        def _pack(t: torch.Tensor) -> Any:
            if (
                type(t) is not torch.Tensor
                or isinstance(t, torch.nn.Parameter)
                or not t.is_cuda
                or (t.numel() * t.element_size()) < self._min_bytes
            ):
                return t
            h = OffloadedTensorHandle(t)
            self._group.append(h)
            self._offloaded_bytes += t.numel() * t.element_size()
            return h

        def _unpack(packed: Any) -> torch.Tensor:
            if isinstance(packed, OffloadedTensorHandle):
                # Trigger lookahead H2D prefetch for the next `prefetch_groups` earlier visits!
                gidx = self._group_idx
                for prev in range(gidx - 1, max(-1, gidx - 1 - self._prefetch_groups), -1):
                    if prev < len(_ACT_GROUPS):
                        for hh in _ACT_GROUPS[prev]:
                            hh.prefetch()
                return packed.restore()
            return packed

        super().__init__(_pack, _unpack)

    def __enter__(self):
        self._group_idx = len(_ACT_GROUPS)
        _ACT_GROUPS.append(self._group)
        return super().__enter__()

    def __exit__(self, *args):
        ret = super().__exit__(*args)
        if "act" not in _DIAG_LOGGED and self._offloaded_bytes > 0 and int(os.environ.get("RANK", "0")) == 0:
            _DIAG_LOGGED.add("act")
            print(
                f"[ACT_OFFLOAD_DIAG] visit_group={self._group_idx} tensors={len(self._group)} "
                f"offloaded={self._offloaded_bytes/(1024**2):.1f}MiB",
                flush=True,
            )
        return ret


def reset_act_offload_groups() -> None:
    _ACT_GROUPS.clear()
