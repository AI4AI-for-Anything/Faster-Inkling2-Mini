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


"""Triton attention with learned relative logits, a per-query sink and document-local causal keys.

One forward kernel and two backward kernels (queries; keys and values) compute, for every
query, a softmax over the keys of its own document up to its own position (inside a sliding
window in local layers) plus one sink of value zero. A relative logit, indexed by the
distance between query and key, is added to each score. The relative logits are read as
tiles from a per-query profile stored in key order, so a tile load is affine in both the
query and the key index, and their gradient is written back the same way.
"""

from __future__ import annotations

import os
from unittest.mock import MagicMock

import torch
from torch.nn import functional as F
from torch.utils._python_dispatch import _disable_current_modes

from nemo_automodel.shared.import_utils import null_decorator
from nemo_automodel.shared.recompute_replay import RecomputeReplay

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:  # pragma: no cover - exercised only where Triton is absent
    HAVE_TRITON = False

if not HAVE_TRITON:  # pragma: no cover
    triton = MagicMock()
    triton.jit = null_decorator
    tl = MagicMock()

# Launch shapes (query block, key block, warps, stages), measured on GB200 at head_dim 128.
_LAUNCH = {"forward": (64, 64, 4, 2), "query": (64, 32, 4, 3), "key": (64, 128, 8, 2)}
# FP32 inputs (reference checks) need twice the shared memory per tile.
_LAUNCH_FP32 = (32, 32, 4, 1)
# Query heads per program of the kernel that prepares the output gradient.
_TERM_ROWS = 64
# Query positions per block of the relative-profile layout: a multiple of the query block of the
# forward and query kernels, which read and write whole tiles.
_ALIGN = 64
# Profile columns kept free on each side of a row, and the unit of the layout's column shift: a
# multiple of the key block of those two kernels, so that their tiles stay inside the rows.
_MARGIN = 64
# A kernel reads a global only as a constexpr.
_ALIGN_K = tl.constexpr(_ALIGN)
_MARGIN_K = tl.constexpr(_MARGIN)


def _launch(name: str, q: torch.Tensor) -> tuple[int, int, int, int]:
    """Return (query block, key block, warps, stages) of one kernel for q's dtype."""
    return _LAUNCH_FP32 if q.dtype == torch.float32 else _LAUNCH[name]


@triton.jit
def _load_rows(
    base, rows, offs_d, row_ok, EVEN: tl.constexpr
):  # pragma: no cover - Triton JIT executes on the GPU, outside Python tracing.
    """Load a [rows, width] tile; rows past the end read as zero unless the length divides the block."""
    if EVEN:
        return tl.load(base + rows[:, None] + offs_d[None, :])
    return tl.load(base + rows[:, None] + offs_d[None, :], mask=row_ok[:, None], other=0.0)


@triton.jit
def _profile_rows(
    offs_m, b, h, G, ROWS, SHIFT, H: tl.constexpr, PW: tl.constexpr, WIDE: tl.constexpr
):  # pragma: no cover - Triton JIT executes on the GPU, outside Python tracing.
    """Return, per query, the profile offset that plus a key's index addresses the pair's logit.

    The rows are ordered by the query position's residue in its block of _ALIGN positions, then
    by sequence, block and head. In a row, key n is column n - block start + SHIFT * _MARGIN, the
    same for every query of the block.
    """
    block = offs_m // _ALIGN_K
    row = (offs_m % _ALIGN_K) * ROWS + (b * G + block) * H + h
    if WIDE:
        row = row.to(tl.int64)
    return row * PW - block * _ALIGN_K + SHIFT * _MARGIN_K


@triton.jit
def _key_blocks(
    lo, pid_m, T, S, OFF, E, BM: tl.constexpr, BN: tl.constexpr
):  # pragma: no cover - Triton JIT executes on the GPU, outside Python tracing.
    """Return the key blocks of one query block: [first, near) without and [near, end) with relative logits."""
    kb_lo = tl.min(lo, axis=0) // BN
    q_last = tl.minimum(pid_m * BM + BM - 1, T - 1)
    kb_end = tl.minimum(q_last + OFF, S - 1) // BN + 1
    # Key blocks before kb_near lie beyond the relative extent of every query of the block.
    kb_near = tl.minimum(tl.maximum(kb_lo, tl.maximum(pid_m * BM + OFF - E + 1, 0) // BN), kb_end)
    return kb_lo, kb_near, kb_end


@triton.jit
def _scores(
    q, k, PROF, prof_row, offs_n, lo, hi, E, scale, PRECISION: tl.constexpr, REL: tl.constexpr, DENSE: tl.constexpr
):  # pragma: no cover - Triton JIT executes on the GPU, outside Python tracing.
    """Return the scores [queries, keys] of one tile and which pairs are allowed.

    A query sees the keys from its first key to its own position. With REL the tile holds
    keys within the relative extent of some query: their relative logits are added. The
    queries of a tile share the column of each key, so with DENSE the whole tile is read
    as aligned vectors and the pairs outside the extent are dropped afterwards; otherwise
    only the pairs within the extent are read, one element at a time.
    """
    s = tl.dot(q, tl.trans(k), input_precision=PRECISION) * scale
    allowed = (offs_n[None, :] >= lo[:, None]) & (offs_n[None, :] <= hi[:, None])
    if REL:
        in_rel = allowed & ((hi[:, None] - offs_n[None, :]) < E)
        if DENSE:
            r = tl.load(PROF + prof_row[:, None] + offs_n[None, :])
            s = s + tl.where(in_rel, r.to(tl.float32), 0.0)
        else:
            r = tl.load(PROF + prof_row[:, None] + offs_n[None, :], mask=in_rel, other=0.0)
            s = s + r.to(tl.float32)
    return s, allowed


@triton.jit
def _forward_tile(
    q,
    K,
    V,
    PROF,
    prof_row,
    lo,
    hi,
    m_i,
    l_i,
    acc,
    kb,
    b,
    kvh,
    S,
    E,
    scale,
    KVH: tl.constexpr,
    D: tl.constexpr,
    BN: tl.constexpr,
    PRECISION: tl.constexpr,
    EVEN_N: tl.constexpr,
    WIDE: tl.constexpr,
    REL: tl.constexpr,
):  # pragma: no cover - Triton JIT executes on the GPU, outside Python tracing.
    """Fold one key block into the running softmax (base 2) and the value sum."""
    offs_n = kb * BN + tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    col_ok = offs_n < S
    col = b * S + offs_n
    if WIDE:
        col = col.to(tl.int64)
    col = (col * KVH + kvh) * D
    k = _load_rows(K, col, offs_d, col_ok, EVEN_N)
    s, allowed = _scores(q, k, PROF, prof_row, offs_n, lo, hi, E, scale, PRECISION, REL, True)
    s = tl.where(allowed, s * 1.4426950408889634, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(s, axis=1))
    alpha = tl.math.exp2(m_i - m_new)
    p = tl.math.exp2(s - m_new[:, None])
    l_i = l_i * alpha + tl.sum(p, axis=1)
    v = _load_rows(V, col, offs_d, col_ok, EVEN_N)
    acc = tl.dot(p.to(v.dtype), v, acc * alpha[:, None], input_precision=PRECISION)
    return m_new, l_i, acc


@triton.jit
def _forward_kernel(
    Q,
    K,
    V,
    PROF,
    SINK,
    LO,
    OUT,
    LSE,
    T,
    S,
    OFF,
    E,
    scale,
    G,
    ROWS,
    SHIFT,
    H: tl.constexpr,
    KVH: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    PRECISION: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    WIDE: tl.constexpr,
    PW: tl.constexpr,
):  # pragma: no cover - Triton JIT executes on the GPU, outside Python tracing.
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    kvh = h // (H // KVH)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    row_ok = offs_m < T
    row = b * T + offs_m
    if WIDE:
        row = row.to(tl.int64)
    row = row * H + h
    q = _load_rows(Q, row * D, offs_d, row_ok, EVEN_M)
    lo = tl.load(LO + b * T + offs_m, mask=row_ok, other=2147483647)
    hi = offs_m + OFF
    # The running softmax works in base 2. The sink is a key of value zero that every query
    # sees: it starts the softmax with weight one at its own logit.
    m_i = tl.load(SINK + row, mask=row_ok, other=0.0) * 1.4426950408889634
    l_i = tl.full([BM], 1.0, tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    prof_row = _profile_rows(offs_m, b, h, G, ROWS, SHIFT, H, PW, WIDE)
    kb_lo, kb_near, kb_end = _key_blocks(lo, pid_m, T, S, OFF, E, BM, BN)
    for kb in range(kb_lo, kb_near):
        m_i, l_i, acc = _forward_tile(
            q,
            K,
            V,
            PROF,
            prof_row,
            lo,
            hi,
            m_i,
            l_i,
            acc,
            kb,
            b,
            kvh,
            S,
            E,
            scale,
            KVH,
            D,
            BN,
            PRECISION,
            EVEN_N,
            WIDE,
            False,
        )
    for kb in range(kb_near, kb_end):
        m_i, l_i, acc = _forward_tile(
            q,
            K,
            V,
            PROF,
            prof_row,
            lo,
            hi,
            m_i,
            l_i,
            acc,
            kb,
            b,
            kvh,
            S,
            E,
            scale,
            KVH,
            D,
            BN,
            PRECISION,
            EVEN_N,
            WIDE,
            True,
        )
    out = acc / l_i[:, None]
    lse = (m_i + tl.math.log2(l_i)) * 0.6931471805599453
    if EVEN_M:
        tl.store(OUT + (row * D)[:, None] + offs_d[None, :], out)
        tl.store(LSE + row, lse)
    else:
        tl.store(OUT + (row * D)[:, None] + offs_d[None, :], out, mask=row_ok[:, None])
        tl.store(LSE + row, lse, mask=row_ok)


@triton.jit
def _query_tile(
    q,
    do,
    K,
    V,
    PROF,
    DPROF,
    prof_row,
    lo,
    hi,
    lse,
    delta,
    dq,
    kb,
    b,
    kvh,
    S,
    E,
    scale,
    KVH: tl.constexpr,
    D: tl.constexpr,
    BN: tl.constexpr,
    PRECISION: tl.constexpr,
    EVEN_N: tl.constexpr,
    WIDE: tl.constexpr,
    REL: tl.constexpr,
):  # pragma: no cover - Triton JIT executes on the GPU, outside Python tracing.
    """Add one key block's share of the query gradient and write its relative-logit gradient."""
    offs_n = kb * BN + tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    col_ok = offs_n < S
    col = b * S + offs_n
    if WIDE:
        col = col.to(tl.int64)
    col = (col * KVH + kvh) * D
    k = _load_rows(K, col, offs_d, col_ok, EVEN_N)
    v = _load_rows(V, col, offs_d, col_ok, EVEN_N)
    s, allowed = _scores(q, k, PROF, prof_row, offs_n, lo, hi, E, scale, PRECISION, REL, True)
    p = tl.where(allowed, tl.math.exp2((s - lse[:, None]) * 1.4426950408889634), 0.0)
    dp = tl.dot(do, tl.trans(v), input_precision=PRECISION)
    ds = p * (dp - delta[:, None])
    dq = tl.dot(ds.to(k.dtype), k, dq, input_precision=PRECISION)
    if REL:
        # Each query/key pair owns one profile element and this program owns its query rows. The whole
        # tile is written as aligned vectors: its other elements belong to no pair and are zero.
        in_rel = allowed & ((hi[:, None] - offs_n[None, :]) < E)
        tl.store(DPROF + prof_row[:, None] + offs_n[None, :], tl.where(in_rel, ds, 0.0).to(DPROF.dtype.element_ty))
    return dq


@triton.jit
def _backward_query_kernel(
    Q,
    K,
    V,
    PROF,
    LO,
    LSE,
    DO,
    DELTA,
    DQ,
    DPROF,
    T,
    S,
    OFF,
    E,
    scale,
    G,
    ROWS,
    SHIFT,
    H: tl.constexpr,
    KVH: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    PRECISION: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    WIDE: tl.constexpr,
    PW: tl.constexpr,
):  # pragma: no cover - Triton JIT executes on the GPU, outside Python tracing.
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    kvh = h // (H // KVH)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    row_ok = offs_m < T
    row = b * T + offs_m
    if WIDE:
        row = row.to(tl.int64)
    row = row * H + h
    q = _load_rows(Q, row * D, offs_d, row_ok, EVEN_M)
    do = _load_rows(DO, row * D, offs_d, row_ok, EVEN_M)
    lo = tl.load(LO + b * T + offs_m, mask=row_ok, other=2147483647)
    lse = tl.load(LSE + row, mask=row_ok, other=0.0)
    delta = tl.load(DELTA + row, mask=row_ok, other=0.0)
    hi = offs_m + OFF
    dq = tl.zeros([BM, D], tl.float32)
    prof_row = _profile_rows(offs_m, b, h, G, ROWS, SHIFT, H, PW, WIDE)
    kb_lo, kb_near, kb_end = _key_blocks(lo, pid_m, T, S, OFF, E, BM, BN)
    for kb in range(kb_lo, kb_near):
        dq = _query_tile(
            q,
            do,
            K,
            V,
            PROF,
            DPROF,
            prof_row,
            lo,
            hi,
            lse,
            delta,
            dq,
            kb,
            b,
            kvh,
            S,
            E,
            scale,
            KVH,
            D,
            BN,
            PRECISION,
            EVEN_N,
            WIDE,
            False,
        )
    for kb in range(kb_near, kb_end):
        dq = _query_tile(
            q,
            do,
            K,
            V,
            PROF,
            DPROF,
            prof_row,
            lo,
            hi,
            lse,
            delta,
            dq,
            kb,
            b,
            kvh,
            S,
            E,
            scale,
            KVH,
            D,
            BN,
            PRECISION,
            EVEN_N,
            WIDE,
            True,
        )
    if EVEN_M:
        tl.store(DQ + (row * D)[:, None] + offs_d[None, :], dq * scale)
    else:
        tl.store(DQ + (row * D)[:, None] + offs_d[None, :], dq * scale, mask=row_ok[:, None])


@triton.jit
def _clear_uncovered_kernel(
    DPROF,
    LO,
    T,
    S,
    OFF,
    E,
    G,
    ROWS,
    SHIFT,
    H: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    PW: tl.constexpr,
    WIDE: tl.constexpr,
):  # pragma: no cover - Triton JIT executes on the GPU, outside Python tracing.
    """Zero the profile-gradient columns that the query kernel leaves unwritten.

    With the same query blocks, the query kernel writes the columns of the key blocks that it reads
    with relative logits. The columns before and after them belong to no pair.
    """
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    offs_m = pid_m * BM + tl.arange(0, BM)
    lo = tl.load(LO + b * T + offs_m, mask=offs_m < T, other=2147483647)
    kb_lo, kb_near, kb_end = _key_blocks(lo, pid_m, T, S, OFF, E, BM, BN)
    prof_row = _profile_rows(offs_m, b, h, G, ROWS, SHIFT, H, PW, WIDE)
    # Column 0 of these rows holds key first * BN, and a row is PW // BN key blocks wide.
    first = (pid_m * BM // _ALIGN_K * _ALIGN_K - SHIFT * _MARGIN_K) // BN
    last = first + PW // BN
    zeros = tl.zeros([BM, BN], DPROF.dtype.element_ty)
    for block in range(first, tl.minimum(tl.maximum(kb_near, first), last)):
        tl.store(DPROF + prof_row[:, None] + (block * BN + tl.arange(0, BN))[None, :], zeros)
    for block in range(tl.minimum(tl.maximum(kb_end, first), last), last):
        tl.store(DPROF + prof_row[:, None] + (block * BN + tl.arange(0, BN))[None, :], zeros)


@triton.jit
def _softmax_term_kernel(
    GRAD, OUT, DO, DELTA, heads, D: tl.constexpr, R: tl.constexpr
):  # pragma: no cover - Triton JIT executes on the GPU, outside Python tracing.
    """Per query head: sum(dO * O) in FP32, and dO rounded to the dtype of the products."""
    rows = tl.program_id(0) * R + tl.arange(0, R)
    row_ok = rows < heads
    offsets = (rows.to(tl.int64) * D)[:, None] + tl.arange(0, D)[None, :]
    grad = tl.load(GRAD + offsets, mask=row_ok[:, None], other=0.0)
    out = tl.load(OUT + offsets, mask=row_ok[:, None], other=0.0)
    tl.store(DELTA + rows, tl.sum(grad * out, axis=1), mask=row_ok)
    tl.store(DO + offsets, grad.to(DO.dtype.element_ty), mask=row_ok[:, None])


@triton.jit
def _key_tile(
    k,
    v,
    Q,
    DO,
    PROF,
    LO,
    LSE,
    DELTA,
    offs_n,
    dk,
    dv,
    qb,
    b,
    h,
    T,
    OFF,
    E,
    scale,
    G,
    ROWS,
    SHIFT,
    H: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    PRECISION: tl.constexpr,
    EVEN_M: tl.constexpr,
    WIDE: tl.constexpr,
    PW: tl.constexpr,
    REL: tl.constexpr,
):  # pragma: no cover - Triton JIT executes on the GPU, outside Python tracing.
    """Add one query block's share of the key and value gradients."""
    offs_m = qb * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    row_ok = offs_m < T
    row = b * T + offs_m
    if WIDE:
        row = row.to(tl.int64)
    row = row * H + h
    q = _load_rows(Q, row * D, offs_d, row_ok, EVEN_M)
    do = _load_rows(DO, row * D, offs_d, row_ok, EVEN_M)
    lo = tl.load(LO + b * T + offs_m, mask=row_ok, other=2147483647)
    lse = tl.load(LSE + row, mask=row_ok, other=0.0)
    delta = tl.load(DELTA + row, mask=row_ok, other=0.0)
    hi = offs_m + OFF
    prof_row = _profile_rows(offs_m, b, h, G, ROWS, SHIFT, H, PW, WIDE)
    s, allowed = _scores(q, k, PROF, prof_row, offs_n, lo, hi, E, scale, PRECISION, REL, False)
    p = tl.where(allowed, tl.math.exp2((s - lse[:, None]) * 1.4426950408889634), 0.0)
    dv = tl.dot(tl.trans(p).to(do.dtype), do, dv, input_precision=PRECISION)
    dp = tl.dot(do, tl.trans(v), input_precision=PRECISION)
    ds = p * (dp - delta[:, None])
    dk = tl.dot(tl.trans(ds).to(q.dtype), q, dk, input_precision=PRECISION)
    return dk, dv


@triton.jit
def _backward_key_kernel(
    Q,
    K,
    V,
    PROF,
    LO,
    LAST,
    LSE,
    DO,
    DELTA,
    DK,
    DV,
    T,
    S,
    OFF,
    E,
    scale,
    G,
    ROWS,
    SHIFT,
    H: tl.constexpr,
    KVH: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    PRECISION: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    WIDE: tl.constexpr,
    PW: tl.constexpr,
):  # pragma: no cover - Triton JIT executes on the GPU, outside Python tracing.
    pid_n = tl.program_id(0)
    pid_bk = tl.program_id(1)
    b = pid_bk // KVH
    kvh = pid_bk % KVH
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    col_ok = offs_n < S
    col = b * S + offs_n
    if WIDE:
        col = col.to(tl.int64)
    col = (col * KVH + kvh) * D
    k = _load_rows(K, col, offs_d, col_ok, EVEN_N)
    v = _load_rows(V, col, offs_d, col_ok, EVEN_N)
    last = tl.load(LAST + b * S + offs_n, mask=col_ok, other=-1)
    # Queries that can see a key of this block lie between the block's first key and the last such query.
    qb_lo = tl.maximum(pid_n * BN - OFF, 0) // BM
    qb_end = (tl.minimum(tl.max(last, axis=0), T - 1) + BM) // BM
    # Query blocks from this one on lie beyond the relative extent of every key of the block.
    qb_far = tl.maximum(pid_n * BN + BN - 1 + E - OFF + BM - 1, 0) // BM
    qb_far = tl.minimum(tl.maximum(qb_far, qb_lo), qb_end)
    dk = tl.zeros([BN, D], tl.float32)
    dv = tl.zeros([BN, D], tl.float32)
    for g in range(H // KVH):
        h = kvh * (H // KVH) + g
        for qb in range(qb_lo, qb_far):
            dk, dv = _key_tile(
                k,
                v,
                Q,
                DO,
                PROF,
                LO,
                LSE,
                DELTA,
                offs_n,
                dk,
                dv,
                qb,
                b,
                h,
                T,
                OFF,
                E,
                scale,
                G,
                ROWS,
                SHIFT,
                H,
                D,
                BM,
                PRECISION,
                EVEN_M,
                WIDE,
                PW,
                True,
            )
        for qb in range(qb_far, qb_end):
            dk, dv = _key_tile(
                k,
                v,
                Q,
                DO,
                PROF,
                LO,
                LSE,
                DELTA,
                offs_n,
                dk,
                dv,
                qb,
                b,
                h,
                T,
                OFF,
                E,
                scale,
                G,
                ROWS,
                SHIFT,
                H,
                D,
                BM,
                PRECISION,
                EVEN_M,
                WIDE,
                PW,
                False,
            )
    if EVEN_N:
        tl.store(DK + col[:, None] + offs_d[None, :], dk * scale)
        tl.store(DV + col[:, None] + offs_d[None, :], dv)
    else:
        tl.store(DK + col[:, None] + offs_d[None, :], dk * scale, mask=col_ok[:, None])
        tl.store(DV + col[:, None] + offs_d[None, :], dv, mask=col_ok[:, None])


def key_ranges(
    valid: torch.Tensor,
    positions: torch.Tensor,
    key_valid: torch.Tensor,
    key_positions: torch.Tensor,
    query_offset: int,
    window: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Describe which keys each query sees as one contiguous range of the global token stream.

    Args:
        valid: Boolean query validity [batch, sequence].
        positions: Logical query positions [batch, sequence], restarting at each document.
        key_valid: Boolean key validity [batch, key_sequence], global under CP.
        key_positions: Logical key positions [batch, key_sequence].
        query_offset: Global column of the first local query.
        window: Largest number of keys a query sees, or None for all keys of its document.

    Returns:
        ``first`` int32 [batch, sequence]: the first key of every query; its last key is its
        own global column, and an invalid query gets a first key after that, an empty range.
        ``last`` int32 [batch, key_sequence]: the last local query that sees each key, or -1.
        A document is a run of valid tokens whose positions increase by one, so the keys
        between a query's document start and the query itself are exactly its own document.
        A row's first document may start at a nonzero position without its earlier tokens
        (after left padding, or after the empty halo of the first CP rank); its range starts
        at the first key of the query's run of valid keys.
    """
    sequence, keys = valid.shape[1], key_valid.shape[1]
    column = torch.arange(sequence, device=valid.device) + query_offset
    key_column = torch.arange(keys, device=valid.device)
    run_start = torch.where(key_valid, 0, key_column + 1).cummax(1).values
    first = torch.maximum((column - positions).clamp_min(0), run_start[:, query_offset : query_offset + sequence])
    if window is not None:
        first = torch.maximum(first, column - (window - 1))
    first = torch.where(valid, first, column + 1)
    origin = key_column - key_positions
    ends_run = torch.ones_like(key_valid)
    ends_run[:, :-1] = ~key_valid[:, 1:] | (origin[:, 1:] != origin[:, :-1])
    run_end = torch.where(ends_run, key_column, keys).flip(1).cummin(1).values.flip(1)
    last = run_end if window is None else torch.minimum(run_end, key_column + (window - 1))
    last = torch.where(key_valid, last - query_offset, -1)
    return first.to(torch.int32).contiguous(), last.to(torch.int32).contiguous()


# Every layer of one forward receives the same layout tensors, so the ranges of the last
# layout are kept per window (local layers share one, full layers the other).
_RANGES: dict[int | None, tuple[tuple[torch.Tensor, ...], int, tuple[torch.Tensor, torch.Tensor]]] = {}


def _layout_ranges(
    valid: torch.Tensor,
    positions: torch.Tensor,
    key_valid: torch.Tensor,
    key_positions: torch.Tensor,
    query_offset: int,
    window: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return :func:`key_ranges`, reusing the result while the same layout tensors come in."""
    layout = (valid, positions, key_valid, key_positions)
    entry = _RANGES.get(window)
    if entry is not None and entry[1] == query_offset and all(a is b for a, b in zip(entry[0], layout)):
        return entry[2]
    # Activation checkpointing replays a layer's operations by their count. With several pipeline
    # microbatches in flight a layer can find the entry in its forward and miss it in its
    # recomputation, so the operations of a miss run outside the dispatch modes in both passes.
    with _disable_current_modes():
        ranges = key_ranges(valid, positions, key_valid, key_positions, query_offset, window)
    _RANGES[window] = (layout, query_offset, ranges)
    return ranges


attention_replay: RecomputeReplay[tuple[torch.Tensor, torch.Tensor]] = RecomputeReplay("Inkling2 attention")
_ATTN_REPLAY_FWD_IDX: int = 0
"""Record/replay channel for a layer's attention output across the activation-checkpoint recomputation.

``Inkling2DecoderLayer.nemo_checkpoint_context_fn`` binds it around each checkpointed layer call when
``Inkling2TextConfig.reuse_attention_on_recompute`` is set. The checkpoint forward records the output
[batch, sequence, heads, head_dim] and the log-sum-exp [batch, sequence, heads] of each attention call,
both FP32; the recomputation takes them back instead of running the forward kernel. The backward reads
exactly these two forward results, so the gradients are unchanged.
"""


class _RelativeAttention(torch.autograd.Function):
    """Attention over document-local causal keys with relative logits and a zero-valued sink."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        profiles: torch.Tensor,
        sink: torch.Tensor,
        first: torch.Tensor,
        last: torch.Tensor,
        query_offset: int,
        scale: float,
        extent: int,
        shift: int,
    ) -> torch.Tensor:
        bound = attention_replay.current()
        kept = bound[0].take() if bound is not None and bound[1] == "replay" else None
        if kept is not None and hasattr(kept[0], "restore"):
            from .async_offload import attn_prefetch_ahead

            kept = (kept[0].restore(), kept[1])
            attn_prefetch_ahead(int(os.environ.get("INKLING2_ATTN_REPLAY_PREFETCH", "2") or "2"))
        if kept is not None:
            out, lse = kept
            ctx.save_for_backward(q, k, v, profiles, sink, first, last, out, lse)
            ctx.query_offset = query_offset
            ctx.scale = scale
            ctx.layout = (extent, shift)
            return out
        batch, sequence, heads, width = q.shape
        keys, kv_heads = k.shape[1], k.shape[2]
        out = torch.empty(batch, sequence, heads, width, device=q.device, dtype=torch.float32)
        lse = torch.empty(batch, sequence, heads, device=q.device, dtype=torch.float32)
        block_m, block_n, warps, stages = _launch("forward", q)
        _forward_kernel[(triton.cdiv(sequence, block_m), batch * heads)](
            q,
            k,
            v,
            profiles,
            sink,
            first,
            out,
            lse,
            sequence,
            keys,
            query_offset,
            extent,
            scale,
            triton.cdiv(sequence, _ALIGN),
            profiles.shape[1],
            shift,
            H=heads,
            KVH=kv_heads,
            D=width,
            BM=block_m,
            BN=block_n,
            PRECISION=_precision(q),
            EVEN_M=sequence % block_m == 0,
            EVEN_N=keys % block_n == 0,
            WIDE=_wide(q, k, profiles),
            PW=profiles.shape[2],
            num_warps=warps,
            num_stages=stages,
        )
        if bound is not None and bound[1] == "record":
            # An alias without history: the returned tensor will own this call's graph node.
            bound[0].record((out.detach(), lse))
        ctx.save_for_backward(q, k, v, profiles, sink, first, last, out, lse)
        ctx.query_offset = query_offset
        ctx.scale = scale
        ctx.layout = (extent, shift)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: torch.autograd.function.FunctionCtx, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        q, k, v, profiles, sink, first, last, out, lse = ctx.saved_tensors
        batch, sequence, heads, width = q.shape
        keys, kv_heads = k.shape[1], k.shape[2]
        extent, shift = ctx.layout
        blocks = triton.cdiv(sequence, _ALIGN)
        # sum(dO * O) is the softmax's own term; it is taken in FP32 before dO is rounded for the products.
        delta = torch.empty_like(lse)
        do = torch.empty_like(q)
        _softmax_term_kernel[(triton.cdiv(lse.numel(), _TERM_ROWS),)](
            grad_out.contiguous(), out, do, delta, lse.numel(), D=width, R=_TERM_ROWS
        )
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        # The buffer starts uninitialized. The query kernel writes the key blocks that it reads with
        # relative logits; the columns around those blocks are cleared first.
        dprof = torch.empty_like(profiles)
        block_m, block_n, warps, stages = _launch("query", q)
        _clear_uncovered_kernel[(blocks * _ALIGN // block_m, batch * heads)](
            dprof,
            first,
            sequence,
            keys,
            ctx.query_offset,
            extent,
            blocks,
            profiles.shape[1],
            shift,
            H=heads,
            BM=block_m,
            BN=block_n,
            PW=profiles.shape[2],
            WIDE=_wide(q, k, profiles),
        )
        _backward_query_kernel[(triton.cdiv(sequence, block_m), batch * heads)](
            q,
            k,
            v,
            profiles,
            first,
            lse,
            do,
            delta,
            dq,
            dprof,
            sequence,
            keys,
            ctx.query_offset,
            extent,
            ctx.scale,
            blocks,
            profiles.shape[1],
            shift,
            H=heads,
            KVH=kv_heads,
            D=width,
            BM=block_m,
            BN=block_n,
            PRECISION=_precision(q),
            EVEN_M=sequence % block_m == 0,
            EVEN_N=keys % block_n == 0,
            WIDE=_wide(q, k, profiles),
            PW=profiles.shape[2],
            num_warps=warps,
            num_stages=stages,
        )
        block_m, block_n, warps, stages = _launch("key", q)
        _backward_key_kernel[(triton.cdiv(keys, block_n), batch * kv_heads)](
            q,
            k,
            v,
            profiles,
            first,
            last,
            lse,
            do,
            delta,
            dk,
            dv,
            sequence,
            keys,
            ctx.query_offset,
            extent,
            ctx.scale,
            blocks,
            profiles.shape[1],
            shift,
            H=heads,
            KVH=kv_heads,
            D=width,
            BM=block_m,
            BN=block_n,
            PRECISION=_precision(q),
            EVEN_M=sequence % block_m == 0,
            EVEN_N=keys % block_n == 0,
            WIDE=_wide(q, k, profiles),
            PW=profiles.shape[2],
            num_warps=warps,
            num_stages=stages,
        )
        # The sink is a key of value zero: its gradient is minus its probability times sum(dO * O).
        dsink = -torch.exp(sink - lse) * delta
        return dq, dk, dv, dprof, dsink, None, None, None, None, None, None


def _wide(*tensors: torch.Tensor) -> bool:
    """Whether an element offset of one of the tensors needs 64 bits."""
    return any(tensor.numel() >= 2**31 for tensor in tensors)


def _precision(q: torch.Tensor) -> str:
    """Exact FP32 products for FP32 inputs (reference checks); low-precision inputs use their own."""
    return "ieee" if q.dtype == torch.float32 else "tf32"


def _aligned_profiles(relative: torch.Tensor, table: torch.Tensor, query_offset: int) -> tuple[torch.Tensor, int]:
    """Return every query's relative logits, laid out so that a tile of queries by keys is a rectangle.

    Stored by distance, the logits of neighbouring queries for one key sit one column apart, and a
    kernel has to read a tile element by element. Here the queries of a block of _ALIGN positions
    share their columns: key n is column n - block start + shift * _MARGIN. A query's row is then the
    table shifted by its position's residue in the block, so the rows are grouped by residue and one
    batched product serves all residues.

    Args:
        relative: Relative features [batch, sequence, heads, d_rel].
        table: Relative table [d_rel, extent]; column d holds distance d.
        query_offset: Global key column of the first local query.

    Returns:
        Logits [_ALIGN, batch * blocks * heads, width] in relative's dtype, ordered by residue, then
        sequence, block and head; and the shift.
    """
    batch, sequence, heads, features = relative.shape
    extent = table.shape[-1]
    blocks = -(-sequence // _ALIGN)
    padded = -(-extent // _MARGIN) * _MARGIN
    # The shift is a whole number of margins; the slack moves every row right to make it so.
    shift = -(-(padded + _MARGIN - query_offset) // _MARGIN)
    slack = shift * _MARGIN - (padded + _MARGIN - query_offset)
    width = padded + _ALIGN + 2 * _MARGIN + (_MARGIN if slack else 0)
    # A query's own key is the last column of the flipped table, which starts at column residue + start:
    # the rows of the residues are the windows of the padded table, taken from the last one back.
    start = padded - extent + _MARGIN + slack + 1
    flipped = F.pad(table.flip(-1), (_ALIGN - 1 + start, width - extent - start))
    shifted = flipped.unfold(-1, width, 1).flip(1).transpose(0, 1)
    if blocks * _ALIGN != sequence:
        relative = F.pad(relative, (0, 0, 0, 0, 0, blocks * _ALIGN - sequence))
    by_residue = relative.view(batch, blocks, _ALIGN, heads, features).permute(2, 0, 1, 3, 4)
    return torch.bmm(by_residue.reshape(_ALIGN, batch * blocks * heads, features), shifted), shift




_TMA_ALIGN = 128
_TMA_MARGIN = 64
_TMA_ALLOCATOR_SET = False


def _ensure_tma_allocator() -> None:
    if hasattr(triton, "set_allocator"):
        triton.set_allocator(lambda size, align, stream: torch.empty(size, dtype=torch.int8, device="cuda"))


class _StridedProfileBMM(torch.autograd.Function):
    """Zero-copy strided bmm writing [M, ALIGN, PW] contiguous directly from [ALIGN, M, D_REL] @ [ALIGN, D_REL, PW]."""

    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        align, m, _ = a.shape
        pw = b.shape[2]
        out_backing = torch.empty((m, align, pw), device=a.device, dtype=a.dtype)
        torch.bmm(a, b, out=out_backing.transpose(0, 1))
        ctx.save_for_backward(a, b)
        return out_backing

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx, grad_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a, b = ctx.saved_tensors
        go_v = grad_out.transpose(0, 1)
        da = torch.bmm(go_v, b.transpose(1, 2))
        db = torch.bmm(a.transpose(1, 2), go_v)
        return da, db


def _aligned_profiles_tma_raw(
    relative: torch.Tensor,
    table: torch.Tensor,
    query_offset: int,
    *,
    return_parts: bool = False,
):
    """Build contiguous [B*H, G*128, PW] relative profiles without autograd graph (Strike #6A)."""
    batch, sequence, heads, features = relative.shape
    extent = table.shape[-1]
    blocks = -(-sequence // _TMA_ALIGN)
    padded = -(-extent // _TMA_MARGIN) * _TMA_MARGIN
    shift = -(-(padded + _TMA_MARGIN - query_offset) // _TMA_MARGIN)
    slack = shift * _TMA_MARGIN - (padded + _TMA_MARGIN - query_offset)
    width = padded + _TMA_ALIGN + 2 * _TMA_MARGIN + (_TMA_MARGIN if slack else 0)
    width = -(-width // 64) * 64
    start = padded - extent + _TMA_MARGIN + slack + 1
    flipped = F.pad(table.flip(-1), (_TMA_ALIGN - 1 + start, width - extent - start))
    shifted = flipped.unfold(-1, width, 1).flip(1).transpose(0, 1).contiguous()
    rel_pad = F.pad(relative, (0, 0, 0, 0, 0, blocks * _TMA_ALIGN - sequence)) if blocks * _TMA_ALIGN != sequence else relative
    by_res = rel_pad.view(batch, blocks, _TMA_ALIGN, heads, features).permute(2, 0, 3, 1, 4).contiguous()
    m = batch * heads * blocks
    a = by_res.view(_TMA_ALIGN, m, features)
    out_backing = torch.empty((m, _TMA_ALIGN, width), device=a.device, dtype=a.dtype)
    torch.bmm(a, shifted, out=out_backing.transpose(0, 1))
    prof_2d = out_backing.view(batch * heads, blocks * _TMA_ALIGN, width)
    if return_parts:
        return prof_2d, shift, a, shifted, (blocks, width, start)
    return prof_2d, shift


@triton.jit
def _fused_prof_bwd_wgrid_kernel(
    DPROF,
    A,
    SHIFTED,
    DA_PART,
    DB_FP32,
    M,
    W,
    R: tl.constexpr,
    F_DIM: tl.constexpr,
    BM: tl.constexpr,
    BW: tl.constexpr,
):  # pragma: no cover
    """Strike #10: single-read streaming dprof_2d -> partial da + FP32 db (zero atomics, deterministic)."""
    pid_r = tl.program_id(0).to(tl.int64)
    pid_w = tl.program_id(1).to(tl.int64)
    w0 = pid_w * BW
    offs_w = w0 + tl.arange(0, BW)
    w_ok = offs_w < W
    offs_f = tl.arange(0, F_DIM)

    # Keep shifted[pid_r, :, w_tile] ([F_DIM, BW]) resident in registers/SMEM
    sh_ptrs = SHIFTED + (pid_r * F_DIM + offs_f[:, None]) * W + offs_w[None, :]
    sh = tl.load(sh_ptrs, mask=w_ok[None, :], other=0.0)
    sh_t = tl.trans(sh)  # [BW, F_DIM]

    db_acc = tl.zeros([F_DIM, BW], dtype=tl.float32)
    stride_dp_m = R * W
    base_dp_r = pid_r * W
    base_a_r = pid_r * M.to(tl.int64) * F_DIM
    base_da = (pid_w * R + pid_r) * M.to(tl.int64) * F_DIM

    for m0 in range(0, M, BM):
        offs_m = m0 + tl.arange(0, BM)
        m_ok = offs_m < M
        dp_ptrs = DPROF + offs_m.to(tl.int64)[:, None] * stride_dp_m + base_dp_r + offs_w[None, :]
        dp = tl.load(dp_ptrs, mask=m_ok[:, None] & w_ok[None, :], other=0.0)

        da_tile = tl.dot(dp, sh_t)  # [BM, F_DIM]
        da_ptrs = DA_PART + base_da + offs_m.to(tl.int64)[:, None] * F_DIM + offs_f[None, :]
        tl.store(da_ptrs, da_tile.to(DA_PART.dtype.element_ty), mask=m_ok[:, None])

        a_ptrs = A + base_a_r + offs_m.to(tl.int64)[:, None] * F_DIM + offs_f[None, :]
        a_tile = tl.load(a_ptrs, mask=m_ok[:, None], other=0.0)
        db_acc = tl.dot(tl.trans(a_tile), dp, db_acc)

    db_ptrs = DB_FP32 + (pid_r * F_DIM + offs_f[:, None]) * W + offs_w[None, :]
    tl.store(db_ptrs, db_acc, mask=w_ok[None, :])


@triton.jit
def _reduce_da_and_permute_kernel(
    DA_PART,
    D_REL_FULL,
    M,
    H: tl.constexpr,
    BLOCKS: tl.constexpr,
    R: tl.constexpr,
    F_DIM: tl.constexpr,
    NW: tl.constexpr,
    BM: tl.constexpr,
):  # pragma: no cover
    """Strike #10: reduce NW width-shards of da_part in FP32 and scatter directly to [B, blocks*R, H, F]."""
    pid_r = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BM + tl.arange(0, BM)
    m_ok = offs_m < M
    offs_f = tl.arange(0, F_DIM)

    acc = tl.zeros([BM, F_DIM], dtype=tl.float32)
    stride_nw = R * M.to(tl.int64) * F_DIM
    base_r = pid_r * M.to(tl.int64) * F_DIM
    for w_idx in tl.static_range(NW):
        ptrs = DA_PART + w_idx * stride_nw + base_r + offs_m.to(tl.int64)[:, None] * F_DIM + offs_f[None, :]
        acc += tl.load(ptrs, mask=m_ok[:, None], other=0.0).to(tl.float32)

    blk = offs_m % BLOCKS
    bh = offs_m // BLOCKS
    b_idx = bh // H
    h_idx = bh - b_idx * H
    out_row = ((b_idx * BLOCKS + blk) * R + pid_r) * H + h_idx
    out_ptrs = D_REL_FULL + out_row.to(tl.int64)[:, None] * F_DIM + offs_f[None, :]
    tl.store(out_ptrs, acc.to(D_REL_FULL.dtype.element_ty), mask=m_ok[:, None])


def _direct_d_tab_from_db(db: torch.Tensor, extent: int, start: int) -> torch.Tensor:
    """Strike #10: zero-copy diagonal adjoint reduction of db [R, F, W] -> d_table [F, extent]."""
    r_dim, f_dim, _ = db.shape
    s_r, s_f, s_w = db.stride()
    diag = db.as_strided(
        size=(r_dim, f_dim, extent),
        stride=(s_r + s_w, s_f, s_w),
        storage_offset=db.storage_offset() + start * s_w,
    )
    return diag.sum(dim=0).flip(-1)


def _aligned_profiles_tma_bwd_raw(
    dprof_2d: torch.Tensor,
    relative: torch.Tensor,
    table: torch.Tensor,
    query_offset: int,
    *,
    parts: tuple[torch.Tensor, torch.Tensor, tuple[int, int, int]] | None = None,
    need_rel: bool = True,
    need_tab: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Differentiate _aligned_profiles_tma_raw using Strike #10 single-read Triton kernel (or fallback)."""
    if not need_rel and not need_tab:
        return None, None
    batch, sequence, heads, features = relative.shape
    extent = table.shape[-1]
    if parts is not None:
        a, shifted, (blocks, width, start) = parts
    else:
        _, _, a, shifted, (blocks, width, start) = _aligned_profiles_tma_raw(
            relative, table, query_offset, return_parts=True
        )
    m = batch * heads * blocks
    can_direct_tab = start >= 0 and (start + _TMA_ALIGN - 1 + extent <= width)
    use_fused = (
        os.environ.get("INKLING2_FUSED_PROF_BWD", "1") != "0"
        and need_rel
        and need_tab
        and HAVE_TRITON
        and dprof_2d.is_cuda
        and dprof_2d.dtype in (torch.bfloat16, torch.float16)
        and 16 <= features <= 64
        and (features & (features - 1)) == 0
        and can_direct_tab
    )
    if use_fused:
        bw = 128
        bm = 128
        nw = triton.cdiv(width, bw)
        da_part = torch.empty((nw, _TMA_ALIGN, m, features), device=dprof_2d.device, dtype=dprof_2d.dtype)
        db_fp32 = torch.empty((_TMA_ALIGN, features, width), device=dprof_2d.device, dtype=torch.float32)
        dprof_c = dprof_2d if dprof_2d.is_contiguous() else dprof_2d.contiguous()
        _fused_prof_bwd_wgrid_kernel[(_TMA_ALIGN, nw)](
            dprof_c, a, shifted, da_part, db_fp32, m, width,
            R=_TMA_ALIGN, F_DIM=features, BM=bm, BW=bw,
            num_warps=4, num_stages=2,
        )
        d_rel_full = torch.empty((batch, blocks * _TMA_ALIGN, heads, features), device=relative.device, dtype=relative.dtype)
        _reduce_da_and_permute_kernel[(_TMA_ALIGN, triton.cdiv(m, 128))](
            da_part, d_rel_full, m,
            H=heads, BLOCKS=blocks, R=_TMA_ALIGN, F_DIM=features, NW=nw, BM=128,
            num_warps=4,
        )
        d_rel = d_rel_full[:, :sequence] if blocks * _TMA_ALIGN != sequence else d_rel_full
        d_tab = _direct_d_tab_from_db(db_fp32, extent, start).to(table.dtype)
        return d_rel, d_tab

    # Fallback standard bmm path (still reuses zero-copy diagonal reduction when in-bounds)
    go_v = dprof_2d.view(m, _TMA_ALIGN, width).transpose(0, 1)
    d_rel = None
    if need_rel:
        da = torch.bmm(go_v, shifted.transpose(1, 2))
        d_rel_full = da.view(_TMA_ALIGN, batch, heads, blocks, features).permute(1, 3, 0, 2, 4).reshape(
            batch, blocks * _TMA_ALIGN, heads, features
        )
        d_rel = (d_rel_full[:, :sequence] if blocks * _TMA_ALIGN != sequence else d_rel_full).to(relative.dtype)
    d_tab = None
    if need_tab:
        db = torch.bmm(a.transpose(1, 2), go_v)
        if can_direct_tab:
            d_tab = _direct_d_tab_from_db(db.float(), extent, start).to(table.dtype)
        else:
            with torch.enable_grad():
                t_leaf = table.detach().requires_grad_(True)
                flipped = F.pad(t_leaf.flip(-1), (_TMA_ALIGN - 1 + start, width - extent - start))
                sh_ref = flipped.unfold(-1, width, 1).flip(1).transpose(0, 1)
                (d_tab,) = torch.autograd.grad(sh_ref, t_leaf, db)
    return d_rel, d_tab


def _aligned_profiles_tma(relative: torch.Tensor, table: torch.Tensor, query_offset: int) -> tuple[torch.Tensor, int]:
    """Build contiguous [B*H, G*128, PW] relative profiles via zero-copy strided cuBLAS bmm for TMA loads."""
    batch, sequence, heads, features = relative.shape
    extent = table.shape[-1]
    blocks = -(-sequence // _TMA_ALIGN)
    padded = -(-extent // _TMA_MARGIN) * _TMA_MARGIN
    shift = -(-(padded + _TMA_MARGIN - query_offset) // _TMA_MARGIN)
    slack = shift * _TMA_MARGIN - (padded + _TMA_MARGIN - query_offset)
    width = padded + _TMA_ALIGN + 2 * _TMA_MARGIN + (_TMA_MARGIN if slack else 0)
    width = -(-width // 64) * 64
    start = padded - extent + _TMA_MARGIN + slack + 1
    flipped = F.pad(table.flip(-1), (_TMA_ALIGN - 1 + start, width - extent - start))
    shifted = flipped.unfold(-1, width, 1).flip(1).transpose(0, 1).contiguous()
    if blocks * _TMA_ALIGN != sequence:
        relative = F.pad(relative, (0, 0, 0, 0, 0, blocks * _TMA_ALIGN - sequence))
    by_res = relative.view(batch, blocks, _TMA_ALIGN, heads, features).permute(2, 0, 3, 1, 4).contiguous()
    m = batch * heads * blocks
    prof_backing = _StridedProfileBMM.apply(by_res.view(_TMA_ALIGN, m, features), shifted)
    return prof_backing.view(batch * heads, blocks * _TMA_ALIGN, width), shift


@triton.jit
def _htma_clear_uncovered_kernel(
    DPROF_2D, LO, T, S, T_PROF, OFF, E, SHIFT,
    H: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, PW: tl.constexpr,
):  # pragma: no cover
    """Zero only the uncovered columns of DPROF_2D around [kb_near, kb_end) before _htma_bwd_q_kernel."""
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    m0 = pid_m * BM
    offs_m = m0 + tl.arange(0, BM)
    row_ok = offs_m < T
    lo = tl.load(LO + b * T + offs_m, mask=row_ok, other=2147483647)
    kb_lo = tl.min(lo, axis=0) // BN
    q_last = tl.minimum(m0 + BM - 1, T - 1)
    kb_end = tl.minimum(q_last + OFF, S - 1) // BN + 1
    kb_near = tl.minimum(tl.maximum(tl.maximum(m0 + OFF - (E - 1), 0) // BN, kb_lo), kb_end)
    block_start = (m0 // 128) * 128
    col_shift = SHIFT * 64 - block_start
    cov_lo = tl.where(m0 < T, kb_near * BN + col_shift, PW)
    cov_hi = tl.where(m0 < T, kb_end * BN + col_shift, PW)
    base = (pid_bh.to(tl.int64) * T_PROF + offs_m)[:, None] * PW
    zero = tl.zeros([BM, BN], dtype=DPROF_2D.dtype.element_ty)
    for c0 in range(0, PW, BN):
        cols = c0 + tl.arange(0, BN)
        if (c0 + BN <= cov_lo) | (c0 >= cov_hi):
            tl.store(DPROF_2D + base + cols[None, :], zero, mask=(offs_m < T_PROF)[:, None] & (cols < PW)[None, :])
        elif (c0 < cov_lo) | (c0 + BN > cov_hi):
            uncov = (cols < cov_lo) | (cols >= cov_hi)
            tl.store(DPROF_2D + base + cols[None, :], zero, mask=(offs_m < T_PROF)[:, None] & (uncov & (cols < PW))[None, :])


@triton.jit
def _softmax_term_gated_kernel(
    GRAD, OUT, GATE, VALID, DO, DGATE, DELTA,
    T, gate_stride_t, H: tl.constexpr, D: tl.constexpr, R: tl.constexpr, HW_TANH: tl.constexpr,
):  # pragma: no cover
    """Fused gate_context backward + softmax delta term (supports strided GATE)."""
    rows = tl.program_id(0) * R + tl.arange(0, R)
    total_rows = T * H
    row_ok = rows < total_rows
    offsets = (rows.to(tl.int64) * D)[:, None] + tl.arange(0, D)[None, :]
    tok = rows // H
    h_idx = rows - tok * H
    gate_offsets = (tok.to(tl.int64) * gate_stride_t + h_idx.to(tl.int64) * D)[:, None] + tl.arange(0, D)[None, :]
    v = tl.load(VALID + tok, mask=row_ok, other=0) != 0
    v_f = tl.where(v, 1.0, 0.0)[:, None]
    grad = tl.load(GRAD + offsets, mask=row_ok[:, None], other=0.0).to(tl.float32) * v_f
    out = tl.load(OUT + offsets, mask=row_ok[:, None], other=0.0).to(tl.float32)
    gate = tl.load(GATE + gate_offsets, mask=row_ok[:, None], other=0.0).to(tl.float32)
    if HW_TANH:
        sig = 0.5 + 0.5 * tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f", [0.5 * gate], dtype=tl.float32, is_pure=True, pack=1)
    else:
        sig = 1.0 / (1.0 + tl.math.exp2(-1.4426950408889634 * gate))
    d_ctx = grad * sig
    d_gate = d_ctx * out * (1.0 - sig)
    tl.store(DELTA + rows, tl.sum(d_ctx * out, axis=1), mask=row_ok)
    tl.store(DO + offsets, d_ctx.to(DO.dtype.element_ty), mask=row_ok[:, None])
    tl.store(DGATE + offsets, d_gate.to(DGATE.dtype.element_ty), mask=row_ok[:, None])


@triton.jit
def _gate_from_cached_ctx_kernel(
    OUT, GATE, VALID, GATED,
    T, gate_stride_t, H: tl.constexpr, D: tl.constexpr, R: tl.constexpr, HW_TANH: tl.constexpr,
):  # pragma: no cover
    """Fast Triton gate_context for replay pass from cached BF16 context (supports strided GATE)."""
    rows = tl.program_id(0) * R + tl.arange(0, R)
    total_rows = T * H
    row_ok = rows < total_rows
    offsets = (rows.to(tl.int64) * D)[:, None] + tl.arange(0, D)[None, :]
    tok = rows // H
    h_idx = rows - tok * H
    gate_offsets = (tok.to(tl.int64) * gate_stride_t + h_idx.to(tl.int64) * D)[:, None] + tl.arange(0, D)[None, :]
    v = tl.load(VALID + tok, mask=row_ok, other=0) != 0
    out = tl.load(OUT + offsets, mask=row_ok[:, None], other=0.0).to(tl.float32)
    gate = tl.load(GATE + gate_offsets, mask=row_ok[:, None], other=0.0).to(tl.float32)
    if HW_TANH:
        sig = 0.5 + 0.5 * tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f", [0.5 * gate], dtype=tl.float32, is_pure=True, pack=1)
    else:
        sig = 1.0 / (1.0 + tl.math.exp2(-1.4426950408889634 * gate))
    gated = tl.where(v[:, None], out * sig, 0.0)
    tl.store(GATED + offsets, gated.to(GATED.dtype.element_ty), mask=row_ok[:, None])


@triton.jit
def _htma_fwd_kernel(
    Q, K, V, PROF_2D, SINK, LO, OUT, LSE,
    T, S, T_PROF, OFF, E, scale, SHIFT,
    H: tl.constexpr, KVH: tl.constexpr, D: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, PW: tl.constexpr,
    SPLIT_INTERIOR: tl.constexpr,
    IS_LOCAL: tl.constexpr,
    USE_TMA_OUT: tl.constexpr,
):  # pragma: no cover
    pid_m = tl.num_programs(0) - 1 - tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    kvh = h // (H // KVH)
    m0 = pid_m * BM

    q_desc = tl.make_tensor_descriptor(Q + (b.to(tl.int64) * T * H + h) * D, shape=[T, D], strides=[H * D, 1], block_shape=[BM, D])
    k_desc = tl.make_tensor_descriptor(K + (b.to(tl.int64) * S * KVH + kvh) * D, shape=[S, D], strides=[KVH * D, 1], block_shape=[BN, D])
    v_desc = tl.make_tensor_descriptor(V + (b.to(tl.int64) * S * KVH + kvh) * D, shape=[S, D], strides=[KVH * D, 1], block_shape=[BN, D])
    p_desc = tl.make_tensor_descriptor(PROF_2D + pid_bh.to(tl.int64) * T_PROF * PW, shape=[T_PROF, PW], strides=[PW, 1], block_shape=[BM, BN])
    if USE_TMA_OUT:
        out_desc = tl.make_tensor_descriptor(OUT + (b.to(tl.int64) * T * H + h) * D, shape=[T, D], strides=[H * D, 1], block_shape=[BM, D])

    q = q_desc.load([m0, 0])
    offs_m = m0 + tl.arange(0, BM)
    row_ok = offs_m < T
    row = (b * T + offs_m).to(tl.int64) * H + h
    lo = tl.load(LO + b * T + offs_m, mask=row_ok, other=2147483647)
    hi = offs_m + OFF
    ln2_inv = 1.4426950408889634
    scale_l2 = scale * ln2_inv
    m_i = tl.load(SINK + row, mask=row_ok, other=0.0) * ln2_inv
    l_i = tl.full([BM], 1.0, tl.float32)
    acc = tl.zeros([BM, D], tl.float32)

    kb_lo = tl.min(lo, axis=0) // BN
    q_last = tl.minimum(m0 + BM - 1, T - 1)
    kb_end = tl.minimum(q_last + OFF, S - 1) // BN + 1
    prof_col_base = SHIFT * 64 - m0

    if IS_LOCAL:
        kb_near = kb_lo
    else:
        kb_near = tl.minimum(tl.maximum(tl.maximum(m0 + OFF - (E - 1), 0) // BN, kb_lo), kb_end)
        for kb in range(kb_lo, kb_near):
            offs_n = kb * BN + tl.arange(0, BN)
            k = k_desc.load([kb * BN, 0])
            s = tl.dot(q, tl.trans(k)) * scale_l2
            allowed = (offs_n[None, :] >= lo[:, None]) & (offs_n[None, :] <= hi[:, None])
            s = tl.where(allowed, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v = v_desc.load([kb * BN, 0])
            acc = tl.dot(p.to(v.dtype), v, acc * alpha[:, None])
            m_i = m_new

    if SPLIT_INTERIOR:
        lo_max = tl.max(lo, axis=0)
        if IS_LOCAL:
            kb_int_lo = tl.maximum(kb_near, (lo_max + BN - 1) // BN)
        else:
            kb_int_lo = tl.maximum(kb_near, (tl.maximum(lo_max, (m0 + BM - 1 + OFF) - (E - 1)) + BN - 1) // BN)
        kb_int_hi = tl.minimum(kb_end, (m0 + OFF + 1) // BN)
        kb_int_lo = tl.minimum(kb_int_lo, kb_end)
        kb_int_hi = tl.maximum(kb_int_hi, kb_int_lo)
        for kb in range(kb_near, kb_int_lo):
            offs_n = kb * BN + tl.arange(0, BN)
            k = k_desc.load([kb * BN, 0])
            r = p_desc.load([m0, kb * BN + prof_col_base])
            allowed = (offs_n[None, :] >= lo[:, None]) & (offs_n[None, :] <= hi[:, None])
            if IS_LOCAL:
                s = tl.dot(q, tl.trans(k)) * scale_l2 + r.to(tl.float32) * ln2_inv
            else:
                in_rel = allowed & ((hi[:, None] - offs_n[None, :]) < E)
                s = tl.dot(q, tl.trans(k)) * scale_l2 + tl.where(in_rel, r.to(tl.float32) * ln2_inv, 0.0)
            s = tl.where(allowed, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v = v_desc.load([kb * BN, 0])
            acc = tl.dot(p.to(v.dtype), v, acc * alpha[:, None])
            m_i = m_new
        for kb in range(kb_int_lo, kb_int_hi):
            k = k_desc.load([kb * BN, 0])
            r = p_desc.load([m0, kb * BN + prof_col_base])
            s = tl.dot(q, tl.trans(k)) * scale_l2 + r.to(tl.float32) * ln2_inv
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v = v_desc.load([kb * BN, 0])
            acc = tl.dot(p.to(v.dtype), v, acc * alpha[:, None])
            m_i = m_new
        for kb in range(kb_int_hi, kb_end):
            offs_n = kb * BN + tl.arange(0, BN)
            k = k_desc.load([kb * BN, 0])
            r = p_desc.load([m0, kb * BN + prof_col_base])
            allowed = (offs_n[None, :] >= lo[:, None]) & (offs_n[None, :] <= hi[:, None])
            if IS_LOCAL:
                s = tl.dot(q, tl.trans(k)) * scale_l2 + r.to(tl.float32) * ln2_inv
            else:
                in_rel = allowed & ((hi[:, None] - offs_n[None, :]) < E)
                s = tl.dot(q, tl.trans(k)) * scale_l2 + tl.where(in_rel, r.to(tl.float32) * ln2_inv, 0.0)
            s = tl.where(allowed, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v = v_desc.load([kb * BN, 0])
            acc = tl.dot(p.to(v.dtype), v, acc * alpha[:, None])
            m_i = m_new
    else:
        for kb in range(kb_near, kb_end):
            offs_n = kb * BN + tl.arange(0, BN)
            k = k_desc.load([kb * BN, 0])
            r = p_desc.load([m0, kb * BN + prof_col_base])
            allowed = (offs_n[None, :] >= lo[:, None]) & (offs_n[None, :] <= hi[:, None])
            if IS_LOCAL:
                s = tl.dot(q, tl.trans(k)) * scale_l2 + r.to(tl.float32) * ln2_inv
            else:
                in_rel = allowed & ((hi[:, None] - offs_n[None, :]) < E)
                s = tl.dot(q, tl.trans(k)) * scale_l2 + tl.where(in_rel, r.to(tl.float32) * ln2_inv, 0.0)
            s = tl.where(allowed, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v = v_desc.load([kb * BN, 0])
            acc = tl.dot(p.to(v.dtype), v, acc * alpha[:, None])
            m_i = m_new

    out = acc / l_i[:, None]
    lse = (m_i + tl.math.log2(l_i)) * 0.6931471805599453
    if USE_TMA_OUT:
        out_desc.store([m0, 0], out.to(OUT.dtype.element_ty))
    else:
        offs_d = tl.arange(0, D)
        tl.store(OUT + (row * D)[:, None] + offs_d[None, :], out.to(OUT.dtype.element_ty), mask=row_ok[:, None])
    tl.store(LSE + row, lse, mask=row_ok)


@triton.jit
def _htma_fwd_gated_kernel(
    Q, K, V, PROF_2D, SINK, LO, GATE, VALID, OUT, GATED, LSE,
    T, S, T_PROF, OFF, E, scale, SHIFT,
    H: tl.constexpr, KVH: tl.constexpr, D: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, PW: tl.constexpr,
    SPLIT_INTERIOR: tl.constexpr,
    IS_LOCAL: tl.constexpr,
    HW_TANH: tl.constexpr,
):  # pragma: no cover
    """HTMA forward with BF16 TMA-stored OUT (halving attention_replay HBM) and fused gate_context GATED output."""
    pid_m = tl.num_programs(0) - 1 - tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    kvh = h // (H // KVH)
    m0 = pid_m * BM

    q_desc = tl.make_tensor_descriptor(Q + (b.to(tl.int64) * T * H + h) * D, shape=[T, D], strides=[H * D, 1], block_shape=[BM, D])
    k_desc = tl.make_tensor_descriptor(K + (b.to(tl.int64) * S * KVH + kvh) * D, shape=[S, D], strides=[KVH * D, 1], block_shape=[BN, D])
    v_desc = tl.make_tensor_descriptor(V + (b.to(tl.int64) * S * KVH + kvh) * D, shape=[S, D], strides=[KVH * D, 1], block_shape=[BN, D])
    p_desc = tl.make_tensor_descriptor(PROF_2D + pid_bh.to(tl.int64) * T_PROF * PW, shape=[T_PROF, PW], strides=[PW, 1], block_shape=[BM, BN])
    out_desc = tl.make_tensor_descriptor(OUT + (b.to(tl.int64) * T * H + h) * D, shape=[T, D], strides=[H * D, 1], block_shape=[BM, D])
    gate_desc = tl.make_tensor_descriptor(GATE + (b.to(tl.int64) * T * H + h) * D, shape=[T, D], strides=[H * D, 1], block_shape=[BM, D])
    gated_desc = tl.make_tensor_descriptor(GATED + (b.to(tl.int64) * T * H + h) * D, shape=[T, D], strides=[H * D, 1], block_shape=[BM, D])

    q = q_desc.load([m0, 0])
    offs_m = m0 + tl.arange(0, BM)
    row_ok = offs_m < T
    row = (b * T + offs_m).to(tl.int64) * H + h
    lo = tl.load(LO + b * T + offs_m, mask=row_ok, other=2147483647)
    hi = offs_m + OFF
    ln2_inv = 1.4426950408889634
    scale_l2 = scale * ln2_inv
    m_i = tl.load(SINK + row, mask=row_ok, other=0.0) * ln2_inv
    l_i = tl.full([BM], 1.0, tl.float32)
    acc = tl.zeros([BM, D], tl.float32)

    kb_lo = tl.min(lo, axis=0) // BN
    q_last = tl.minimum(m0 + BM - 1, T - 1)
    kb_end = tl.minimum(q_last + OFF, S - 1) // BN + 1
    prof_col_base = SHIFT * 64 - m0

    if IS_LOCAL:
        kb_near = kb_lo
    else:
        kb_near = tl.minimum(tl.maximum(tl.maximum(m0 + OFF - (E - 1), 0) // BN, kb_lo), kb_end)
        for kb in range(kb_lo, kb_near):
            offs_n = kb * BN + tl.arange(0, BN)
            k = k_desc.load([kb * BN, 0])
            s = tl.dot(q, tl.trans(k)) * scale_l2
            allowed = (offs_n[None, :] >= lo[:, None]) & (offs_n[None, :] <= hi[:, None])
            s = tl.where(allowed, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v = v_desc.load([kb * BN, 0])
            acc = tl.dot(p.to(v.dtype), v, acc * alpha[:, None])
            m_i = m_new

    if SPLIT_INTERIOR:
        lo_max = tl.max(lo, axis=0)
        if IS_LOCAL:
            kb_int_lo = tl.maximum(kb_near, (lo_max + BN - 1) // BN)
        else:
            kb_int_lo = tl.maximum(kb_near, (tl.maximum(lo_max, (m0 + BM - 1 + OFF) - (E - 1)) + BN - 1) // BN)
        kb_int_hi = tl.minimum(kb_end, (m0 + OFF + 1) // BN)
        kb_int_lo = tl.minimum(kb_int_lo, kb_end)
        kb_int_hi = tl.maximum(kb_int_hi, kb_int_lo)
        for kb in range(kb_near, kb_int_lo):
            offs_n = kb * BN + tl.arange(0, BN)
            k = k_desc.load([kb * BN, 0])
            r = p_desc.load([m0, kb * BN + prof_col_base])
            allowed = (offs_n[None, :] >= lo[:, None]) & (offs_n[None, :] <= hi[:, None])
            if IS_LOCAL:
                s = tl.dot(q, tl.trans(k)) * scale_l2 + r.to(tl.float32) * ln2_inv
            else:
                in_rel = allowed & ((hi[:, None] - offs_n[None, :]) < E)
                s = tl.dot(q, tl.trans(k)) * scale_l2 + tl.where(in_rel, r.to(tl.float32) * ln2_inv, 0.0)
            s = tl.where(allowed, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v = v_desc.load([kb * BN, 0])
            acc = tl.dot(p.to(v.dtype), v, acc * alpha[:, None])
            m_i = m_new
        for kb in range(kb_int_lo, kb_int_hi):
            k = k_desc.load([kb * BN, 0])
            r = p_desc.load([m0, kb * BN + prof_col_base])
            s = tl.dot(q, tl.trans(k)) * scale_l2 + r.to(tl.float32) * ln2_inv
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v = v_desc.load([kb * BN, 0])
            acc = tl.dot(p.to(v.dtype), v, acc * alpha[:, None])
            m_i = m_new
        for kb in range(kb_int_hi, kb_end):
            offs_n = kb * BN + tl.arange(0, BN)
            k = k_desc.load([kb * BN, 0])
            r = p_desc.load([m0, kb * BN + prof_col_base])
            allowed = (offs_n[None, :] >= lo[:, None]) & (offs_n[None, :] <= hi[:, None])
            if IS_LOCAL:
                s = tl.dot(q, tl.trans(k)) * scale_l2 + r.to(tl.float32) * ln2_inv
            else:
                in_rel = allowed & ((hi[:, None] - offs_n[None, :]) < E)
                s = tl.dot(q, tl.trans(k)) * scale_l2 + tl.where(in_rel, r.to(tl.float32) * ln2_inv, 0.0)
            s = tl.where(allowed, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v = v_desc.load([kb * BN, 0])
            acc = tl.dot(p.to(v.dtype), v, acc * alpha[:, None])
            m_i = m_new
    else:
        for kb in range(kb_near, kb_end):
            offs_n = kb * BN + tl.arange(0, BN)
            k = k_desc.load([kb * BN, 0])
            r = p_desc.load([m0, kb * BN + prof_col_base])
            allowed = (offs_n[None, :] >= lo[:, None]) & (offs_n[None, :] <= hi[:, None])
            if IS_LOCAL:
                s = tl.dot(q, tl.trans(k)) * scale_l2 + r.to(tl.float32) * ln2_inv
            else:
                in_rel = allowed & ((hi[:, None] - offs_n[None, :]) < E)
                s = tl.dot(q, tl.trans(k)) * scale_l2 + tl.where(in_rel, r.to(tl.float32) * ln2_inv, 0.0)
            s = tl.where(allowed, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v = v_desc.load([kb * BN, 0])
            acc = tl.dot(p.to(v.dtype), v, acc * alpha[:, None])
            m_i = m_new

    out = acc / l_i[:, None]
    lse = (m_i + tl.math.log2(l_i)) * 0.6931471805599453
    out_desc.store([m0, 0], out.to(OUT.dtype.element_ty))
    g_tile = gate_desc.load([m0, 0]).to(tl.float32)
    if HW_TANH:
        sig = 0.5 + 0.5 * tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f", [0.5 * g_tile], dtype=tl.float32, is_pure=True, pack=1)
    else:
        sig = 1.0 / (1.0 + tl.math.exp2(-1.4426950408889634 * g_tile))
    val = tl.load(VALID + b * T + offs_m, mask=row_ok, other=0) != 0
    gated = tl.where(val[:, None], out * sig, 0.0)
    gated_desc.store([m0, 0], gated.to(GATED.dtype.element_ty))
    tl.store(LSE + row, lse, mask=row_ok)


@triton.jit
def _htma_bwd_q_kernel(
    Q, K, V, PROF_2D, DPROF_2D, LO, LSE, DO, DELTA, DQ,
    T, S, T_PROF, OFF, E, scale, SHIFT,
    H: tl.constexpr, KVH: tl.constexpr, D: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, PW: tl.constexpr,
    IS_LOCAL: tl.constexpr,
):  # pragma: no cover
    pid_m = tl.num_programs(0) - 1 - tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    kvh = h // (H // KVH)
    m0 = pid_m * BM

    q_desc = tl.make_tensor_descriptor(Q + (b.to(tl.int64) * T * H + h) * D, shape=[T, D], strides=[H * D, 1], block_shape=[BM, D])
    do_desc = tl.make_tensor_descriptor(DO + (b.to(tl.int64) * T * H + h) * D, shape=[T, D], strides=[H * D, 1], block_shape=[BM, D])
    k_desc = tl.make_tensor_descriptor(K + (b.to(tl.int64) * S * KVH + kvh) * D, shape=[S, D], strides=[KVH * D, 1], block_shape=[BN, D])
    v_desc = tl.make_tensor_descriptor(V + (b.to(tl.int64) * S * KVH + kvh) * D, shape=[S, D], strides=[KVH * D, 1], block_shape=[BN, D])
    p_desc = tl.make_tensor_descriptor(PROF_2D + pid_bh.to(tl.int64) * T_PROF * PW, shape=[T_PROF, PW], strides=[PW, 1], block_shape=[BM, BN])
    dp_desc = tl.make_tensor_descriptor(DPROF_2D + pid_bh.to(tl.int64) * T_PROF * PW, shape=[T_PROF, PW], strides=[PW, 1], block_shape=[BM, BN])

    q = q_desc.load([m0, 0])
    do = do_desc.load([m0, 0])
    offs_m = m0 + tl.arange(0, BM)
    row_ok = offs_m < T
    row = (b * T + offs_m).to(tl.int64) * H + h
    lo = tl.load(LO + b * T + offs_m, mask=row_ok, other=2147483647)
    ln2_inv = 1.4426950408889634
    scale_l2 = scale * ln2_inv
    lse = tl.load(LSE + row, mask=row_ok, other=0.0) * ln2_inv
    delta = tl.load(DELTA + row, mask=row_ok, other=0.0)
    hi = offs_m + OFF
    block_start = (m0 // 128) * 128
    prof_col_base = SHIFT * 64 - block_start

    lo_min = tl.min(lo, axis=0)
    lo_max = tl.max(lo, axis=0)
    kb_lo = lo_min // BN
    q_last = tl.minimum(m0 + BM - 1, T - 1)
    kb_end = tl.minimum(q_last + OFF, S - 1) // BN + 1
    dq = tl.zeros([BM, D], tl.float32)

    if IS_LOCAL:
        kb_near = kb_lo
        kb_int_lo = tl.maximum(kb_near, (lo_max + BN - 1) // BN)
    else:
        kb_near = tl.minimum(tl.maximum(tl.maximum(m0 + OFF - (E - 1), 0) // BN, kb_lo), kb_end)
        kb_int_lo = tl.maximum(kb_near, (tl.maximum(lo_max, (m0 + BM - 1 + OFF) - (E - 1)) + BN - 1) // BN)
        for kb in range(kb_lo, kb_near):
            offs_n = kb * BN + tl.arange(0, BN)
            k = k_desc.load([kb * BN, 0])
            v = v_desc.load([kb * BN, 0])
            s = tl.dot(q, tl.trans(k)) * scale_l2
            allowed = (offs_n[None, :] >= lo[:, None]) & (offs_n[None, :] <= hi[:, None])
            p = tl.where(allowed, tl.math.exp2(s - lse[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta[:, None])
            dq = tl.dot(ds.to(k.dtype), k, dq)

    kb_int_hi = tl.minimum(kb_end, (m0 + OFF + 1) // BN)
    kb_int_lo = tl.minimum(kb_int_lo, kb_end)
    kb_int_hi = tl.maximum(kb_int_hi, kb_int_lo)

    for kb in range(kb_near, kb_int_lo):
        offs_n = kb * BN + tl.arange(0, BN)
        k = k_desc.load([kb * BN, 0])
        v = v_desc.load([kb * BN, 0])
        r = p_desc.load([m0, kb * BN + prof_col_base])
        allowed = (offs_n[None, :] >= lo[:, None]) & (offs_n[None, :] <= hi[:, None])
        if IS_LOCAL:
            s = tl.dot(q, tl.trans(k)) * scale_l2 + r.to(tl.float32) * ln2_inv
        else:
            in_rel = allowed & ((hi[:, None] - offs_n[None, :]) < E)
            s = tl.dot(q, tl.trans(k)) * scale_l2 + tl.where(in_rel, r.to(tl.float32) * ln2_inv, 0.0)
        p = tl.where(allowed, tl.math.exp2(s - lse[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq = tl.dot(ds.to(k.dtype), k, dq)
        if IS_LOCAL:
            dp_desc.store([m0, kb * BN + prof_col_base], ds.to(DPROF_2D.dtype.element_ty))
        else:
            dp_desc.store([m0, kb * BN + prof_col_base], tl.where(in_rel, ds, 0.0).to(DPROF_2D.dtype.element_ty))

    for kb in range(kb_int_lo, kb_int_hi):
        k = k_desc.load([kb * BN, 0])
        v = v_desc.load([kb * BN, 0])
        r = p_desc.load([m0, kb * BN + prof_col_base])
        s = tl.dot(q, tl.trans(k)) * scale_l2 + r.to(tl.float32) * ln2_inv
        p = tl.math.exp2(s - lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq = tl.dot(ds.to(k.dtype), k, dq)
        dp_desc.store([m0, kb * BN + prof_col_base], ds.to(DPROF_2D.dtype.element_ty))

    for kb in range(kb_int_hi, kb_end):
        offs_n = kb * BN + tl.arange(0, BN)
        k = k_desc.load([kb * BN, 0])
        v = v_desc.load([kb * BN, 0])
        r = p_desc.load([m0, kb * BN + prof_col_base])
        allowed = (offs_n[None, :] >= lo[:, None]) & (offs_n[None, :] <= hi[:, None])
        if IS_LOCAL:
            s = tl.dot(q, tl.trans(k)) * scale_l2 + r.to(tl.float32) * ln2_inv
        else:
            in_rel = allowed & ((hi[:, None] - offs_n[None, :]) < E)
            s = tl.dot(q, tl.trans(k)) * scale_l2 + tl.where(in_rel, r.to(tl.float32) * ln2_inv, 0.0)
        p = tl.where(allowed, tl.math.exp2(s - lse[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq = tl.dot(ds.to(k.dtype), k, dq)
        if IS_LOCAL:
            dp_desc.store([m0, kb * BN + prof_col_base], ds.to(DPROF_2D.dtype.element_ty))
        else:
            dp_desc.store([m0, kb * BN + prof_col_base], tl.where(in_rel, ds, 0.0).to(DPROF_2D.dtype.element_ty))

    offs_d = tl.arange(0, D)
    tl.store(DQ + (row * D)[:, None] + offs_d[None, :], dq * scale, mask=row_ok[:, None])


@triton.jit
def _htma_bwd_k_kernel(
    Q, K, V, PROF_2D, LO, LAST, LSE, DO, DELTA, DK, DV,
    T, S, T_PROF, OFF, E, scale, SHIFT,
    H: tl.constexpr, KVH: tl.constexpr, D: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, PW: tl.constexpr,
    IS_LOCAL: tl.constexpr,
):  # pragma: no cover
    pid_n = tl.program_id(0)
    pid_bk = tl.program_id(1)
    b = pid_bk // KVH
    kvh = pid_bk % KVH

    k_desc = tl.make_tensor_descriptor(K + (b.to(tl.int64) * S * KVH + kvh) * D, shape=[S, D], strides=[KVH * D, 1], block_shape=[BN, D])
    v_desc = tl.make_tensor_descriptor(V + (b.to(tl.int64) * S * KVH + kvh) * D, shape=[S, D], strides=[KVH * D, 1], block_shape=[BN, D])
    k = k_desc.load([pid_n * BN, 0])
    v = v_desc.load([pid_n * BN, 0])

    offs_n = pid_n * BN + tl.arange(0, BN)
    col_ok = offs_n < S
    last = tl.load(LAST + b * S + offs_n, mask=col_ok, other=-1)
    last_min = tl.min(last, axis=0)
    last_max = tl.max(last, axis=0)
    qb_lo = tl.maximum(pid_n * BN - OFF, 0) // BM
    qb_end = (tl.minimum(last_max, T - 1) + BM) // BM
    if IS_LOCAL:
        qb_far = qb_end
    else:
        qb_far = tl.maximum(pid_n * BN + BN - 1 + E - OFF + BM - 1, 0) // BM
        qb_far = tl.minimum(tl.maximum(qb_far, qb_lo), qb_end)

    qb_int_lo = tl.maximum(qb_lo, (pid_n * BN + BN - 1 - OFF + BM - 1) // BM)
    m_hi_lim = tl.minimum(last_min, tl.minimum(T - 1, pid_n * BN + E - 1 - OFF))
    qb_int_hi = tl.minimum(qb_far, (m_hi_lim + 1) // BM)
    qb_int_lo = tl.minimum(qb_int_lo, qb_far)
    qb_int_hi = tl.maximum(qb_int_hi, qb_int_lo)

    ln2_inv = 1.4426950408889634
    scale_l2 = scale * ln2_inv
    dk = tl.zeros([BN, D], tl.float32)
    dv = tl.zeros([BN, D], tl.float32)

    for g in range(H // KVH):
        h = kvh * (H // KVH) + g
        pid_bh = b * H + h
        q_desc = tl.make_tensor_descriptor(Q + (b.to(tl.int64) * T * H + h) * D, shape=[T, D], strides=[H * D, 1], block_shape=[BM, D])
        do_desc = tl.make_tensor_descriptor(DO + (b.to(tl.int64) * T * H + h) * D, shape=[T, D], strides=[H * D, 1], block_shape=[BM, D])
        p_desc = tl.make_tensor_descriptor(PROF_2D + pid_bh.to(tl.int64) * T_PROF * PW, shape=[T_PROF, PW], strides=[PW, 1], block_shape=[BM, BN])
        for qb in range(qb_lo, qb_int_lo):
            m0 = qb * BM
            offs_m = m0 + tl.arange(0, BM)
            row_ok = offs_m < T
            row = (b * T + offs_m).to(tl.int64) * H + h
            q = q_desc.load([m0, 0])
            do = do_desc.load([m0, 0])
            lo = tl.load(LO + b * T + offs_m, mask=row_ok, other=2147483647)
            lse = tl.load(LSE + row, mask=row_ok, other=0.0) * ln2_inv
            delta = tl.load(DELTA + row, mask=row_ok, other=0.0)
            hi = offs_m + OFF
            allowed = (offs_n[None, :] >= lo[:, None]) & (offs_n[None, :] <= hi[:, None])
            block_start = (m0 // 128) * 128
            r = p_desc.load([m0, pid_n * BN - block_start + SHIFT * 64])
            if IS_LOCAL:
                s = tl.dot(q, tl.trans(k)) * scale_l2 + r.to(tl.float32) * ln2_inv
            else:
                in_rel = allowed & ((hi[:, None] - offs_n[None, :]) < E)
                s = tl.dot(q, tl.trans(k)) * scale_l2 + tl.where(in_rel, r.to(tl.float32) * ln2_inv, 0.0)
            p = tl.where(allowed, tl.math.exp2(s - lse[:, None]), 0.0)
            dv = tl.dot(tl.trans(p).to(do.dtype), do, dv)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta[:, None])
            dk = tl.dot(tl.trans(ds).to(q.dtype), q, dk)
        for qb in range(qb_int_lo, qb_int_hi):
            m0 = qb * BM
            offs_m = m0 + tl.arange(0, BM)
            row = (b * T + offs_m).to(tl.int64) * H + h
            q = q_desc.load([m0, 0])
            do = do_desc.load([m0, 0])
            lse = tl.load(LSE + row) * ln2_inv
            delta = tl.load(DELTA + row)
            block_start = (m0 // 128) * 128
            r = p_desc.load([m0, pid_n * BN - block_start + SHIFT * 64])
            s = tl.dot(q, tl.trans(k)) * scale_l2 + r.to(tl.float32) * ln2_inv
            p = tl.math.exp2(s - lse[:, None])
            dv = tl.dot(tl.trans(p).to(do.dtype), do, dv)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta[:, None])
            dk = tl.dot(tl.trans(ds).to(q.dtype), q, dk)
        for qb in range(qb_int_hi, qb_far):
            m0 = qb * BM
            offs_m = m0 + tl.arange(0, BM)
            row_ok = offs_m < T
            row = (b * T + offs_m).to(tl.int64) * H + h
            q = q_desc.load([m0, 0])
            do = do_desc.load([m0, 0])
            lo = tl.load(LO + b * T + offs_m, mask=row_ok, other=2147483647)
            lse = tl.load(LSE + row, mask=row_ok, other=0.0) * ln2_inv
            delta = tl.load(DELTA + row, mask=row_ok, other=0.0)
            hi = offs_m + OFF
            allowed = (offs_n[None, :] >= lo[:, None]) & (offs_n[None, :] <= hi[:, None])
            block_start = (m0 // 128) * 128
            r = p_desc.load([m0, pid_n * BN - block_start + SHIFT * 64])
            if IS_LOCAL:
                s = tl.dot(q, tl.trans(k)) * scale_l2 + r.to(tl.float32) * ln2_inv
            else:
                in_rel = allowed & ((hi[:, None] - offs_n[None, :]) < E)
                s = tl.dot(q, tl.trans(k)) * scale_l2 + tl.where(in_rel, r.to(tl.float32) * ln2_inv, 0.0)
            p = tl.where(allowed, tl.math.exp2(s - lse[:, None]), 0.0)
            dv = tl.dot(tl.trans(p).to(do.dtype), do, dv)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta[:, None])
            dk = tl.dot(tl.trans(ds).to(q.dtype), q, dk)
        if not IS_LOCAL:
            for qb in range(qb_far, qb_end):
                m0 = qb * BM
                offs_m = m0 + tl.arange(0, BM)
                row_ok = offs_m < T
                row = (b * T + offs_m).to(tl.int64) * H + h
                q = q_desc.load([m0, 0])
                do = do_desc.load([m0, 0])
                lo = tl.load(LO + b * T + offs_m, mask=row_ok, other=2147483647)
                lse = tl.load(LSE + row, mask=row_ok, other=0.0) * ln2_inv
                delta = tl.load(DELTA + row, mask=row_ok, other=0.0)
                hi = offs_m + OFF
                s = tl.dot(q, tl.trans(k)) * scale_l2
                allowed = (offs_n[None, :] >= lo[:, None]) & (offs_n[None, :] <= hi[:, None])
                p = tl.where(allowed, tl.math.exp2(s - lse[:, None]), 0.0)
                dv = tl.dot(tl.trans(p).to(do.dtype), do, dv)
                dp = tl.dot(do, tl.trans(v))
                ds = p * (dp - delta[:, None])
                dk = tl.dot(tl.trans(ds).to(q.dtype), q, dk)
    col = ((b * S + offs_n).to(tl.int64) * KVH + kvh) * D
    offs_d = tl.arange(0, D)
    tl.store(DK + col[:, None] + offs_d[None, :], dk * scale, mask=col_ok[:, None])
    tl.store(DV + col[:, None] + offs_d[None, :], dv, mask=col_ok[:, None])


class _HTMARelativeAttention(torch.autograd.Function):
    """SM90/SM100 Zero-Transpose TMA relative attention with attention_replay support."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        prof_2d: torch.Tensor,
        sink: torch.Tensor,
        first: torch.Tensor,
        last: torch.Tensor,
        query_offset: int,
        scale: float,
        extent: int,
        shift: int,
        is_local: bool,
    ) -> torch.Tensor:
        bound = attention_replay.current()
        kept = bound[0].take() if bound is not None and bound[1] == "replay" else None
        if kept is not None and hasattr(kept[0], "restore"):
            from .async_offload import attn_prefetch_ahead

            kept = (kept[0].restore(), kept[1])
            attn_prefetch_ahead(int(os.environ.get("INKLING2_ATTN_REPLAY_PREFETCH", "2") or "2"))
        if kept is not None:
            out, lse = kept
            ctx.save_for_backward(q, k, v, prof_2d, sink, first, last, out, lse)
            ctx.query_offset = query_offset
            ctx.scale = scale
            ctx.layout = (extent, shift, is_local)
            return out
        _ensure_tma_allocator()
        batch, sequence, heads, width = q.shape
        keys, kv_heads = k.shape[1], k.shape[2]
        out = torch.empty(batch, sequence, heads, width, device=q.device, dtype=torch.float32)
        lse = torch.empty(batch, sequence, heads, device=q.device, dtype=torch.float32)
        _htma_fwd_kernel[(triton.cdiv(sequence, 128), batch * heads)](
            q, k, v, prof_2d, sink, first, out, lse,
            sequence, keys, prof_2d.shape[1], query_offset, extent, scale, shift,
            H=heads, KVH=kv_heads, D=width, BM=128, BN=64, PW=prof_2d.shape[2],
            SPLIT_INTERIOR=(is_local or extent >= 2048),
            IS_LOCAL=is_local,
            USE_TMA_OUT=False,
            num_warps=4, num_stages=2,
        )
        if bound is not None and bound[1] == "record":
            bound[0].record((out.detach(), lse))
        ctx.save_for_backward(q, k, v, prof_2d, sink, first, last, out, lse)
        ctx.query_offset = query_offset
        ctx.scale = scale
        ctx.layout = (extent, shift, is_local)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: torch.autograd.function.FunctionCtx, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        _ensure_tma_allocator()
        q, k, v, prof_2d, sink, first, last, out, lse = ctx.saved_tensors
        batch, sequence, heads, width = q.shape
        keys, kv_heads = k.shape[1], k.shape[2]
        extent, shift, is_local = ctx.layout
        delta = torch.empty_like(lse)
        do = torch.empty_like(q)
        _softmax_term_kernel[(triton.cdiv(lse.numel(), _TERM_ROWS),)](
            grad_out.contiguous(), out, do, delta, lse.numel(), D=width, R=_TERM_ROWS
        )
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        dprof_2d = torch.empty_like(prof_2d)
        from .gluon_attention import can_use_gluon_sm100_attention, launch_gluon_sm100_bwd

        if can_use_gluon_sm100_attention(q, k, prof_2d, ctx.query_offset):
            _htma_clear_uncovered_kernel[(triton.cdiv(prof_2d.shape[1], 128), batch * heads)](
                dprof_2d, first, sequence, keys, prof_2d.shape[1], ctx.query_offset, extent, shift,
                H=heads, BM=128, BN=128, PW=prof_2d.shape[2],
            )
            launch_gluon_sm100_bwd(
                q, k, v, prof_2d, dprof_2d, first, last, lse, do, delta, dq, dk, dv,
                query_offset=ctx.query_offset, extent=extent, scale=ctx.scale, shift=shift, is_local=is_local,
            )
        else:
            bm_q, bn_q, w_q, s_q = 64, 32, 4, 3
            _htma_clear_uncovered_kernel[(triton.cdiv(prof_2d.shape[1], bm_q), batch * heads)](
                dprof_2d, first, sequence, keys, prof_2d.shape[1], ctx.query_offset, extent, shift,
                H=heads, BM=bm_q, BN=bn_q, PW=prof_2d.shape[2],
            )
            _htma_bwd_q_kernel[(triton.cdiv(sequence, bm_q), batch * heads)](
                q, k, v, prof_2d, dprof_2d, first, lse, do, delta, dq,
                sequence, keys, prof_2d.shape[1], ctx.query_offset, extent, ctx.scale, shift,
                H=heads, KVH=kv_heads, D=width, BM=bm_q, BN=bn_q, PW=prof_2d.shape[2],
                IS_LOCAL=is_local,
                num_warps=w_q, num_stages=s_q,
            )
            _htma_bwd_k_kernel[(triton.cdiv(keys, 128), batch * kv_heads)](
                q, k, v, prof_2d, first, last, lse, do, delta, dk, dv,
                sequence, keys, prof_2d.shape[1], ctx.query_offset, extent, ctx.scale, shift,
                H=heads, KVH=kv_heads, D=width, BM=64, BN=128, PW=prof_2d.shape[2],
                IS_LOCAL=is_local,
                num_warps=8, num_stages=2,
            )
        dsink = -torch.exp(sink - lse) * delta
        return dq, dk, dv, dprof_2d, dsink, None, None, None, None, None, None, None


class _HTMARelativeAttentionGated(torch.autograd.Function):
    """SM90/SM100 TMA relative attention fused with gate_context + transient prof_2d (Strike #6A) + fused prof_b (Strike #10)."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        relative: torch.Tensor,
        table: torch.Tensor,
        sink: torch.Tensor,
        gate: torch.Tensor,
        valid: torch.Tensor,
        first: torch.Tensor,
        last: torch.Tensor,
        query_offset: int,
        scale: float,
        extent: int,
        is_local: bool,
    ) -> torch.Tensor:
        bound = attention_replay.current()
        kept = bound[0].take() if bound is not None and bound[1] == "replay" else None
        if kept is not None and hasattr(kept[0], "restore"):
            from .async_offload import attn_prefetch_ahead

            kept = (kept[0].restore(), kept[1])
            attn_prefetch_ahead(int(os.environ.get("INKLING2_ATTN_REPLAY_PREFETCH", "2") or "2"))
        batch, sequence, heads, width = q.shape
        # Zero-copy strided gate view when gate is a contiguous-inner slice (e.g. from fused qkvr/qrg projection).
        if (
            gate.ndim == 3
            and gate.stride(-1) == 1
            and gate.stride(0) == sequence * gate.stride(1)
            and (gate.stride(1) * gate.element_size()) % 16 == 0
            and (gate.data_ptr() % 16) == 0
        ):
            gate_4d = gate.view(batch, sequence, heads, width)
        else:
            gate_4d = gate.contiguous().view_as(q)
        gate_stride_t = gate_4d.stride(1)
        valid_c = valid if valid.is_contiguous() else valid.contiguous()
        hw_tanh = torch.cuda.get_device_capability(q.device)[0] >= 9
        if kept is not None:
            out_bf16, lse = kept
            gated_4d = torch.empty_like(q)
            _gate_from_cached_ctx_kernel[(triton.cdiv(batch * sequence * heads, _TERM_ROWS),)](
                out_bf16, gate_4d, valid_c, gated_4d,
                batch * sequence, gate_stride_t, H=heads, D=width, R=_TERM_ROWS, HW_TANH=hw_tanh,
            )
            # Strike #6A: save only compact (relative, table) (~48 MiB) instead of 4.03 GiB prof_2d!
            ctx.save_for_backward(q, k, v, relative, table, sink, gate_4d, valid_c, first, last, out_bf16, lse)
            ctx.query_offset = query_offset
            ctx.scale = scale
            ctx.layout = (extent, is_local)
            return gated_4d.flatten(2)
        _ensure_tma_allocator()
        keys, kv_heads = k.shape[1], k.shape[2]
        out_bf16 = torch.empty(batch, sequence, heads, width, device=q.device, dtype=q.dtype)
        gated_4d = torch.empty(batch, sequence, heads, width, device=q.device, dtype=q.dtype)
        lse = torch.empty(batch, sequence, heads, device=q.device, dtype=torch.float32)
        with torch.no_grad():
            prof_2d, shift = _aligned_profiles_tma_raw(relative, table, query_offset)
        from .gluon_attention import can_use_gluon_sm100_attention, launch_gluon_sm100_fwd

        if can_use_gluon_sm100_attention(q, k, prof_2d, query_offset):
            launch_gluon_sm100_fwd(
                q, k, v, prof_2d, sink, first, out_bf16, lse,
                gate_4d=gate_4d, valid=valid_c, gated_4d=gated_4d,
                query_offset=query_offset, extent=extent, scale=scale, shift=shift, is_local=is_local,
            )
        else:
            gate_c = gate_4d if gate_4d.is_contiguous() else gate_4d.contiguous()
            _htma_fwd_gated_kernel[(triton.cdiv(sequence, 128), batch * heads)](
                q, k, v, prof_2d, sink, first, gate_c, valid_c, out_bf16, gated_4d, lse,
                sequence, keys, prof_2d.shape[1], query_offset, extent, scale, shift,
                H=heads, KVH=kv_heads, D=width, BM=128, BN=64, PW=prof_2d.shape[2],
                SPLIT_INTERIOR=(is_local or extent >= 2048),
                IS_LOCAL=is_local,
                HW_TANH=hw_tanh,
                num_warps=4, num_stages=2,
            )
        del prof_2d
        if bound is not None and bound[1] == "record":
            _attn_skip = int(os.environ.get("INKLING2_ATTN_REPLAY_SKIP_FIRST", "0") or "0")
            _attn_off = int(os.environ.get("INKLING2_ATTN_REPLAY_OFFLOAD_FIRST", "0") or "0")
            if _attn_skip > 0 or _attn_off > 0:
                global _ATTN_REPLAY_FWD_IDX
                _idx = _ATTN_REPLAY_FWD_IDX
                _ATTN_REPLAY_FWD_IDX += 1
                if _idx < _attn_skip:
                    bound[0].record(None)  # type: ignore[arg-type]
                elif _attn_off > 0 and _idx < _attn_off:
                    from .async_offload import OffloadedTensorHandle, attn_register_offload

                    _h = OffloadedTensorHandle(out_bf16.detach())
                    attn_register_offload(_h, lse)
                    bound[0].record((_h, lse))
                else:
                    bound[0].record((out_bf16.detach(), lse))
            else:
                bound[0].record((out_bf16.detach(), lse))
        ctx.save_for_backward(q, k, v, relative, table, sink, gate_4d, valid_c, first, last, out_bf16, lse)
        ctx.query_offset = query_offset
        ctx.scale = scale
        ctx.layout = (extent, is_local)
        return gated_4d.flatten(2)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: torch.autograd.function.FunctionCtx, grad_gated: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        _ensure_tma_allocator()
        q, k, v, relative, table, sink, gate_4d, valid_c, first, last, out_bf16, lse = ctx.saved_tensors
        batch, sequence, heads, width = q.shape
        keys, kv_heads = k.shape[1], k.shape[2]
        extent, is_local = ctx.layout
        # Strike #6A: rebuild transient prof_2d and reuse (a, shifted, meta) directly in Strike #10 prof_b!
        prof_2d, shift, a, shifted, meta = _aligned_profiles_tma_raw(
            relative, table, ctx.query_offset, return_parts=True
        )
        delta = torch.empty_like(lse)
        do = torch.empty_like(q)
        dgate = torch.empty_like(q)
        hw_tanh = torch.cuda.get_device_capability(q.device)[0] >= 9
        _softmax_term_gated_kernel[(triton.cdiv(lse.numel(), _TERM_ROWS),)](
            grad_gated if grad_gated.is_contiguous() else grad_gated.contiguous(),
            out_bf16, gate_4d, valid_c, do, dgate, delta,
            batch * sequence, gate_4d.stride(1), H=heads, D=width, R=_TERM_ROWS, HW_TANH=hw_tanh,
        )
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        dprof_2d = torch.empty_like(prof_2d)
        from .gluon_attention import can_use_gluon_sm100_attention, launch_gluon_sm100_bwd

        if can_use_gluon_sm100_attention(q, k, prof_2d, ctx.query_offset):
            _htma_clear_uncovered_kernel[(triton.cdiv(prof_2d.shape[1], 128), batch * heads)](
                dprof_2d, first, sequence, keys, prof_2d.shape[1], ctx.query_offset, extent, shift,
                H=heads, BM=128, BN=128, PW=prof_2d.shape[2],
            )
            launch_gluon_sm100_bwd(
                q, k, v, prof_2d, dprof_2d, first, last, lse, do, delta, dq, dk, dv,
                query_offset=ctx.query_offset, extent=extent, scale=ctx.scale, shift=shift, is_local=is_local,
            )
        else:
            bm_q, bn_q, w_q, s_q = 64, 32, 4, 3
            _htma_clear_uncovered_kernel[(triton.cdiv(prof_2d.shape[1], bm_q), batch * heads)](
                dprof_2d, first, sequence, keys, prof_2d.shape[1], ctx.query_offset, extent, shift,
                H=heads, BM=bm_q, BN=bn_q, PW=prof_2d.shape[2],
            )
            _htma_bwd_q_kernel[(triton.cdiv(sequence, bm_q), batch * heads)](
                q, k, v, prof_2d, dprof_2d, first, lse, do, delta, dq,
                sequence, keys, prof_2d.shape[1], ctx.query_offset, extent, ctx.scale, shift,
                H=heads, KVH=kv_heads, D=width, BM=bm_q, BN=bn_q, PW=prof_2d.shape[2],
                IS_LOCAL=is_local,
                num_warps=w_q, num_stages=s_q,
            )
            _htma_bwd_k_kernel[(triton.cdiv(keys, 128), batch * kv_heads)](
                q, k, v, prof_2d, first, last, lse, do, delta, dk, dv,
                sequence, keys, prof_2d.shape[1], ctx.query_offset, extent, ctx.scale, shift,
                H=heads, KVH=kv_heads, D=width, BM=64, BN=128, PW=prof_2d.shape[2],
                IS_LOCAL=is_local,
                num_warps=8, num_stages=2,
            )
        del prof_2d
        d_rel, d_table = _aligned_profiles_tma_bwd_raw(
            dprof_2d,
            relative,
            table,
            ctx.query_offset,
            parts=(a, shifted, meta),
            need_rel=ctx.needs_input_grad[3],
            need_tab=ctx.needs_input_grad[4],
        )
        del dprof_2d
        dsink = -torch.exp(sink - lse) * delta
        return dq, dk, dv, d_rel, d_table, dsink, dgate.flatten(2), None, None, None, None, None, None, None


def relative_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    relative: torch.Tensor,
    table: torch.Tensor,
    sink: torch.Tensor,
    valid: torch.Tensor,
    positions: torch.Tensor,
    key_valid: torch.Tensor,
    key_positions: torch.Tensor,
    query_offset: int,
    window: int | None,
) -> torch.Tensor:
    """Attend to the keys of each query's document, with relative logits and a zero-valued sink."""
    if not HAVE_TRITON:
        raise ImportError("The Triton attention kernel requires the triton package")
    width = q.shape[-1]
    width_pad = max(16, 1 << (width - 1).bit_length()) - width
    if width_pad:
        q, k, v = F.pad(q, (0, width_pad)), F.pad(k, (0, width_pad)), F.pad(v, (0, width_pad))
    first, last = _layout_ranges(valid, positions, key_valid, key_positions, query_offset, window)
    extent = table.shape[-1]
    is_local = window is not None and window <= extent
    use_htma = (
        hasattr(tl, "make_tensor_descriptor")
        and q.dtype in (torch.bfloat16, torch.float16)
        and q.shape[-1] >= 64
        and q.shape[-1] % 16 == 0
        and torch.cuda.get_device_capability(q.device)[0] >= 9
    )
    if use_htma:
        prof_2d, shift = _aligned_profiles_tma(relative, table, query_offset)
        out = _HTMARelativeAttention.apply(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            prof_2d,
            sink.float().contiguous(),
            first,
            last,
            query_offset,
            width**-0.5,
            extent,
            shift,
            is_local,
        )
    else:
        profiles, shift = _aligned_profiles(relative, table, query_offset)
        out = _RelativeAttention.apply(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            profiles,
            sink.float().contiguous(),
            first,
            last,
            query_offset,
            width**-0.5,
            extent,
            shift,
        )
    return out[..., :width] if width_pad else out


def relative_attention_gated(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    relative: torch.Tensor,
    table: torch.Tensor,
    sink: torch.Tensor,
    gate: torch.Tensor,
    valid: torch.Tensor,
    positions: torch.Tensor,
    key_valid: torch.Tensor,
    key_positions: torch.Tensor,
    query_offset: int,
    window: int | None,
) -> torch.Tensor | None:
    """Fused SM90/SM100 TMA relative attention + gate_context returning BF16 [B, T, H*D], or None if unsupported."""
    if not HAVE_TRITON:
        return None
    width = q.shape[-1]
    width_pad = max(16, 1 << (width - 1).bit_length()) - width
    if (
        width_pad != 0
        or not hasattr(tl, "make_tensor_descriptor")
        or q.dtype not in (torch.bfloat16, torch.float16)
        or width < 64
        or width % 16 != 0
        or torch.cuda.get_device_capability(q.device)[0] < 9
    ):
        return None
    first, last = _layout_ranges(valid, positions, key_valid, key_positions, query_offset, window)
    extent = table.shape[-1]
    is_local = window is not None and window <= extent
    return _HTMARelativeAttentionGated.apply(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        relative,
        table,
        sink.float().contiguous(),
        gate,
        valid,
        first,
        last,
        query_offset,
        width**-0.5,
        extent,
        is_local,
    )
