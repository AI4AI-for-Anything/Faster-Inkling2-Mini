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

"""Native Inkling2 image encoder with independent per-image SDPA attention.

The tensor contracts follow the released Inkling-2-Small checkpoint configuration.
This implementation uses ordinary Torch modules and SDPA, preserving the released
weight names for bounded checkpoint loading.
"""

import os

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.distributed.device_mesh import DeviceMesh

from .config import Inkling2VisionConfig

try:
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except ImportError:  # pragma: no cover
    _HAVE_TRITON = False

_VARLEN_DPA_CACHE: dict[tuple[int, int, int], nn.Module] = {}


if _HAVE_TRITON:

    @triton.jit
    def _vit_qkv_rope_split_kernel(
        QKV,
        COS,
        SIN,
        Q_OUT,
        K_OUT,
        V_OUT,
        total_tokens,
        num_heads: tl.constexpr,
        head_dim: tl.constexpr,
        HALF_D: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
    ):  # pragma: no cover
        """Single-pass QKV split + 2D RoPE on Q and K in registers."""
        pid = tl.program_id(0)
        tok = pid // num_heads
        head = pid - tok * num_heads
        if tok >= total_tokens:
            return
        offs_p = tl.arange(0, BLOCK_HALF)
        mask_p = offs_p < HALF_D
        cos = tl.load(COS + tok * HALF_D + offs_p, mask=mask_p, other=1.0).to(tl.float32)
        sin = tl.load(SIN + tok * HALF_D + offs_p, mask=mask_p, other=0.0).to(tl.float32)

        c_dim = num_heads * head_dim
        q_base = tok * (3 * c_dim) + head * head_dim
        k_base = q_base + c_dim
        v_base = k_base + c_dim
        out_base = (tok * num_heads + head) * head_dim

        even_offs = offs_p * 2
        odd_offs = even_offs + 1

        q_even = tl.load(QKV + q_base + even_offs, mask=mask_p, other=0.0).to(tl.float32)
        q_odd = tl.load(QKV + q_base + odd_offs, mask=mask_p, other=0.0).to(tl.float32)
        tl.store(Q_OUT + out_base + even_offs, (q_even * cos - q_odd * sin).to(Q_OUT.dtype.element_ty), mask=mask_p)
        tl.store(Q_OUT + out_base + odd_offs, (q_even * sin + q_odd * cos).to(Q_OUT.dtype.element_ty), mask=mask_p)

        k_even = tl.load(QKV + k_base + even_offs, mask=mask_p, other=0.0).to(tl.float32)
        k_odd = tl.load(QKV + k_base + odd_offs, mask=mask_p, other=0.0).to(tl.float32)
        tl.store(K_OUT + out_base + even_offs, (k_even * cos - k_odd * sin).to(K_OUT.dtype.element_ty), mask=mask_p)
        tl.store(K_OUT + out_base + odd_offs, (k_even * sin + k_odd * cos).to(K_OUT.dtype.element_ty), mask=mask_p)

        v_even = tl.load(QKV + v_base + even_offs, mask=mask_p, other=0.0)
        v_odd = tl.load(QKV + v_base + odd_offs, mask=mask_p, other=0.0)
        tl.store(V_OUT + out_base + even_offs, v_even, mask=mask_p)
        tl.store(V_OUT + out_base + odd_offs, v_odd, mask=mask_p)

    @triton.jit
    def _vit_res_ls_ln_kernel(
        X,
        SUB,
        GAMMA,
        LN_W,
        LN_B,
        X_OUT,
        LN_OUT,
        total_tokens,
        C: tl.constexpr,
        BLOCK_C: tl.constexpr,
        eps,
    ):  # pragma: no cover
        """Fused x = x + sub * gamma followed by LayerNorm(x, ln_w, ln_b, eps)."""
        tok = tl.program_id(0)
        if tok >= total_tokens:
            return
        offs = tl.arange(0, BLOCK_C)
        mask = offs < C
        base = tok * C + offs
        x = tl.load(X + base, mask=mask, other=0.0).to(tl.float32)
        sub = tl.load(SUB + base, mask=mask, other=0.0).to(tl.float32)
        gamma = tl.load(GAMMA + offs, mask=mask, other=0.0).to(tl.float32)
        upd = x + sub * gamma
        tl.store(X_OUT + base, upd.to(X_OUT.dtype.element_ty), mask=mask)
        mean = tl.sum(tl.where(mask, upd, 0.0), axis=0) / C
        diff = tl.where(mask, upd - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) / C
        inv_std = tl.rsqrt(var + eps)
        ln_w = tl.load(LN_W + offs, mask=mask, other=1.0).to(tl.float32)
        ln_b = tl.load(LN_B + offs, mask=mask, other=0.0).to(tl.float32)
        normed = diff * inv_std * ln_w + ln_b
        tl.store(LN_OUT + base, normed.to(LN_OUT.dtype.element_ty), mask=mask)

    @triton.jit
    def _vit_res_ls_inplace_kernel(
        X,
        SUB,
        GAMMA,
        total_tokens,
        C: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):  # pragma: no cover
        """In-place LayerScale residual update x += sub * gamma."""
        tok = tl.program_id(0)
        if tok >= total_tokens:
            return
        offs = tl.arange(0, BLOCK_C)
        mask = offs < C
        base = tok * C + offs
        x = tl.load(X + base, mask=mask, other=0.0).to(tl.float32)
        sub = tl.load(SUB + base, mask=mask, other=0.0).to(tl.float32)
        gamma = tl.load(GAMMA + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(X + base, (x + sub * gamma).to(X.dtype.element_ty), mask=mask)


def _get_fused_qkv_params(attn: "Inkling2VisionAttention") -> tuple[torch.Tensor, torch.Tensor | None]:
    """Cache concatenated [3*C, C] QKV weights/biases for frozen inference, tracking _version."""
    qw, kw, vw = attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight
    qb, kb, vb = attn.q_proj.bias, attn.k_proj.bias, attn.v_proj.bias
    key = (
        qw.data_ptr(),
        kw.data_ptr(),
        vw.data_ptr(),
        qw._version,
        kw._version,
        vw._version,
        None if qb is None else (qb.data_ptr(), qb._version),
        None if kb is None else (kb.data_ptr(), kb._version),
        None if vb is None else (vb.data_ptr(), vb._version),
    )
    cached = getattr(attn, "_fused_qkv_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1], cached[2]
    w_qkv = torch.cat((qw, kw, vw), dim=0).contiguous()
    b_qkv = None if (qb is None or kb is None or vb is None) else torch.cat((qb, kb, vb), dim=0).contiguous()
    attn._fused_qkv_cache = (key, w_qkv, b_qkv)
    return w_qkv, b_qkv


def _get_varlen_dpa(num_heads: int, head_dim: int, device_index: int) -> nn.Module | None:
    """Return a cached TE DotProductAttention configured for zero-padding THD varlen FlashAttention."""
    key = (num_heads, head_dim, device_index)
    if key in _VARLEN_DPA_CACHE:
        return _VARLEN_DPA_CACHE[key]
    try:
        from transformer_engine.pytorch.attention import DotProductAttention

        dpa = DotProductAttention(
            num_attention_heads=num_heads,
            kv_channels=head_dim,
            attention_dropout=0.0,
            qkv_format="thd",
            attn_mask_type="padding",
            window_size=(-1, -1),
        )
        dpa.eval()
        _VARLEN_DPA_CACHE[key] = dpa
        return dpa
    except Exception:
        return None


class Inkling2VisionEmbeddings(nn.Module):
    """Native patch projection, interpolated positions and a learned class token."""

    def __init__(self, config: Inkling2VisionConfig, *, dtype: torch.dtype) -> None:
        super().__init__()
        self.grid_size = config.posemb_grid_size
        width = config.hidden_size
        self.patch_embedding = nn.Linear(3 * config.native_patch_size**2, width, bias=False, dtype=dtype)
        self.position_embedding = nn.Parameter(torch.empty(config.posemb_grid_size**2, width, dtype=dtype))
        self.class_embedding = nn.Parameter(torch.empty(width, dtype=dtype))
        self.cls_position_embedding = nn.Parameter(torch.empty(width, dtype=dtype))

    def interpolated_positions(self, *, height: int, width: int, device: torch.device) -> torch.Tensor:
        """Resample the learned position grid onto one image's native patch grid.

        Args:
            height: Native patch rows of the image.
            width: Native patch columns of the image.
            device: Device of the result.

        Returns:
            New [height * width, hidden] positions in the parameter's dtype.
        """
        grid = self.position_embedding.reshape(self.grid_size, self.grid_size, -1)
        axes = []
        for size in (height, width):
            centers = (torch.arange(size, device=device, dtype=torch.float32) + 0.5) * self.grid_size / size
            samples = torch.arange(self.grid_size, device=device, dtype=torch.float32) + 0.5
            weights = (1 - (centers[:, None] - samples).abs()).clamp_min(0)
            axes.append(weights / weights.sum(-1, keepdim=True))
        return torch.einsum("hi,wj,ijd->hwd", axes[0], axes[1], grid.float()).flatten(0, 1).to(grid.dtype)

    def forward(self, pixels: torch.Tensor, *, height: int, width: int) -> torch.Tensor:
        """Embed one image's native patches and add interpolated positions.

        Args:
            pixels: Tensor of shape [height * width, native_patch_size ** 2 * 3]. Rows follow
                the native patch grid in row-major order; each row flattens patch height,
                patch width and RGB channels, in that order. Its device and dtype must match
                the patch projection.
            height: Native patch rows of the image.
            width: Native patch columns of the image.

        Returns:
            New [1 + height * width, hidden] tokens in the projection dtype, with the class
            token first; the input is unchanged.
        """
        positions = self.interpolated_positions(height=height, width=width, device=pixels.device)
        hidden = self.patch_embedding(pixels) + positions
        return torch.cat((self.class_token()[None], hidden))

    def class_token(self) -> torch.Tensor:
        """Return the learned class token with its position added, shape [hidden]."""
        return self.class_embedding + self.cls_position_embedding


class Inkling2VisionAttention(nn.Module):
    """Full attention with separate horizontal and vertical rotary coordinates."""

    def __init__(self, config: Inkling2VisionConfig, *, dtype: torch.dtype) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // self.num_heads
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, dtype=dtype)
        self.k_proj = nn.Linear(config.hidden_size, config.hidden_size, dtype=dtype)
        self.v_proj = nn.Linear(config.hidden_size, config.hidden_size, dtype=dtype)
        self.out_proj = nn.Linear(config.hidden_size, config.hidden_size, dtype=dtype)

    def forward(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        keep: torch.Tensor | None,
        rope: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Attend within each image of a padded batch; never mix different images."""
        images, tokens, _ = hidden.shape
        shape = (images, tokens, self.num_heads, self.head_dim)
        q, k, v = (projection(hidden).reshape(shape) for projection in (self.q_proj, self.k_proj, self.v_proj))
        if rope is None:
            frequency = 10000 ** (
                -torch.arange(0, self.head_dim, 4, device=hidden.device, dtype=torch.float32) / self.head_dim
            )
            angles = torch.cat((positions[..., 1, None] * frequency, positions[..., 0, None] * frequency), -1)
            cos, sin = angles.cos()[:, :, None], angles.sin()[:, :, None]
        else:
            cos, sin = rope
        rotated = []
        for value in (q, k):
            even, odd = value.float().reshape(*shape[:-1], -1, 2).unbind(-1)
            rotated.append(
                torch.stack((even * cos - odd * sin, even * sin + odd * cos), -1).flatten(-2).to(value.dtype)
            )
        attended = (
            F.scaled_dot_product_attention(
                rotated[0].transpose(1, 2),
                rotated[1].transpose(1, 2),
                v.transpose(1, 2),
                attn_mask=None if keep is None else keep[:, None, None, :],
                dropout_p=0.0,
                is_causal=False,
            )
            .transpose(1, 2)
            .reshape(hidden.shape)
        )
        return self.out_proj(attended)


class Inkling2VisionMLP(nn.Module):
    """The image encoder's ordinary GELU feed-forward block."""

    def __init__(self, config: Inkling2VisionConfig, *, dtype: torch.dtype) -> None:
        super().__init__()
        self.c_fc = nn.Linear(config.hidden_size, int(config.hidden_size * config.mlp_ratio), dtype=dtype)
        self.c_proj = nn.Linear(int(config.hidden_size * config.mlp_ratio), config.hidden_size, dtype=dtype)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """Apply the GELU feed-forward block.

        Args:
            hidden: [tokens, hidden] features in the block's dtype.

        Returns:
            New [tokens, hidden] features; the input is unchanged.
        """
        return self.c_proj(F.gelu(self.c_fc(hidden)))


class Inkling2VisionLayerScale(nn.Module):
    """Learned channel scale on a vision residual branch."""

    def __init__(self, width: int, *, dtype: torch.dtype) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(width, dtype=dtype))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """Scale a residual branch per channel.

        Args:
            hidden: [tokens, hidden] branch output.

        Returns:
            New [tokens, hidden] features, each channel multiplied by the learned [hidden]
            vector; the input is unchanged.
        """
        return hidden * self.gamma


class Inkling2VisionLayer(nn.Module):
    """Pre-LayerNorm attention and GELU branches with learned LayerScale."""

    def __init__(self, config: Inkling2VisionConfig, *, dtype: torch.dtype) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps, dtype=dtype)
        self.ln_2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps, dtype=dtype)
        self.self_attn = Inkling2VisionAttention(config, dtype=dtype)
        self.mlp = Inkling2VisionMLP(config, dtype=dtype)
        self.ls_1 = Inkling2VisionLayerScale(config.hidden_size, dtype=dtype)
        self.ls_2 = Inkling2VisionLayerScale(config.hidden_size, dtype=dtype)

    def forward(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        keep: torch.Tensor | None,
        rope: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Apply one pre-LayerNorm attention and feed-forward block.

        Args:
            hidden: [images, tokens, hidden] features, each image's class token first.
            positions: Integer [images, tokens, 2] (y, x) patch coordinates; the class token uses zero.
            keep: Boolean [images, tokens] mask of real tokens, or None when every row is full.

        Returns:
            New [images, tokens, hidden] features; the inputs are unchanged.
        """
        hidden = hidden + self.ls_1(self.self_attn(self.ln_1(hidden), positions, keep, rope=rope))
        return hidden + self.ls_2(self.mlp(self.ln_2(hidden)))


class Inkling2VisionBackbone(nn.Module):
    """Image transformer before spatial merging and text projection."""

    def __init__(self, config: Inkling2VisionConfig, *, dtype: torch.dtype) -> None:
        super().__init__()
        self.embeddings = Inkling2VisionEmbeddings(config, dtype=dtype)
        self.ln_pre = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps, dtype=dtype)
        self.layers = nn.ModuleList([Inkling2VisionLayer(config, dtype=dtype) for _ in range(config.num_hidden_layers)])

    def forward(self, pixels: torch.Tensor, *, height: int, width: int) -> torch.Tensor:
        """Encode one image's native patches.

        Args:
            pixels: [height * width, native_patch_size ** 2 * 3] rows in native row-major
                patch order, as consumed by the embeddings.
            height: Native patch rows of the image.
            width: Native patch columns of the image.

        Returns:
            New [height * width, hidden] features in the same row-major patch order, without
            the class token; the input is unchanged.
        """
        return self.forward_batched([pixels], [(height, width)])[0]

    def forward_batched(
        self, patches: list[torch.Tensor], sizes: list[tuple[int, int]], token_budget: int = 1 << 16
    ) -> list[torch.Tensor]:
        """Encode several images per transformer call instead of one image per call.

        Images are grouped by length so that each padded group stays within ``token_budget``
        tokens; attention masks the padding, so every real token sees exactly its own image.

        Args:
            patches: One [height_i * width_i, native_patch_size ** 2 * 3] tensor per image,
                in native row-major patch order.
            sizes: Matching (height, width) native patch grids.
            token_budget: Upper bound on padded tokens per transformer call.

        Returns:
            One [height_i * width_i, hidden] tensor per image, class token removed, in the
            order of ``patches``; the inputs are unchanged.
        """
        device = patches[0].device
        counts = [height * width for height, width in sizes]
        embedded = self.embeddings.patch_embedding(torch.cat(patches)).split(counts)
        cached: dict[tuple[int, int], torch.Tensor] = {}
        rows, spatials = [], []
        for (height, width), piece in zip(sizes, embedded):
            key = (height, width)
            if key not in cached:
                cached[key] = self.embeddings.interpolated_positions(height=height, width=width, device=device)
            rows.append(piece + cached[key])
            indices = torch.arange(height * width, device=device)
            spatials.append(torch.stack((indices // width + 1, indices % width + 1), -1))
        class_token = self.embeddings.class_token()
        if self._can_use_varlen_frozen(rows, device):
            out_varlen = self._forward_varlen_frozen(rows, spatials, counts, class_token, device)
            if out_varlen is not None:
                return out_varlen
        results: list[torch.Tensor | None] = [None] * len(rows)
        head_dim = self.layers[0].self_attn.head_dim
        frequency = 10000 ** (-torch.arange(0, head_dim, 4, device=device, dtype=torch.float32) / head_dim)

        # Group images with identical patch counts together first so SDPA receives attn_mask=None
        # and dispatches to FlashAttention / cuDNN FMHA instead of sm80 masked CUTLASS.
        by_count: dict[int, list[int]] = {}
        for index, count in enumerate(counts):
            by_count.setdefault(count, []).append(index)
        groups: list[tuple[list[int], int, bool]] = []
        singles: list[int] = []
        for count in sorted(by_count):
            idxs = by_count[count]
            if len(idxs) >= 2:
                longest = count + 1
                max_b = max(1, token_budget // longest)
                for s in range(0, len(idxs), max_b):
                    groups.append((idxs[s : s + max_b], longest, True))
            else:
                singles.extend(idxs)
        start = 0
        while start < len(singles):
            longest = counts[singles[start]] + 1
            stop = start + 1
            while stop < len(singles):
                candidate = counts[singles[stop]] + 1
                if (stop + 1 - start) * candidate > token_budget:
                    break
                longest, stop = candidate, stop + 1
            group = singles[start:stop]
            uniform = all(counts[index] + 1 == longest for index in group)
            groups.append((group, longest, uniform))
            start = stop

        self._compiled_layer_stack = None

        for group, longest, uniform in groups:
            if uniform:
                hidden = torch.cat(
                    (class_token.expand(len(group), 1, -1), torch.stack([rows[index] for index in group], dim=0)),
                    dim=1,
                )
                positions = torch.zeros(len(group), longest, 2, dtype=torch.long, device=device)
                positions[:, 1:] = torch.stack([spatials[index] for index in group], dim=0)
                keep = None
            else:
                hidden = class_token.expand(len(group), longest, -1).contiguous()
                positions = torch.zeros(len(group), longest, 2, dtype=torch.long, device=device)
                for slot, index in enumerate(group):
                    hidden[slot, 1 : counts[index] + 1] = rows[index]
                    positions[slot, 1 : counts[index] + 1] = spatials[index]
                lengths = torch.tensor([counts[index] + 1 for index in group], device=device)
                keep = torch.arange(longest, device=device)[None] < lengths[:, None]
            angles = torch.cat((positions[..., 1, None] * frequency, positions[..., 0, None] * frequency), -1)
            cos, sin = angles.cos()[:, :, None], angles.sin()[:, :, None]
            if self._compiled_layer_stack is not None and keep is None and not torch.is_grad_enabled():
                hidden = self._compiled_layer_stack(hidden, cos, sin)
            else:
                hidden = self.ln_pre(hidden)
                for layer in self.layers:
                    hidden = layer(hidden, positions, keep, rope=(cos, sin))
            for slot, index in enumerate(group):
                results[index] = hidden[slot, 1 : counts[index] + 1]
        return [result for result in results if result is not None]

    def _can_use_varlen_frozen(self, rows: list[torch.Tensor], device: torch.device) -> bool:
        """Guard for Strike #1 Varlen Flash ViT: CUDA, BF16, frozen/no-grad, Triton & TE available."""
        if os.environ.get("INKLING2_VIT_VARLEN", "1") == "0":
            return False
        if not _HAVE_TRITON or device.type != "cuda" or not rows:
            return False
        if rows[0].dtype != torch.bfloat16:
            return False
        if torch.is_grad_enabled() and any(p.requires_grad for p in self.parameters()):
            return False
        head_dim = self.layers[0].self_attn.head_dim
        if head_dim % 4 != 0:
            return False
        return _get_varlen_dpa(self.layers[0].self_attn.num_heads, head_dim, device.index or 0) is not None

    @torch.no_grad()
    def _forward_varlen_frozen(
        self,
        rows: list[torch.Tensor],
        spatials: list[torch.Tensor],
        counts: list[int],
        class_token: torch.Tensor,
        device: torch.device,
    ) -> list[torch.Tensor] | None:
        """Zero-padding THD varlen Flash ViT with fused QKV+RoPE and LayerScale+LN Triton kernels."""
        attn0 = self.layers[0].self_attn
        num_heads = attn0.num_heads
        head_dim = attn0.head_dim
        c_dim = num_heads * head_dim
        dpa = _get_varlen_dpa(num_heads, head_dim, device.index or 0)
        if dpa is None:
            return None

        # Pack all images contiguously: [cls_0, patches_0..., cls_1, patches_1..., ...]
        seq_lens = [c + 1 for c in counts]
        total_tokens = sum(seq_lens)
        max_seqlen = max(seq_lens)
        cu_seqlens = torch.zeros(len(seq_lens) + 1, dtype=torch.int32, device=device)
        cu_seqlens[1:] = torch.tensor(seq_lens, dtype=torch.int32, device=device).cumsum(0)

        cls_row = class_token.unsqueeze(0)
        zero_pos = torch.zeros((1, 2), dtype=torch.long, device=device)
        packed_parts: list[torch.Tensor] = []
        pos_parts: list[torch.Tensor] = []
        for row, sp in zip(rows, spatials):
            packed_parts.append(cls_row)
            packed_parts.append(row)
            pos_parts.append(zero_pos)
            pos_parts.append(sp)
        x = torch.cat(packed_parts, dim=0).contiguous()
        positions = torch.cat(pos_parts, dim=0)

        # Precompute 2D RoPE (cos, sin) once for all 23 layers: [total_tokens, head_dim // 2]
        frequency = 10000 ** (-torch.arange(0, head_dim, 4, device=device, dtype=torch.float32) / head_dim)
        angles = torch.cat((positions[:, 1:2] * frequency, positions[:, 0:1] * frequency), dim=-1)
        cos = angles.cos().contiguous()
        sin = angles.sin().contiguous()

        half_d = head_dim // 2
        block_half = triton.next_power_of_2(half_d)
        block_c = triton.next_power_of_2(c_dim)

        x = self.ln_pre(x)
        x_ln = self.layers[0].ln_1(x)
        q_buf = torch.empty((total_tokens, num_heads, head_dim), dtype=x.dtype, device=device)
        k_buf = torch.empty_like(q_buf)
        v_buf = torch.empty_like(q_buf)
        x_ln2 = torch.empty_like(x)

        num_layers = len(self.layers)
        use_vit_mxfp8 = os.environ.get("INKLING2_VIT_MXFP8", "0") == "1"
        _q2d = None
        if use_vit_mxfp8:
            try:
                from .sm100_mxfp8 import get_sm100_mxfp8_ext, quantize_2d_mxfp8

                if get_sm100_mxfp8_ext() is not None:
                    _q2d = quantize_2d_mxfp8
            except Exception:
                _q2d = None

        def _frozen_linear(inp: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None, owner: nn.Module, attr: str) -> torch.Tensor:
            if _q2d is not None and inp.dtype == torch.bfloat16 and w.dtype == torch.bfloat16 and (w.shape[0] % 32 == 0) and (w.shape[1] % 32 == 0):
                w_key = (w.data_ptr(), w._version)
                cached = getattr(owner, attr, None)
                if cached is not None and cached[0] == w_key:
                    w_q, w_sc = cached[1], cached[2]
                else:
                    w_q, w_sc = _q2d(w)
                    setattr(owner, attr, (w_key, w_q, w_sc))
                m_orig = inp.shape[0]
                pad_m = (-m_orig) % 16
                inp_p = F.pad(inp, (0, 0, 0, pad_m)) if pad_m else inp
                x_q, x_sc = _q2d(inp_p)
                out = torch._scaled_mm(x_q, w_q.T, scale_a=x_sc, scale_b=w_sc, bias=b, out_dtype=torch.bfloat16)
                return out[:m_orig] if pad_m else out
            return F.linear(inp, w, b)

        for li, layer in enumerate(self.layers):
            w_qkv, b_qkv = _get_fused_qkv_params(layer.self_attn)
            qkv = _frozen_linear(x_ln, w_qkv, b_qkv, layer.self_attn, "_mxfp8_qkv_cache")
            _vit_qkv_rope_split_kernel[(total_tokens * num_heads,)](
                qkv,
                cos,
                sin,
                q_buf,
                k_buf,
                v_buf,
                total_tokens,
                num_heads=num_heads,
                head_dim=head_dim,
                HALF_D=half_d,
                BLOCK_HALF=block_half,
                num_warps=2 if block_half <= 64 else 4,
            )
            attn_out = dpa(
                q_buf,
                k_buf,
                v_buf,
                attn_mask_type="padding",
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_kv=cu_seqlens,
                max_seqlen_q=max_seqlen,
                max_seqlen_kv=max_seqlen,
            ).reshape(total_tokens, c_dim)
            sub1 = _frozen_linear(
                attn_out, layer.self_attn.out_proj.weight, layer.self_attn.out_proj.bias,
                layer.self_attn.out_proj, "_mxfp8_w_cache",
            )
            _vit_res_ls_ln_kernel[(total_tokens,)](
                x,
                sub1,
                layer.ls_1.gamma,
                layer.ln_2.weight,
                layer.ln_2.bias,
                x,
                x_ln2,
                total_tokens,
                C=c_dim,
                BLOCK_C=block_c,
                eps=layer.ln_2.eps,
                num_warps=4,
            )
            mlp_h = F.gelu(_frozen_linear(
                x_ln2, layer.mlp.c_fc.weight, layer.mlp.c_fc.bias, layer.mlp.c_fc, "_mxfp8_w_cache"
            ))
            sub2 = _frozen_linear(
                mlp_h, layer.mlp.c_proj.weight, layer.mlp.c_proj.bias, layer.mlp.c_proj, "_mxfp8_w_cache"
            )
            if li + 1 < num_layers:
                next_ln1 = self.layers[li + 1].ln_1
                _vit_res_ls_ln_kernel[(total_tokens,)](
                    x,
                    sub2,
                    layer.ls_2.gamma,
                    next_ln1.weight,
                    next_ln1.bias,
                    x,
                    x_ln,
                    total_tokens,
                    C=c_dim,
                    BLOCK_C=block_c,
                    eps=next_ln1.eps,
                    num_warps=4,
                )
            else:
                _vit_res_ls_inplace_kernel[(total_tokens,)](
                    x,
                    sub2,
                    layer.ls_2.gamma,
                    total_tokens,
                    C=c_dim,
                    BLOCK_C=block_c,
                    num_warps=4,
                )

        pieces = x.split(seq_lens, dim=0)
        return [piece[1:] for piece in pieces]


class Inkling2VisionEncoder(nn.Module):
    """Encode merged image patches into one text feature per image-body token."""

    _clip_mean: torch.Tensor
    _clip_std: torch.Tensor

    def __init__(self, config: Inkling2VisionConfig, text_hidden_size: int, *, dtype: torch.dtype) -> None:
        super().__init__()
        self.image_cp_mesh: DeviceMesh | None = None
        self.config = config
        self.text_hidden_size = text_hidden_size
        self.backbone = Inkling2VisionBackbone(config, dtype=dtype)
        self.proj_in = nn.Linear(
            config.adapter_merge_size**2 * config.hidden_size,
            config.projection_hidden_dim,
            bias=config.projector_bias,
            dtype=dtype,
        )
        self.proj_out = nn.Linear(
            config.projection_hidden_dim, text_hidden_size, bias=config.projector_bias, dtype=dtype
        )
        self.register_buffer("_clip_mean", torch.empty(3, dtype=torch.float32), persistent=False)
        self.register_buffer("_clip_std", torch.empty(3, dtype=torch.float32), persistent=False)
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        """Initialize all parameters and regenerate nonpersistent normalization buffers."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    module.bias.zero_()
            elif isinstance(module, nn.LayerNorm):
                module.reset_parameters()
            elif isinstance(module, Inkling2VisionLayerScale):
                module.gamma.fill_(1)
        embeddings = self.backbone.embeddings
        for parameter in (embeddings.position_embedding, embeddings.class_embedding, embeddings.cls_position_embedding):
            nn.init.normal_(parameter, std=0.02)
        self._clip_mean.copy_(self._clip_mean.new_tensor((0.48145466, 0.4578275, 0.40821073)))
        self._clip_std.copy_(self._clip_std.new_tensor((0.26862954, 0.26130258, 0.27577711)))

    def forward(self, vision_patches_bthwc: torch.Tensor, vision_grid_thw: torch.Tensor) -> torch.Tensor:
        """Project independent images into text embeddings.

        Args:
            vision_patches_bthwc: BF16 normalized patches [patches, temporal, side, side, 3],
                where side = native_patch_size * adapter_merge_size. Input is unchanged.
            vision_grid_thw: Integer [images, 3] grid metadata (1, rows, columns).
                Grids and patches follow the same image order; metadata may be on CPU or GPU.

        Returns:
            Compute-dtype [patches, text_hidden] features, in row-major merged-patch order.
        """
        cfg = self.config
        m, p = cfg.adapter_merge_size, cfg.native_patch_size
        if (
            vision_patches_bthwc.dtype != torch.bfloat16
            or vision_patches_bthwc.ndim != 5
            or tuple(vision_patches_bthwc.shape[1:]) != (cfg.temporal_patch_size, m * p, m * p, 3)
        ):
            raise ValueError("Inkling2 patches must be BF16 [patches, temporal, side, side, 3]")
        if (
            vision_grid_thw.ndim != 2
            or vision_grid_thw.shape[1] != 3
            or vision_grid_thw.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("Inkling2 image grids must be integer [images, 3]")
        grid = vision_grid_thw.tolist()
        if (
            any(t != 1 or h <= 0 or w <= 0 for t, h, w in grid)
            or sum(h * w for _, h, w in grid) != vision_patches_bthwc.shape[0]
        ):
            raise ValueError("Inkling2 image grids and patch counts disagree")
        image_count = len(grid)
        if self.image_cp_mesh is not None:
            # Per-image backbone calls must agree across all FSDP DP/CP peers.
            # Dummy features retain zero-valued backward edges to every vision layer.
            count = torch.tensor(image_count, device=vision_patches_bthwc.device, dtype=torch.long)
            dist.all_reduce(count, op=dist.ReduceOp.MAX, group=self.image_cp_mesh.get_group())
            image_count = max(1, int(count))
        elif not grid:
            return self.proj_out.weight.new_empty((0, self.text_hidden_size))
        # Preserve the release's BF16 input renormalization before projection.
        pixels = (
            2
            * (
                vision_patches_bthwc * self._clip_std.to(vision_patches_bthwc.dtype)
                + self._clip_mean.to(vision_patches_bthwc.dtype)
            )
            - 1
        )
        # Keep BHWC channels-last directly without NCHW roundtrip transpose
        pixels = pixels.mean(1).to(self.proj_out.weight.dtype)
        images = pixels.split([h * w for _, h, w in grid])
        natives, sizes, shapes = [], [], []
        for index in range(image_count):
            real = index < len(grid)
            if real:
                _, h, w = grid[index]
                image = images[index]
            else:
                h = w = 1
                image = pixels.new_zeros((1, m * p, m * p, 3))
            natives.append(
                image.reshape(h, w, m, p, m, p, 3).permute(0, 2, 1, 4, 3, 5, 6).reshape(h * w * m * m, p * p * 3)
            )
            sizes.append((h * m, w * m))
            shapes.append((h, w, real))
        pooled = []
        backbone_frozen = not any(p.requires_grad for p in self.backbone.parameters())
        if backbone_frozen:
            with torch.no_grad():
                backbone_outs = self.backbone.forward_batched(natives, sizes)
        else:
            backbone_outs = self.backbone.forward_batched(natives, sizes)
        for (h, w, real), hidden in zip(shapes, backbone_outs):
            merged = (
                hidden.reshape(h, m, w, m, cfg.hidden_size)
                .permute(0, 2, 1, 3, 4)
                .reshape(h * w, m * m * cfg.hidden_size)
            )
            pooled.append(merged if real else merged[:0])
        return self.proj_out(F.gelu(self.proj_in(torch.cat(pooled))))
