# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Zero-loss-drift static and redundant-replica Expert Parallel Load Balancing (EPLB) for Inkling2 MoE.

Supports two plan formats via ``INKLING2_EPLB_PLAN``:
  - **v1 (R=0 static bijection)**: Permutes both router rows (gate.weight, gate.bias,
    gate.e_score_correction_bias) and routed expert weights across the EP group using an exact
    bijection per layer. Zero memory overhead and zero routing hot-path overhead.
  - **v2 (redundant-replica EPLB, Strike #2)**: Expands each ``GroupedExpertsTE`` layer from
    ``n_logical`` experts (e.g. 128) to ``n_physical = n_logical + R`` slots (e.g. 144),
    marks non-primary replicas with ``_nemo_eplb_secondary_replica = True`` so ``clip_grad_norm``
    does not double-count replicated gradients, builds a per-rank local-prefer routing map
    ``_eplb_rank_log2phy`` (controlled by ``INKLING2_EPLB_PREFER_LOCAL=1``), rebuilds the
    HybridEP token dispatcher preserving ``pad_multiple=128``, and synchronizes replica gradients
    across EP ranks via ``sync_eplb_replica_gradients(model_parts)`` before gradient clipping and
    optimizer steps.
"""

from __future__ import annotations

import json
import logging
import os

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from nemo_automodel.components.moe.experts import GroupedExpertsTE
from nemo_automodel.components.moe.megatron.fused_a2a import reset_hybrid_ep_buffer
from nemo_automodel.components.moe.megatron.token_dispatcher import MoEFlexTokenDispatcher, TokenDispatcherConfig

logger = logging.getLogger(__name__)


def _permute_gate_tensor_dtensor_aware(tensor: torch.Tensor, perm_t: torch.Tensor, dp_group) -> None:
    """Permute dim-0 of a gate weight/bias tensor that may be FSDP2-sharded (Shard(0)) or replicated."""
    if isinstance(tensor, DTensor):
        # Gather full tensor across its placement mesh, permute dim-0, then slice back to local shard.
        full = tensor.full_tensor().contiguous()
        permuted = full.index_select(0, perm_t.to(full.device))
        local = tensor.to_local()
        shard_dim0_rank = None
        shard_dim0_size = 1
        for axis, p in enumerate(tensor.placements):
            if p.is_shard(0):
                shard_dim0_rank = tensor.device_mesh.get_local_rank(axis)
                shard_dim0_size = tensor.device_mesh.size(axis)
                break
        if shard_dim0_rank is not None:
            chunk = permuted.shape[0] // shard_dim0_size
            start = shard_dim0_rank * chunk
            local.copy_(permuted[start : start + local.shape[0]])
        else:
            local.copy_(permuted)
    else:
        tensor.copy_(tensor.index_select(0, perm_t.to(tensor.device)))


def _extract_layer_phy2log(data: dict, layer_key: str) -> list[int] | None:
    """Extract per-layer ``phy2log`` mapping from either v1 or v2 EPLB JSON schemas."""
    if "layers" in data and layer_key in data["layers"]:
        entry = data["layers"][layer_key]
        if isinstance(entry, dict) and "phy2log" in entry:
            return [int(x) for x in entry["phy2log"]]
        if isinstance(entry, list):
            return [int(x) for x in entry]
    if "phy2log" in data and isinstance(data["phy2log"], dict) and layer_key in data["phy2log"]:
        return [int(x) for x in data["phy2log"][layer_key]]
    if "perm" in data and isinstance(data["perm"], dict) and layer_key in data["perm"]:
        return [int(x) for x in data["perm"][layer_key]]
    return None


def _get_ep_info(experts) -> tuple[object | None, int, int]:
    """Resolve ``(ep_group, ep_size, ep_rank)`` from an experts module."""
    ep_mesh = getattr(experts, "ep_mesh", None)
    if ep_mesh is None and hasattr(experts, "gate_and_up_projs") and isinstance(experts.gate_and_up_projs, DTensor):
        dm = experts.gate_and_up_projs.device_mesh
        ep_mesh = dm["ep"] if (dm.mesh_dim_names and "ep" in dm.mesh_dim_names) else dm
    if ep_mesh is not None and ep_mesh.size() > 1:
        return ep_mesh.get_group(), ep_mesh.size(), ep_mesh.get_local_rank()
    return None, 1, 0


def _gather_te_linear_weights(linear, ep_group, ep_size: int) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Gather all EP ranks' TE GroupedLinear weights (and optional biases) into ``[n_experts, ...]``."""
    local_w = torch.stack(
        [
            (w.to_local() if isinstance(w, DTensor) else w).detach().contiguous()
            for w in (getattr(linear, f"weight{i}") for i in range(linear.num_gemms))
        ],
        dim=0,
    )
    if ep_group is not None:
        gathered = [torch.empty_like(local_w) for _ in range(ep_size)]
        dist.all_gather(gathered, local_w, group=ep_group)
        full_w = torch.cat(gathered, dim=0)
    else:
        full_w = local_w

    full_b = None
    if getattr(linear, "use_bias", False):
        local_b = torch.stack(
            [
                (b.to_local() if isinstance(b, DTensor) else b).detach().contiguous()
                for b in (getattr(linear, f"bias{i}") for i in range(linear.num_gemms))
            ],
            dim=0,
        )
        if ep_group is not None:
            gathered_b = [torch.empty_like(local_b) for _ in range(ep_size)]
            dist.all_gather(gathered_b, local_b, group=ep_group)
            full_b = torch.cat(gathered_b, dim=0)
        else:
            full_b = local_b
    return full_w, full_b


@torch.no_grad()
def _apply_redundant_replica_eplb(model: torch.nn.Module, data: dict, path: str) -> bool:
    """Apply Strike #2 redundant-replica EPLB v2 plan to ``GroupedExpertsTE`` layers.

    Expands physical slots from ``n_logical`` to ``n_physical = len(phy2log)``, copies weights
    into replicated slots, tags secondary replicas with ``_nemo_eplb_secondary_replica = True``,
    installs per-rank local-prefer lookup tables ``_eplb_rank_log2phy``, and rebuilds the
    HybridEP token dispatcher preserving ``pad_multiple=128``.
    """
    base = model.module if hasattr(model, "module") else model
    layers = getattr(base, "layers", None)
    if layers is None:
        return False

    prefer_local = os.environ.get("INKLING2_EPLB_PREFER_LOCAL", "1") != "0"
    replica_layer_entries = []
    applied = 0
    total_extra_slots = 0

    # Check if all planned layers share the same expanded physical expert count so we can safely
    # reset the shared HybridEP manager once and let all layers share a fresh n_phy manager.
    planned_n_phys = set()
    for k in layers.keys():
        p2l = _extract_layer_phy2log(data, str(k))
        if p2l is not None:
            planned_n_phys.add(len(p2l))
    uniform_n_phy = len(planned_n_phys) == 1 and len(planned_n_phys) > 0
    if planned_n_phys:
        MoEFlexTokenDispatcher.shared_hybridep_manager = None
        reset_hybrid_ep_buffer()

    for k, layer in layers.items():
        phy2log = _extract_layer_phy2log(data, str(k))
        if phy2log is None:
            continue

        mlp = layer.mlp
        experts = mlp.experts
        if not isinstance(experts, GroupedExpertsTE):
            raise TypeError(
                f"Redundant-replica EPLB v2 requires GroupedExpertsTE, got {type(experts).__name__} on layer {k}"
            )

        n_log = int(experts.config.n_routed_experts)
        n_phy = len(phy2log)
        ep_group, ep_size, ep_rank = _get_ep_info(experts)
        if n_phy % ep_size != 0:
            raise ValueError(
                f"EPLB v2 layer {k}: num_physical_experts ({n_phy}) must be divisible by ep_size ({ep_size})"
            )
        per_rank = n_phy // ep_size

        # Build logical -> sorted list of physical slot indices.
        log_to_phy: list[list[int]] = [[] for _ in range(n_log)]
        for phy_id, log_id in enumerate(phy2log):
            if not (0 <= log_id < n_log):
                raise ValueError(f"EPLB v2 layer {k}: invalid logical expert id {log_id} (expected 0..{n_log - 1})")
            log_to_phy[log_id].append(phy_id)
        for log_id, slots in enumerate(log_to_phy):
            if not slots:
                raise ValueError(f"EPLB v2 layer {k}: logical expert {log_id} has no assigned physical slot")

        # 1. Gather full logical weights before resizing TE GroupedLinear modules.
        orig_w0 = getattr(experts.gate_up_linear, "weight0")
        orig_w0_local = orig_w0.to_local() if isinstance(orig_w0, DTensor) else orig_w0
        orig_device = orig_w0_local.device
        orig_dtype = orig_w0_local.dtype
        orig_requires_grad = orig_w0.requires_grad

        full_gu_w, full_gu_b = _gather_te_linear_weights(experts.gate_up_linear, ep_group, ep_size)
        full_dn_w, full_dn_b = _gather_te_linear_weights(experts.down_linear, ep_group, ep_size)

        # 2. Rebuild local TE GroupedLinear projections for expanded physical slot count.
        local_offset = ep_rank * per_rank
        experts.num_local_experts = per_rank
        experts._init_grouped_layers(per_rank, first_expert=local_offset)
        from nemo_automodel.components.distributed.tp_replicas import exclude_from_tp_replica_sync
        exclude_from_tp_replica_sync(experts)
        for linear in (experts.gate_up_linear, experts.down_linear):
            linear.to_empty(device=orig_device)
            if getattr(linear, "weight0").dtype != orig_dtype:
                linear.to(dtype=orig_dtype)

        # 3. Copy weights into physical slots & tag secondary replicas.
        for i in range(per_rank):
            phy_id = local_offset + i
            log_id = phy2log[phy_id]
            is_secondary = phy_id != log_to_phy[log_id][0]

            w_gu = getattr(experts.gate_up_linear, f"weight{i}")
            w_dn = getattr(experts.down_linear, f"weight{i}")
            (w_gu.to_local() if isinstance(w_gu, DTensor) else w_gu).copy_(full_gu_w[log_id])
            (w_dn.to_local() if isinstance(w_dn, DTensor) else w_dn).copy_(full_dn_w[log_id])
            w_gu.requires_grad_(orig_requires_grad)
            w_dn.requires_grad_(orig_requires_grad)
            if is_secondary:
                w_gu._nemo_eplb_secondary_replica = True
                w_dn._nemo_eplb_secondary_replica = True

            if full_gu_b is not None:
                b_gu = getattr(experts.gate_up_linear, f"bias{i}")
                (b_gu.to_local() if isinstance(b_gu, DTensor) else b_gu).copy_(full_gu_b[log_id])
                b_gu.requires_grad_(orig_requires_grad)
                if is_secondary:
                    b_gu._nemo_eplb_secondary_replica = True
            if full_dn_b is not None:
                b_dn = getattr(experts.down_linear, f"bias{i}")
                (b_dn.to_local() if isinstance(b_dn, DTensor) else b_dn).copy_(full_dn_b[log_id])
                b_dn.requires_grad_(orig_requires_grad)
                if is_secondary:
                    b_dn._nemo_eplb_secondary_replica = True

        del full_gu_w, full_dn_w, full_gu_b, full_dn_b

        # Invalidate cached split/row-offset buffers sized for the old local expert count.
        for attr in ("_cached_grouped_m_splits", "_pinned_m_splits", "_cached_roffs"):
            if hasattr(experts, attr):
                delattr(experts, attr)
        if hasattr(experts, "_static_m_splits"):
            experts._static_m_splits = None

        # 4. Build per-rank logical->physical routing table (prefer local replica when present;
        #    distribute non-owner ranks round-robin across replicas so every replica receives equal traffic).
        rank_map = []
        for log_id in range(n_log):
            slots = log_to_phy[log_id]
            local_slots = [s for s in slots if (s // per_rank) == ep_rank]
            if prefer_local and local_slots:
                rank_map.append(local_slots[0])
            elif prefer_local and len(slots) > 1:
                owner_ranks = {s // per_rank for s in slots}
                non_owners = [r for r in range(ep_size) if r not in owner_ranks]
                rr_idx = non_owners.index(ep_rank) if ep_rank in non_owners else ep_rank
                rank_map.append(slots[rr_idx % len(slots)])
            else:
                rank_map.append(slots[ep_rank % len(slots)])
        rank_log2phy = torch.tensor(rank_map, dtype=torch.long, device=orig_device)
        experts.register_buffer("_eplb_rank_log2phy", rank_log2phy, persistent=False)

        # 5. Rebuild HybridEP / Flex token dispatcher for num_moe_experts=n_phy, preserving pad_multiple=128.
        if experts.token_dispatcher is not None and experts.ep_mesh is not None:
            token_dispatcher_config = TokenDispatcherConfig(
                moe_router_topk=experts.config.n_activated_experts,
                num_moe_experts=n_phy,
                moe_permute_fusion=True,
                moe_enable_deepep=True,
                moe_flex_dispatcher_backend=experts.dispatcher_backend,
                nccl_ep=experts.nccl_ep,
                moe_deepep_num_sms=experts.dispatcher_num_sms,
                moe_hybridep_num_sms=experts.dispatcher_num_sms,
                moe_share_token_dispatcher=(experts.dispatcher_share_token_dispatcher and uniform_n_phy),
                moe_deepep_async_dispatch=experts.dispatcher_async_dispatch,
                moe_hybridep_permute_fusion=experts.dispatcher_hybridep_permute_fusion,
                moe_hybridep_compact_routing=experts.dispatcher_hybridep_compact_routing,
                moe_hybridep_num_sms_preprocessing=experts.dispatcher_hybridep_num_sms_preprocessing,
                moe_hybridep_num_blocks_permute=experts.dispatcher_hybridep_num_blocks_permute,
                moe_hybridep_num_blocks_unpermute=experts.dispatcher_hybridep_num_blocks_unpermute,
                moe_hybridep_equal_token_counts=experts.dispatcher_equal_token_counts,
                moe_hybridep_max_tokens_per_rank=experts.dispatcher_hybridep_max_tokens_per_rank,
                moe_hybridep_recompute_cache=experts.dispatcher_recompute_cache,
                moe_benchmark_static_routing=experts.static_routing,
                moe_router_expert_pad_multiple=experts._hybridep_pad_multiple(),
            )
            local_expert_indices = [local_offset + i for i in range(per_rank)]
            experts.token_dispatcher = MoEFlexTokenDispatcher(
                num_local_experts=per_rank,
                local_expert_indices=local_expert_indices,
                config=token_dispatcher_config,
                ep_group=experts.ep_mesh.get_group(),
                hidden_dim=experts.config.expert_dim,
            )

        replicated = [(log_id, tuple(slots)) for log_id, slots in enumerate(log_to_phy) if len(slots) > 1]
        if replicated:
            replica_layer_entries.append((experts, ep_group, ep_rank, per_rank, replicated))
            total_extra_slots += n_phy - n_log

        applied += 1

    if replica_layer_entries:
        base._has_eplb_replicas = True
        base._eplb_replica_groups = replica_layer_entries
        if model is not base:
            model._has_eplb_replicas = True

    if not dist.is_initialized() or dist.get_rank() == 0:
        logger.info(
            "Applied redundant-replica EPLB v2 (%d layers, %d replicated layers, +%d total slots, prefer_local=%s) from %s",
            applied,
            len(replica_layer_entries),
            total_extra_slots,
            prefer_local,
            path,
        )
    return applied > 0


def _sync_linear_replica_grads(
    linear,
    attr_prefix: str,
    ep_group,
    ep_rank: int,
    per_rank: int,
    replicated: list[tuple[int, tuple[int, ...]]],
) -> None:
    """Sum gradients of replicated logical experts across EP ranks and write back to every replica."""
    p0 = getattr(linear, f"{attr_prefix}0")
    p0_local = p0.to_local() if isinstance(p0, DTensor) else p0
    num_rep = len(replicated)
    # Accumulate in the parameter's gradient dtype (usually FP32/BF16 matching weight dtype).
    grad_dtype = p0_local.dtype
    for i in range(linear.num_gemms):
        pi = getattr(linear, f"{attr_prefix}{i}")
        gi = pi.grad
        if gi is not None:
            grad_dtype = (gi.to_local() if isinstance(gi, DTensor) else gi).dtype
            break

    buf = torch.zeros((num_rep, *p0_local.shape), dtype=grad_dtype, device=p0_local.device)
    local_slot_hits: list[tuple[int, int]] = []
    for rep_idx, (_, slots) in enumerate(replicated):
        for phy_id in slots:
            if (phy_id // per_rank) == ep_rank:
                local_idx = phy_id % per_rank
                local_slot_hits.append((rep_idx, local_idx))
                p = getattr(linear, f"{attr_prefix}{local_idx}")
                g = p.grad
                if g is not None:
                    g_local = g.to_local() if isinstance(g, DTensor) else g
                    buf[rep_idx].add_(g_local.to(grad_dtype))

    if ep_group is not None:
        dist.all_reduce(buf, op=dist.ReduceOp.SUM, group=ep_group)

    for rep_idx, local_idx in local_slot_hits:
        p = getattr(linear, f"{attr_prefix}{local_idx}")
        if p.grad is None:
            p.grad = buf[rep_idx].to(p.dtype).clone()
        else:
            g_local = p.grad.to_local() if isinstance(p.grad, DTensor) else p.grad
            g_local.copy_(buf[rep_idx].to(g_local.dtype))


@torch.no_grad()
def sync_eplb_replica_gradients(model_parts: list[torch.nn.Module]) -> None:
    """Synchronize gradients across all physical replicas of each replicated logical expert.

    Must be called once per optimizer step AFTER backward/TP-replica sync and BEFORE
    ``scale_grads_and_clip_grad_norm`` so all replicas share identical summed gradients and
    remain bit-for-bit synchronized after every optimizer update.
    """
    for part in model_parts:
        base = part.module if hasattr(part, "module") else part
        entries = getattr(base, "_eplb_replica_groups", None)
        if not entries:
            continue
        for experts, ep_group, ep_rank, per_rank, replicated in entries:
            for linear in (experts.gate_up_linear, experts.down_linear):
                _sync_linear_replica_grads(linear, "weight", ep_group, ep_rank, per_rank, replicated)
                if getattr(linear, "use_bias", False):
                    _sync_linear_replica_grads(linear, "bias", ep_group, ep_rank, per_rank, replicated)


@torch.no_grad()
def apply_static_eplb_permutation(model: torch.nn.Module, plan_path: str | None = None) -> bool:
    """Apply a static v1 (bijection) or v2 (redundant-replica) EPLB plan from ``INKLING2_EPLB_PLAN``.

    Must be called after pretrained weights are loaded and BEFORE optimizer creation (so FusedAdam
    master weights and optimizer states reflect the permuted/expanded layout).
    """
    path = plan_path or os.environ.get("INKLING2_EPLB_PLAN")
    if not path:
        return False
    with open(path, "r") as f:
        data = json.load(f)

    base = model.module if hasattr(model, "module") else model
    layers = getattr(base, "layers", None)
    if layers is None:
        return False

    # Detect v2 redundant-replica format.
    is_v2 = int(data.get("version", 1)) >= 2
    if not is_v2 and "num_physical_experts" in data and "num_logical_experts" in data:
        is_v2 = int(data["num_physical_experts"]) > int(data["num_logical_experts"])
    if not is_v2:
        for k, layer in layers.items():
            phy2log = _extract_layer_phy2log(data, str(k))
            if phy2log is not None and len(phy2log) > int(layer.mlp.experts.config.n_routed_experts):
                is_v2 = True
                break
    if is_v2:
        return _apply_redundant_replica_eplb(model, data, path)

    # v1 (R=0 static bijection): permute router rows and expert weights in-place.
    applied = 0
    for k, layer in layers.items():
        perm = _extract_layer_phy2log(data, str(k))
        if perm is None:
            continue
        n_exp = len(perm)
        perm_t = torch.tensor(perm, dtype=torch.long)

        mlp = layer.mlp
        gate = mlp.gate
        experts = mlp.experts

        # 1. Permute router rows (weight, optional bias, e_score_correction_bias)
        _permute_gate_tensor_dtensor_aware(gate.weight, perm_t, None)
        if getattr(gate, "bias", None) is not None:
            _permute_gate_tensor_dtensor_aware(gate.bias, perm_t, None)
        if getattr(gate, "e_score_correction_bias", None) is not None:
            _permute_gate_tensor_dtensor_aware(gate.e_score_correction_bias, perm_t, None)

        # 2. Permute expert weights across EP ranks via all-gather on ep_mesh (only 1 layer at a time)
        ep_group, ep_size, ep_rank = _get_ep_info(experts)
        per_rank = n_exp // ep_size
        my_slice = perm_t[ep_rank * per_rank : (ep_rank + 1) * per_rank]

        if isinstance(experts, GroupedExpertsTE):
            for linear in (experts.gate_up_linear, experts.down_linear):
                full_w, full_b = _gather_te_linear_weights(linear, ep_group, ep_size)
                new_local = full_w.index_select(0, my_slice.to(full_w.device))
                for i in range(linear.num_gemms):
                    p = getattr(linear, f"weight{i}")
                    (p.to_local() if isinstance(p, DTensor) else p).copy_(new_local[i])
                if full_b is not None:
                    new_b = full_b.index_select(0, my_slice.to(full_b.device))
                    for i in range(linear.num_gemms):
                        b = getattr(linear, f"bias{i}")
                        (b.to_local() if isinstance(b, DTensor) else b).copy_(new_b[i])
                del full_w, new_local, full_b
        else:
            for attr in ("gate_and_up_projs", "down_projs"):
                param = getattr(experts, attr)
                local_w = (param.to_local() if isinstance(param, DTensor) else param).detach().contiguous()
                if ep_group is not None:
                    gathered = [torch.empty_like(local_w) for _ in range(ep_size)]
                    dist.all_gather(gathered, local_w, group=ep_group)
                    full_w = torch.cat(gathered, dim=0)
                else:
                    full_w = local_w
                new_local = full_w.index_select(0, my_slice.to(full_w.device))
                (param.to_local() if isinstance(param, DTensor) else param).copy_(new_local)
                del full_w, new_local

        applied += 1

    if not dist.is_initialized() or dist.get_rank() == 0:
        logger.info("Applied static EPLB expert permutation (%d layers) from %s", applied, path)
    return applied > 0
