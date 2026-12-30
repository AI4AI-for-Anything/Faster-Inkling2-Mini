#!/usr/bin/env python3
"""Loop-Aware EPLB Plan Calibrator for Inkling-2-Mini (EP4 / EP8).

Runs a short calibration pass over real multimodal batches, aggregates routed token counts
across all 3 loop passes for each of the 24 physical MoE layers, and solves:
  - v1 (+0 replicas): zero-extra-VRAM one-to-one bijection via LPT + 2-opt swap
  - v2 (+R replicas): hot-expert replication (2-way / 4-way / 8-way) for local-first routing

Example (4x SM100, EP4):
    torchrun --nproc_per_node=4 scripts/calibrate_eplb.py \
        --config configs/inkling2/inkling2_mini_sft_4gpu_nvfp4.yaml \
        --dataset-path /path/to/llava_ov15_arrow \
        --output-dir ./eplb_plans \
        --extra-slots 0,32,48 \
        --steps 4
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist


def solve_loop_aware_v1(visit_loads: np.ndarray, ep_size: int = 4) -> list[int]:
    """Solve R=0 bijection minimizing sum_v max_r load_r(v) via LPT + 2-opt swap."""
    n_visits, n_experts = visit_loads.shape
    per_rank = n_experts // ep_size
    total_e = visit_loads.sum(axis=0)
    order = np.argsort(-total_e)

    bins: list[list[int]] = [[] for _ in range(ep_size)]
    bin_v = np.zeros((ep_size, n_visits), dtype=np.float64)
    for e in order:
        best_r = -1
        best_score = None
        w_e = visit_loads[:, e]
        for r in range(ep_size):
            if len(bins[r]) >= per_rank:
                continue
            cand = bin_v.copy()
            cand[r] += w_e
            score = (cand.max(axis=0).sum(), cand[r].sum())
            if best_score is None or score < best_score:
                best_score = score
                best_r = r
        bins[best_r].append(int(e))
        bin_v[best_r] += w_e

    for _ in range(50):
        improved = False
        cur_cost = bin_v.max(axis=0).sum()
        cur_var = bin_v.var(axis=0).sum()
        for r1 in range(ep_size):
            for r2 in range(r1 + 1, ep_size):
                for i1 in range(per_rank):
                    e1 = bins[r1][i1]
                    w1 = visit_loads[:, e1]
                    for i2 in range(per_rank):
                        e2 = bins[r2][i2]
                        w2 = visit_loads[:, e2]
                        n1 = bin_v[r1] - w1 + w2
                        n2 = bin_v[r2] - w2 + w1
                        old_r1, old_r2 = bin_v[r1].copy(), bin_v[r2].copy()
                        bin_v[r1], bin_v[r2] = n1, n2
                        ncost = bin_v.max(axis=0).sum()
                        nvar = bin_v.var(axis=0).sum()
                        if ncost < cur_cost - 1e-6 or (abs(ncost - cur_cost) <= 1e-6 and nvar < cur_var - 1e-3):
                            bins[r1][i1], bins[r2][i2] = e2, e1
                            cur_cost, cur_var = ncost, nvar
                            improved = True
                            break
                        bin_v[r1], bin_v[r2] = old_r1, old_r2
                    if improved:
                        break
        if not improved:
            break

    phy2log: list[int] = []
    for r in range(ep_size):
        phy2log.extend(bins[r])
    return phy2log


def solve_loop_aware_v2(visit_loads: np.ndarray, extra_slots: int, ep_size: int = 4) -> list[int]:
    """Solve redundant-replica EPLB v2 placement with power-of-two replication across EP ranks."""
    n_visits, n_experts = visit_loads.shape
    if (n_experts + extra_slots) % ep_size != 0:
        raise ValueError(f"(n_experts={n_experts} + extra_slots={extra_slots}) must be divisible by ep_size={ep_size}")
    per_rank = (n_experts + extra_slots) // ep_size
    total_e = visit_loads.sum(axis=0)

    # Allowed replica counts divide ep_size (e.g. {1,2,4} for EP4; {1,2,4,8} for EP8)
    allowed = [k for k in (1, 2, 4, 8) if k <= ep_size and ep_size % k == 0]
    reps = np.ones(n_experts, dtype=np.int64)
    rem = extra_slots
    while rem > 0:
        best_e = -1
        best_gain = -1.0
        best_next = 1
        for e in range(n_experts):
            cur = int(reps[e])
            nxt_cands = [k for k in allowed if k > cur and (k - cur) <= rem]
            if not nxt_cands:
                continue
            nxt = nxt_cands[0]
            add = nxt - cur
            # Marginal reduction in per-replica load + remote A2A per added slot
            gain = (total_e[e] * (1.0 / cur - 1.0 / nxt)) / add
            if gain > best_gain:
                best_gain = gain
                best_e = e
                best_next = nxt
        if best_e < 0:
            break
        rem -= int(best_next - reps[best_e])
        reps[best_e] = best_next

    bins: list[list[int]] = [[] for _ in range(ep_size)]
    bin_v = np.zeros((ep_size, n_visits), dtype=np.float64)

    # First place full-rank replicas (1 per rank)
    for e in np.argsort(-total_e):
        if reps[e] == ep_size:
            w = visit_loads[:, e] / ep_size
            for r in range(ep_size):
                bins[r].append(int(e))
                bin_v[r] += w

    # Place partial replicas (k replicas on the k lightest distinct ranks)
    for k in sorted((a for a in allowed if 1 < a < ep_size), reverse=True):
        for e in np.argsort(-total_e):
            if reps[e] != k:
                continue
            w = visit_loads[:, e] / k
            avail = [r for r in range(ep_size) if len(bins[r]) < per_rank]
            avail.sort(key=lambda r: (bin_v[r].sum(), len(bins[r])))
            chosen = avail[:k]
            for r in chosen:
                bins[r].append(int(e))
                bin_v[r] += w

    # Place singletons on the rank minimizing incremental max load
    for e in np.argsort(-total_e):
        if reps[e] != 1:
            continue
        w = visit_loads[:, e]
        best_r = -1
        best_score = None
        for r in range(ep_size):
            if len(bins[r]) >= per_rank:
                continue
            cand = bin_v.copy()
            cand[r] += w
            score = (cand.max(axis=0).sum(), cand[r].sum())
            if best_score is None or score < best_score:
                best_score = score
                best_r = r
        bins[best_r].append(int(e))
        bin_v[best_r] += w

    phy2log: list[int] = []
    for r in range(ep_size):
        phy2log.extend(bins[r])
    return phy2log


def evaluate_plan(visit_loads: np.ndarray, phy2log: list[int], ep_size: int) -> tuple[float, float]:
    """Return (mean_ep_skew, local_hit_pct) under local-first routing."""
    n_visits, n_experts = visit_loads.shape
    per_rank = len(phy2log) // ep_size
    owners: list[list[int]] = [[] for _ in range(n_experts)]
    for slot, log_e in enumerate(phy2log):
        owners[log_e].append(slot // per_rank)

    rank_loads = np.zeros((n_visits, ep_size), dtype=np.float64)
    local_tok = 0.0
    total_tok = float(visit_loads.sum())
    for e in range(n_experts):
        rs = owners[e]
        k = len(rs)
        local_tok += float(visit_loads[:, e].sum()) * (k / ep_size)
        for r in rs:
            rank_loads[:, r] += visit_loads[:, e] / k

    means = np.maximum(rank_loads.mean(axis=1), 1e-9)
    skew = float((rank_loads.max(axis=1) / means).mean())
    local_pct = 100.0 * local_tok / max(total_tok, 1e-9)
    return skew, local_pct


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate Loop-Aware EPLB plans for Inkling-2-Mini.")
    parser.add_argument("--config", required=True, help="Path to YAML recipe.")
    parser.add_argument("--dataset-path", default=None, help="Override dataset.path_or_dataset.")
    parser.add_argument("--model-path", default=None, help="Override model.pretrained_model_name_or_path.")
    parser.add_argument("--output-dir", default="./eplb_plans", help="Directory to write JSON plan files.")
    parser.add_argument("--tag", default="ov", help="Prefix tag for saved plan filenames.")
    parser.add_argument("--extra-slots", default="0,32,48", help="Comma-separated extra replica counts (e.g. 0,32,48 or 0,128).")
    parser.add_argument("--steps", type=int, default=4, help="Number of forward calibration steps.")
    args = parser.parse_args()

    os.environ.pop("INKLING2_EPLB_PLAN", None)

    from nemo_automodel.components.config._arg_parser import parse_args_and_load_config
    from nemo_automodel.recipes.vlm.finetune import FinetuneRecipeForVLM

    overrides = ["--config", args.config]
    if args.dataset_path:
        overrides += ["--dataset.path_or_dataset", args.dataset_path]
    if args.model_path:
        overrides += [
            "--model.pretrained_model_name_or_path", args.model_path,
            "--processor.pretrained_model_name_or_path", args.model_path,
        ]
    cfg = parse_args_and_load_config(args.config, overrides)
    recipe = FinetuneRecipeForVLM(cfg)
    recipe.setup()

    rank = dist.get_rank() if dist.is_initialized() else 0
    ep_size = int(cfg.distributed.ep_size)
    model = recipe.model_parts[0]

    # Hook MoE gates to record routed expert counts per physical layer and per loop visit
    visit_counts: dict[str, list[np.ndarray]] = defaultdict(list)
    layer_visit_idx: dict[str, int] = defaultdict(int)
    handles = []

    def make_hook(layer_key: str, n_experts: int):
        def _hook(_mod, _inp, out):
            # Gate outputs (weights, indices, ...) or tensor indices
            indices = out[1] if isinstance(out, tuple) and len(out) >= 2 else out
            if not isinstance(indices, torch.Tensor):
                return
            flat = indices.detach().reshape(-1).to(torch.long)
            counts = torch.bincount(flat, minlength=n_experts)[:n_experts].to(torch.float64)
            if dist.is_initialized():
                dist.all_reduce(counts, op=dist.ReduceOp.SUM)
            v_idx = layer_visit_idx[layer_key]
            layer_visit_idx[layer_key] += 1
            arr = counts.cpu().numpy()
            if len(visit_counts[layer_key]) <= v_idx:
                visit_counts[layer_key].append(arr)
            else:
                visit_counts[layer_key][v_idx] += arr

        return _hook

    n_logical_experts = None
    for name, mod in model.named_modules():
        if name.endswith(".mlp.gate") or name.endswith(".moe.gate"):
            m = re.search(r"layers\.(\d+)\.", name)
            if not m:
                continue
            layer_key = m.group(1)
            n_exp = int(getattr(mod, "n_experts", getattr(mod, "num_experts", 128)))
            n_logical_experts = n_exp
            handles.append(mod.register_forward_hook(make_hook(layer_key, n_exp)))

    assert n_logical_experts is not None, "No MoE gate modules found on model."

    it = iter(recipe.train_dataloader)
    model.eval()
    with torch.no_grad():
        for step in range(args.steps):
            layer_visit_idx.clear()
            batch = next(it)
            batch = {k: v.to(recipe.dist_env.device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                model(**batch)
            if rank == 0:
                print(f"[CALIB] Completed step {step + 1}/{args.steps}", flush=True)

    for h in handles:
        h.remove()

    if rank == 0:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        extra_list = [int(x.strip()) for x in args.extra_slots.split(",") if x.strip()]
        layer_keys = sorted(visit_counts.keys(), key=int)

        for extra in extra_list:
            phy2log_map: dict[str, list[int]] = {}
            base_skews, plan_skews, local_hits = [], [], []
            for lk in layer_keys:
                vl = np.stack(visit_counts[lk], axis=0)
                base_s, _ = evaluate_plan(vl, list(range(n_logical_experts)), ep_size)
                if extra == 0:
                    plan = solve_loop_aware_v1(vl, ep_size=ep_size)
                else:
                    plan = solve_loop_aware_v2(vl, extra_slots=extra, ep_size=ep_size)
                plan_s, hit = evaluate_plan(vl, plan, ep_size)
                phy2log_map[lk] = plan
                base_skews.append(base_s)
                plan_skews.append(plan_s)
                local_hits.append(hit)

            ver = 1 if extra == 0 else 2
            payload = {
                "version": ver,
                "ep_size": ep_size,
                "num_logical_experts": n_logical_experts,
                "num_physical_experts": n_logical_experts + extra,
                "baseline_ep_skew_mean": float(np.mean(base_skews)),
                "planned_ep_skew_mean": float(np.mean(plan_skews)),
                "planned_local_hit_pct": float(np.mean(local_hits)),
                "phy2log": phy2log_map,
            }
            fname = f"{args.tag}_ep{ep_size}_v{ver}_r{extra}.json"
            out_path = out_dir / fname
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(
                f"[SAVED] {out_path} | skew {payload['baseline_ep_skew_mean']:.3f}x -> "
                f"{payload['planned_ep_skew_mean']:.3f}x | local_hit={payload['planned_local_hit_pct']:.1f}%",
                flush=True,
            )

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
