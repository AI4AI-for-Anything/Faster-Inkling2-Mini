#!/usr/bin/env bash
# Faster-Inkling2-Mini launcher for Inkling-2-Mini multimodal SFT on 4x B200 GPUs.
#
# Usage:
#   export MODEL_PATH=thinkingmachines/Inkling-2-Mini   # or local checkpoint path
#   export DATASET_PATH=/path/to/llava_ov15_arrow
#   export INKLING2_EPLB_PLAN=/path/to/ov_ep4_v2_r32.json
#   bash scripts/train_inkling2_sft.sh                  # defaults to 4gpu_eplb_v2_r32
#
# Profiles:
#   PROFILE=4gpu_eplb_v2_r32      (default, 4x B200 long-run recommended, 71,494 tok/s)
#   PROFILE=4gpu_eplb_v2_r48      (4x B200 peak throughput, 71,984 tok/s)
#   PROFILE=4gpu_eplb_v1          (4x B200 zero-extra-VRAM EPLB v1, 69,977 tok/s)
#   PROFILE=4gpu_mxfp8_native     (4x B200 zero-TE / zero-HybridEP pure PyTorch MXFP8, 64,400 tok/s)
#   REFERENCE=1                   (clears Faster-Inkling2-Mini env switches for upstream baseline)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

PROFILE="${PROFILE:-4gpu_eplb_v2_r32}"
MODEL_PATH="${MODEL_PATH:-thinkingmachines/Inkling-2-Mini}"
DATASET_PATH="${DATASET_PATH:?Set DATASET_PATH=/path/to/llava_ov15_arrow}"

if [[ "${REFERENCE:-0}" == "1" ]]; then
  unset INKLING2_VIT_VARLEN INKLING2_CUDA_MC INKLING2_MC_3WAY INKLING2_COALESCE_FP32_FSDP \
        INKLING2_SPLIT_KV_PROJ INKLING2_HYBRIDEP_NATIVE_PAD INKLING2_FUSED_ROUTER \
        INKLING2_FUSED_PROF_BWD INKLING2_SM100_MXFP8_DENSE INKLING2_SM100_MXFP8_MOE \
        INKLING2_LM_HEAD_MXFP8 INKLING2_EPLB_PLAN INKLING2_EPLB_PREFER_LOCAL \
        INKLING2_MOE_DISPATCH_CACHE_VISITS INKLING2_FAST_TORCH_EP INKLING2_SM100_MOE_PERMUTE \
        INKLING2_TORCH_EP_RECOMPUTE_CACHE INKLING2_ATTN_REPLAY_SKIP_FIRST || true
  export INKLING2_DISABLE_CUDA_KERNELS=1
  export INKLING2_DISABLE_CUDA_OPS=1
  export INKLING2_DISABLE_GLUON_ATTN=1
  NPROC="${NPROC:-4}"
  CONFIG="${CONFIG:-${REPO_ROOT}/configs/inkling2/inkling2_mini_sft_4gpu_bf16_baseline.yaml}"
else
  ENV_FILE="${REPO_ROOT}/scripts/configs/${PROFILE}.env"
  if [[ ! -f "${ENV_FILE}" ]]; then
    echo "Unknown PROFILE=${PROFILE}. Available profiles in scripts/configs/:" >&2
    ls -1 "${REPO_ROOT}/scripts/configs/" >&2
    exit 1
  fi
  # shellcheck disable=SC1090
  source "${ENV_FILE}"

  case "${PROFILE}" in
    4gpu_mxfp8_native)
      NPROC="${NPROC:-4}"
      CONFIG="${CONFIG:-${REPO_ROOT}/configs/inkling2/inkling2_mini_sft_4gpu_mxfp8_native.yaml}"
      ;;
    *)
      NPROC="${NPROC:-4}"
      CONFIG="${CONFIG:-${REPO_ROOT}/configs/inkling2/inkling2_mini_sft_4gpu_nvfp4.yaml}"
      ;;
  esac
fi

exec torchrun \
  --nproc_per_node="${NPROC}" \
  "${REPO_ROOT}/examples/vlm_finetune/finetune.py" \
  --config "${CONFIG}" \
  --model.pretrained_model_name_or_path "${MODEL_PATH}" \
  --processor.pretrained_model_name_or_path "${MODEL_PATH}" \
  --dataset.path_or_dataset "${DATASET_PATH}" \
  "$@"
