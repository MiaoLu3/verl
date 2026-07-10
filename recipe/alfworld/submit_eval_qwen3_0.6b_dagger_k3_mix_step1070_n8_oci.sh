#!/bin/bash
# Eval DAgger-mix RL chain step 1070 (= end of 5 epochs).
# Source: test_S35x64_A_turnlevel_plus_dagger_k3_explode_bs128_ep8_lr5e-5_v1/global_step_1070
# Merge FSDP -> HF in-job if needed; n=8 on valid_seen + valid_unseen.

#SBATCH --job-name=alfworld-eval-qwen3_0.6b_dagger_k3_mix_step1070-n8
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#SBATCH -A nvr_lpr_agentic
#SBATCH -p interactive
#SBATCH -N 1
#SBATCH -G 1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=3:00:00

set -eo pipefail

source ~/.bashrc
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /lustre/fs1/portfolios/nvr/projects/nvr_lpr_agentic/users/miaol/conda_envs/verl-agent
set -u

UPSTREAM_VERL="/lustre/fs1/portfolios/nvr/projects/nvr_lpr_agentic/users/miaol/verl"
ALFWORLD_RECIPE="${UPSTREAM_VERL}/recipe/alfworld"
cd "${UPSTREAM_VERL}"

export PYTHONPATH="${UPSTREAM_VERL}:${PYTHONPATH:-}"
export HF_HOME=/lustre/fsw/portfolios/nvr/projects/nvr_lpr_agentic/users/miaol/.cache/huggingface
export ALFWORLD_DATA=${ALFWORLD_DATA:-/lustre/fs1/portfolios/nvr/projects/nvr_lpr_agentic/users/miaol/.cache/alfworld}
export PYTHONUNBUFFERED=1
export RAY_agent_register_timeout_ms=300000
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_USE_V1=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn

FSDP_CKPT="${UPSTREAM_VERL}/checkpoints/verl_agent_alfworld/test_S35x64_A_turnlevel_plus_dagger_k3_explode_bs128_ep8_lr5e-5_v1/global_step_1070/actor"
CKPT_PATH="${UPSTREAM_VERL}/checkpoints/merged_hf/dagger_k3_mix_step1070"
EXP_TAG="dagger_k3_mix_step1070"
TP=1
GPU_MEM_UTIL=0.85
EVAL_ROLLOUTS=8

if [ ! -f "${CKPT_PATH}/model.safetensors" ] && ! ls "${CKPT_PATH}"/model*.safetensors >/dev/null 2>&1; then
    echo "=============================================="
    echo "Merging FSDP -> HF: ${FSDP_CKPT} -> ${CKPT_PATH}"
    echo "=============================================="
    mkdir -p "${CKPT_PATH}"
    python -m verl.model_merger merge --backend fsdp \
        --local_dir "${FSDP_CKPT}" \
        --target_dir "${CKPT_PATH}" \
        --use_cpu_initialization
    [ -f "${CKPT_PATH}/model.safetensors" ] || ls "${CKPT_PATH}"/model*.safetensors >/dev/null 2>&1 || { echo "ERROR: merge failed"; exit 1; }
fi

run_eval() {
    local SPLIT=$1
    local TS="$(date +%Y%m%d_%H%M%S)"
    local DUMP_DIR="${UPSTREAM_VERL}/trajectories/eval_${EXP_TAG}_${SPLIT}_n8_${SLURM_JOB_ID}_${TS}"
    local RESULTS_DIR="${UPSTREAM_VERL}/results/eval_${EXP_TAG}_${SPLIT}_n8_${SLURM_JOB_ID}"
    mkdir -p "${DUMP_DIR}" "${RESULTS_DIR}"

    echo "=============================================="
    echo "[${SPLIT}] dump=${DUMP_DIR}"
    echo "=============================================="

    rm -f /tmp/rl-colocate-zmq-GPU-*.sock 2>/dev/null || true
    ray stop --force 2>&1 | tail -5 || true
    rm -rf /tmp/ray 2>/dev/null || true

    python -m recipe.alfworld.eval_standalone \
        --model_path "${CKPT_PATH}" \
        --tp ${TP} \
        --max_model_len 16384 \
        --gpu_memory_utilization ${GPU_MEM_UTIL} \
        --enforce_eager --dtype bfloat16 \
        --alf_config_path "${ALFWORLD_RECIPE}/config_tw.yaml" \
        --split ${SPLIT} \
        --pool_size 32 --concurrency 32 \
        --max_samples -1 \
        --seed_base 1042 \
        --history_length 0 --max_steps 50 \
        --prompt_length 4096 --response_length 12288 \
        --max_assistant_turns 50 --max_user_turns 50 \
        --max_tokens_per_turn 4096 \
        --temperature 0.4 --top_p 1.0 --top_k -1 \
        --dump_dir "${DUMP_DIR}" \
        --rollouts_per_game ${EVAL_ROLLOUTS} \
        --num_cpus 16

    local RC=$?
    if [ "${RC}" -ne 0 ]; then echo "[${SPLIT}] eval_standalone failed rc=${RC}"; return ${RC}; fi

    local RJ="${RESULTS_DIR}/result.json"
    python -m recipe.alfworld.compute_pass_at_k \
        --dump_dir "${DUMP_DIR}" \
        --rollouts_per_game ${EVAL_ROLLOUTS} \
        --out_json "${RJ}"
    cat "${RJ}" 2>/dev/null || true
}

run_eval valid_seen
run_eval valid_unseen
exit 0
