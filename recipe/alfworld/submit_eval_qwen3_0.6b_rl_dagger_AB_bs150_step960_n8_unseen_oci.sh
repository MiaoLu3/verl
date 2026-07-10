#!/bin/bash
# Eval dagger-AB chain step 960 ckpt on valid_unseen, n=8.
# Companion to *_n8_oci.sh (which used valid_seen).

#SBATCH --job-name=alfworld-eval-qwen3-0.6b-rl-dagger-AB-step960-n8-unseen
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#SBATCH -A nvr_lpr_agentic
#SBATCH -p interactive
#SBATCH -N 1
#SBATCH -G 1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=2:00:00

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

CKPT_PATH="${UPSTREAM_VERL}/checkpoints/merged_hf/dagger_AB_bs150_step960"

TS="$(date +%Y%m%d_%H%M%S)"
DUMP_DIR="${UPSTREAM_VERL}/trajectories/eval_rl_dagger_AB_step960_n8_unseen_${SLURM_JOB_ID}_${TS}"
RESULTS_DIR="${UPSTREAM_VERL}/results/eval_rl_dagger_AB_step960_n8_unseen_${SLURM_JOB_ID}"
mkdir -p "${DUMP_DIR}" "${RESULTS_DIR}"

[ -f "${CKPT_PATH}/model.safetensors" ] || { echo "ERROR: ckpt missing: ${CKPT_PATH}"; exit 1; }

rm -f /tmp/rl-colocate-zmq-GPU-*.sock 2>/dev/null || true
ray stop --force 2>&1 | tail -5 || true
rm -rf /tmp/ray 2>/dev/null || true

EVAL_ROLLOUTS=8

python -m recipe.alfworld.eval_standalone \
    --model_path "${CKPT_PATH}" \
    --tp 1 \
    --max_model_len 16384 \
    --gpu_memory_utilization 0.85 \
    --enforce_eager --dtype bfloat16 \
    --alf_config_path "${ALFWORLD_RECIPE}/config_tw.yaml" \
    --split valid_unseen \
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

EVAL_EXIT=$?

if [ "${EVAL_EXIT}" -ne 0 ]; then exit ${EVAL_EXIT}; fi

RESULT_JSON="${RESULTS_DIR}/result.json"
python -m recipe.alfworld.compute_pass_at_k \
    --dump_dir "${DUMP_DIR}" \
    --rollouts_per_game ${EVAL_ROLLOUTS} \
    --out_json "${RESULT_JSON}"

cat "${RESULT_JSON}" 2>/dev/null || true
exit 0
