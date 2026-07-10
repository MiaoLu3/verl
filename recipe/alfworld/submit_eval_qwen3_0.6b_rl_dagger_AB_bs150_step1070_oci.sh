#!/bin/bash
# =============================================================================
# Eval the final ckpt of the 8-GPU dagger-AB RL chain (job 4192310).
# Source ckpt: agent_loop_qwen3_0.6b_rl_with_think_dagger_AB_bs150_oci/global_step_1070
#   merged FSDP -> HF at: checkpoints/merged_hf/dagger_AB_bs150_step1070
# Same eval setup as submit_eval_qwen3_0.6b_sft_A_v1.sh (valid_seen, single
# trajectory per game, temperature=0.4) so numbers are directly comparable to
# the SFT pass@1 line.
# =============================================================================

#SBATCH --job-name=alfworld-eval-qwen3-0.6b-rl-dagger-AB-step1070-n8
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

echo "=============================================="
echo "ALFWorld eval -- RL dagger-AB step 1070 (8GPU chain final)"
echo "Job ID:     ${SLURM_JOB_ID}"
echo "Node:       ${SLURMD_NODENAME}"
echo "GPUs:       ${SLURM_GPUS_ON_NODE:-unknown}"
echo "=============================================="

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

CKPT_PATH="${UPSTREAM_VERL}/checkpoints/merged_hf/dagger_AB_bs150_step1070"

TS="$(date +%Y%m%d_%H%M%S)"
DUMP_DIR="${UPSTREAM_VERL}/trajectories/eval_rl_dagger_AB_step1070_n8_${SLURM_JOB_ID}_${TS}"
RESULTS_DIR="${UPSTREAM_VERL}/results/eval_rl_dagger_AB_step1070_n8_${SLURM_JOB_ID}"
mkdir -p "${DUMP_DIR}" "${RESULTS_DIR}"
echo "Dump dir:    ${DUMP_DIR}"
echo "Results dir: ${RESULTS_DIR}"
echo "Ckpt path:   ${CKPT_PATH}"

[ -f "${CKPT_PATH}/model.safetensors" ] || { echo "ERROR: ckpt missing: ${CKPT_PATH}"; exit 1; }

rm -f /tmp/rl-colocate-zmq-GPU-*.sock 2>/dev/null || true
ray stop --force 2>&1 | tail -5 || true
rm -rf /tmp/ray 2>/dev/null || true

python -c "import verl; print('verl', verl.__file__)"
python -c "from recipe.alfworld.eval_standalone import parse_args; print('eval_standalone OK')"
python -c "from transformers import AutoTokenizer, AutoConfig; AutoConfig.from_pretrained('${CKPT_PATH}'); AutoTokenizer.from_pretrained('${CKPT_PATH}'); print('ckpt loadable OK')"

T_START=$(date +%s)

EVAL_ROLLOUTS=8

python -m recipe.alfworld.eval_standalone \
    --model_path "${CKPT_PATH}" \
    --tp 1 \
    --max_model_len 16384 \
    --gpu_memory_utilization 0.85 \
    --enforce_eager --dtype bfloat16 \
    --alf_config_path "${ALFWORLD_RECIPE}/config_tw.yaml" \
    --split valid_seen \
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
T_END=$(date +%s)
ELAPSED=$((T_END - T_START))

echo "=============================================="
echo "Wall time: ${ELAPSED}s ($((ELAPSED / 60))m)"
echo "Dump dir: ${DUMP_DIR}"
JSONL_COUNT=$(find "${DUMP_DIR}" -name '*.jsonl' 2>/dev/null | wc -l)
echo "JSONL trajectory count: ${JSONL_COUNT}"
echo "Eval exit code: ${EVAL_EXIT}"
echo "=============================================="

if [ "${EVAL_EXIT}" -ne 0 ]; then
    exit ${EVAL_EXIT}
fi

RESULT_JSON="${RESULTS_DIR}/result.json"
echo "[pass@k] -> ${RESULT_JSON}"
python -m recipe.alfworld.compute_pass_at_k \
    --dump_dir "${DUMP_DIR}" \
    --rollouts_per_game ${EVAL_ROLLOUTS} \
    --out_json "${RESULT_JSON}"

cat "${RESULT_JSON}" 2>/dev/null || true
exit 0
