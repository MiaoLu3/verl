#!/bin/bash
# Eval-only retry for failed kinf-v1-*_keep_Aplus jobs.
# Required env vars: CKPT_PATH, EXP_TAG, RESULTS_DIR
# Writes dagger_init_A_on_B.json into RESULTS_DIR (matches run_sft schema).

#SBATCH --job-name=alfworld-eval-kinf-Aplus-retry
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#SBATCH -A nvr_lpr_agentic
#SBATCH -p interactive
#SBATCH -N 1
#SBATCH -G 1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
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
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_USE_V1=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn

: "${CKPT_PATH:?CKPT_PATH required}"
: "${EXP_TAG:?EXP_TAG required}"
: "${RESULTS_DIR:?RESULTS_DIR required}"

mkdir -p "${RESULTS_DIR}"
TS="$(date +%Y%m%d_%H%M%S)"
DUMP_DIR="${UPSTREAM_VERL}/trajectories/qwen3_0.6b_sft_${EXP_TAG}_eval_${SLURM_JOB_ID:-local}_${TS}"
PER_RUN_RESULT="${RESULTS_DIR}/dagger_init_A_on_B.json"
mkdir -p "${DUMP_DIR}"

echo "CKPT_PATH = ${CKPT_PATH}"
echo "EXP_TAG   = ${EXP_TAG}"
echo "DUMP_DIR  = ${DUMP_DIR}"
echo "RESULT    = ${PER_RUN_RESULT}"

rm -f /tmp/rl-colocate-zmq-GPU-*.sock 2>/dev/null || true
ray stop --force 2>&1 | tail -5 || true
rm -rf /tmp/ray 2>/dev/null || true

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
    --rollouts_per_game 8 \
    --num_cpus 16

python -m recipe.alfworld.compute_pass_at_k \
    --dump_dir "${DUMP_DIR}" \
    --rollouts_per_game 8 \
    --out_json "${PER_RUN_RESULT}"

python -c "
import json
p = '${PER_RUN_RESULT}'
with open(p) as f: d = json.load(f)
d['exp_tag']        = '${EXP_TAG}'
d['merged_hf']      = '${CKPT_PATH}'
d['eval_dump_dir']  = '${DUMP_DIR}'
with open(p, 'w') as f: json.dump(d, f, indent=2)
print(f'[meta] annotated {p}')
"

echo "DONE  result=${PER_RUN_RESULT}"
