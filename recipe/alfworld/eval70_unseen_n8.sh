#!/bin/bash
# valid_unseen n=8 eval for S70x32 r=90 kinf variants (final-epoch merged_hf).
# Serial within one job; idempotent (skip if result.json exists).
# K=3 skipped per ablation plot scope.

#SBATCH --job-name=eval70u
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#SBATCH -A nvr_lpr_agentic
#SBATCH -p interactive
#SBATCH -N 1
#SBATCH -G 1
#SBATCH --cpus-per-task=16
#SBATCH --mem=240G
#SBATCH --time=03:00:00

set -eo pipefail
source ~/.bashrc
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /lustre/fs1/portfolios/nvr/projects/nvr_lpr_agentic/users/miaol/conda_envs/verl-agent
set -u

UPSTREAM=/lustre/fs1/portfolios/nvr/projects/nvr_lpr_agentic/users/miaol/verl
ALF=${UPSTREAM}/recipe/alfworld
cd ${UPSTREAM}

export PYTHONPATH="${UPSTREAM}:${PYTHONPATH:-}"
export HF_HOME=/lustre/fsw/portfolios/nvr/projects/nvr_lpr_agentic/users/miaol/.cache/huggingface
export ALFWORLD_DATA=${ALFWORLD_DATA:-/lustre/fs1/portfolios/nvr/projects/nvr_lpr_agentic/users/miaol/.cache/alfworld}
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=true
export VLLM_USE_V1=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export RAY_agent_register_timeout_ms=300000

RESULTS_ROOT=${UPSTREAM}/results/S70x32_r90_kinf_n8_unseen
MERGED_ROOT=${UPSTREAM}/checkpoints/merged_hf
mkdir -p "${RESULTS_ROOT}"

# Each entry: "<short_label> <merged_dir>"
CKPTS=(
  "k1_keep      qwen3_0.6b_sft_S70x32_r90_kinf_v1_k1_keep_BCplus"
  "k5_keep      qwen3_0.6b_sft_S70x32_r90_kinf_v1_k5_keep_BCplus"
  "kinf_lt16k   qwen3_0.6b_sft_S70x32_r90_kinf_v1_kinf_lt16k_BCplus"
  "filterA      qwen3_0.6b_sft_S70x32_r90_kinf_v1_filterA_BCplus"
)

eval_one() {
    local LABEL=$1
    local MERGED_NAME=$2
    local MERGED="${MERGED_ROOT}/${MERGED_NAME}"
    local RES="${RESULTS_ROOT}/${LABEL}.json"
    local TS=$(date +%Y%m%d_%H%M%S)
    local DUMP="${UPSTREAM}/trajectories/eval_n8_unseen/${MERGED_NAME}_${SLURM_JOB_ID:-local}_${TS}"

    if [ -f "${RES}" ]; then
        echo "[${LABEL}] SKIP -- result exists"
        return 0
    fi
    if [ ! -f "${MERGED}/config.json" ]; then
        echo "[${LABEL}] SKIP -- merged ckpt missing: ${MERGED}"
        return 0
    fi

    echo "============================================"
    echo "[${LABEL}] start  n=8 valid_unseen  merged=${MERGED_NAME}"
    echo "============================================"

    mkdir -p "${DUMP}"
    python -m recipe.alfworld.eval_standalone \
        --model_path "${MERGED}" \
        --tp 1 --max_model_len 16384 \
        --gpu_memory_utilization 0.85 \
        --enforce_eager --dtype bfloat16 \
        --alf_config_path "${ALF}/config_tw.yaml" \
        --split valid_unseen \
        --pool_size 32 --concurrency 32 \
        --max_samples -1 --seed_base 1042 \
        --history_length 0 --max_steps 50 \
        --prompt_length 4096 --response_length 12288 \
        --max_assistant_turns 50 --max_user_turns 50 \
        --max_tokens_per_turn 4096 \
        --temperature 0.4 --top_p 1.0 --top_k -1 \
        --dump_dir "${DUMP}" --rollouts_per_game 8 --num_cpus 12

    python -m recipe.alfworld.compute_pass_at_k \
        --dump_dir "${DUMP}" --rollouts_per_game 8 --out_json "${RES}"

    python -c "
import json
p='${RES}'
d=json.load(open(p))
d['variant']='${LABEL}'
d['merged_hf']='${MERGED}'
d['eval_dump_dir']='${DUMP}'
d['split']='valid_unseen'
json.dump(d, open(p,'w'), indent=2)
print(f'[meta] annotated {p}')"

    echo "---> [${LABEL}] DONE"
}

for pair in "${CKPTS[@]}"; do
    L=$(echo $pair | awk '{print $1}')
    M=$(echo $pair | awk '{print $2}')
    eval_one $L $M || echo "[${L}] FAILED, continuing"
done

echo ""
echo "==============================="
echo "Summary n=8 valid_unseen (${RESULTS_ROOT}):"
echo "==============================="
python3 - <<EOF
import json, glob
for f in sorted(glob.glob('${RESULTS_ROOT}/*.json')):
    d=json.load(open(f))
    o=d.get('overall',{})
    v=d.get('variant','?')
    print(f'  {v:<14}  p@1={o.get("pass@1",0):.4f}  p@4={o.get("pass@4",0):.4f}  p@8={o.get("pass@8",0):.4f}')
EOF
exit 0
