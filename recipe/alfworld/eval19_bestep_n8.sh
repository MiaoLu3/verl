#!/bin/bash
# Re-eval the BEST-epoch ckpt of each S19x128 kinf variant with n=8 (valid_seen).
# Serial within one job; idempotent (skip if result.json exists).

#SBATCH --job-name=eval19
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

SCHEME=S19x128
PREFIX=S19x128_r90_kinf_v1
SFX=BCplus
RESULTS_ROOT=${UPSTREAM}/results/${SCHEME}_kinf_bestep_n8_seen
MERGED_ROOT=${UPSTREAM}/checkpoints/merged_hf_epochs
mkdir -p "${RESULTS_ROOT}"

# Best-of-8-epoch ckpts on valid_seen pass@1 (n=4):
#   filterA    ep8 step88  .868
#   filterB    ep8 step72  .863
#   k1_keep    ep8 step72  .873
#   k3_keep    ep8 step88  .879
#   k5_keep    ep8 step104 .882
#   kinf_lt16k ep8 step112 .863
CKPTS=(
  "filterA 88"
  "filterB 72"
  "k1_keep 72"
  "k3_keep 88"
  "k5_keep 104"
  "kinf_lt16k 112"
)

eval_one() {
    local VARIANT=$1
    local STEP=$2
    local EXP_TAG="${PREFIX}_${VARIANT}_${SFX}"
    local SFT_CKPT="${UPSTREAM}/checkpoints/sft/qwen3_0.6b_${EXP_TAG}/global_step_${STEP}"
    local MERGED="${MERGED_ROOT}/qwen3_0.6b_sft_${EXP_TAG}_step${STEP}"
    local RES="${RESULTS_ROOT}/${VARIANT}_step${STEP}.json"
    local TS=$(date +%Y%m%d_%H%M%S)
    local DUMP="${UPSTREAM}/trajectories/eval_bestep_n8/${EXP_TAG}_step${STEP}_n8_${SLURM_JOB_ID:-local}_${TS}"

    if [ -f "${RES}" ]; then
        echo "[${VARIANT}@${STEP}] SKIP -- result exists"
        return 0
    fi
    if [ ! -d "${SFT_CKPT}" ]; then
        echo "[${VARIANT}@${STEP}] SKIP -- sft ckpt missing"
        return 0
    fi

    echo "============================================"
    echo "[${VARIANT}@${STEP}] start  n=8"
    echo "  sft=${SFT_CKPT}"
    echo "  merged=${MERGED}"
    echo "  out=${RES}"
    echo "============================================"

    if [ ! -f "${MERGED}/config.json" ]; then
        rm -rf "${MERGED}"
        python -m verl.model_merger merge --backend fsdp \
            --local_dir "${SFT_CKPT}" \
            --target_dir "${MERGED}" \
            --use_cpu_initialization
    fi

    mkdir -p "${DUMP}"
    python -m recipe.alfworld.eval_standalone \
        --model_path "${MERGED}" \
        --tp 1 --max_model_len 16384 \
        --gpu_memory_utilization 0.85 \
        --enforce_eager --dtype bfloat16 \
        --alf_config_path "${ALF}/config_tw.yaml" \
        --split valid_seen \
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
d['exp_tag']='${EXP_TAG}'
d['variant']='${VARIANT}'
d['step']=${STEP}
d['merged_hf']='${MERGED}'
d['eval_dump_dir']='${DUMP}'
json.dump(d, open(p,'w'), indent=2)
print(f'[meta] annotated {p}')"

    echo "---> [${VARIANT}@${STEP}] DONE"
}

for pair in "${CKPTS[@]}"; do
    V=$(echo $pair | awk '{print $1}')
    S=$(echo $pair | awk '{print $2}')
    eval_one $V $S || echo "[${V}@${S}] FAILED, continuing"
done

echo ""
echo "==============================="
echo "Summary n=8 best-ep (${RESULTS_ROOT}):"
echo "==============================="
python3 - <<EOF
import json, glob, os
rows=[]
for f in sorted(glob.glob('${RESULTS_ROOT}/*.json')):
    d=json.load(open(f))
    o=d.get('overall',{})
    rows.append((d.get('variant','?'), d.get('step',-1),
                 o.get('pass@1',0), o.get('pass@2',0),
                 o.get('pass@3',0), o.get('pass@4',0),
                 o.get('pass@5',0), o.get('pass@6',0),
                 o.get('pass@7',0), o.get('pass@8',0)))
rows.sort()
for v,s,p1,p2,p3,p4,p5,p6,p7,p8 in rows:
    print(f'  {v:<12} step={s:>4}  p@1={p1:.4f}  p@4={p4:.4f}  p@8={p8:.4f}')
print(f'total: {len(rows)} ckpts')
EOF
exit 0
