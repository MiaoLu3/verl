#!/bin/bash
# Per-epoch eval for S35x64 kinf k-ablation (Aplus prefix; 6 variants × 8 ckpts).
# 2 GPUs, 2 lanes (one per GPU), n=4 rollouts/game on valid_seen.
# Idempotent: skips (variant,step) if per-run result JSON already exists.

#SBATCH --job-name=eval35
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#SBATCH -A nvr_lpr_agentic
#SBATCH -p interactive
#SBATCH -N 1
#SBATCH -G 2
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --time=04:00:00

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

SCHEME=S35x64
PREFIX=kinf_v1
SFX=Aplus
RESULTS_ROOT=${UPSTREAM}/results/${SCHEME}_kinf_epoch_eval_n4_seen
MERGED_ROOT=${UPSTREAM}/checkpoints/merged_hf_epochs
mkdir -p "${RESULTS_ROOT}" "${MERGED_ROOT}"

# 6 variants × 8 epochs = 48 ckpts. Split 24/24 across lanes.
LANE0=(
  "filterA 18" "filterA 36" "filterA 54" "filterA 72"
  "filterA 90" "filterA 108" "filterA 126" "filterA 144"
  "k1_keep 9" "k1_keep 18" "k1_keep 27" "k1_keep 36"
  "k1_keep 45" "k1_keep 54" "k1_keep 63" "k1_keep 72"
  "k3_keep 15" "k3_keep 30" "k3_keep 45" "k3_keep 60"
  "k3_keep 75" "k3_keep 90" "k3_keep 105" "k3_keep 120"
)
LANE1=(
  "filterB 9" "filterB 18" "filterB 27" "filterB 36"
  "filterB 45" "filterB 54" "filterB 63" "filterB 72"
  "k5_keep 19" "k5_keep 38" "k5_keep 57" "k5_keep 76"
  "k5_keep 95" "k5_keep 114" "k5_keep 133" "k5_keep 152"
  "kinf_lt16k 23" "kinf_lt16k 46" "kinf_lt16k 69" "kinf_lt16k 92"
  "kinf_lt16k 115" "kinf_lt16k 138" "kinf_lt16k 161" "kinf_lt16k 184"
)

eval_one() {
    local GPU=$1
    local VARIANT=$2
    local STEP=$3
    local EXP_TAG="${PREFIX}_${VARIANT}_${SFX}"
    local SFT_CKPT="${UPSTREAM}/checkpoints/sft/qwen3_0.6b_${EXP_TAG}/global_step_${STEP}"
    local MERGED="${MERGED_ROOT}/qwen3_0.6b_sft_${EXP_TAG}_step${STEP}"
    local RES="${RESULTS_ROOT}/${VARIANT}_step${STEP}.json"
    local TS=$(date +%Y%m%d_%H%M%S)
    local DUMP="${UPSTREAM}/trajectories/eval_epochs/${EXP_TAG}_step${STEP}_n4_${SLURM_JOB_ID:-local}_${TS}"

    if [ -f "${RES}" ]; then
        echo "[lane${GPU} ${VARIANT}@${STEP}] SKIP -- result exists"
        return 0
    fi
    if [ ! -d "${SFT_CKPT}" ]; then
        echo "[lane${GPU} ${VARIANT}@${STEP}] SKIP -- sft ckpt missing"
        return 0
    fi

    echo "============================================"
    echo "[lane${GPU} ${VARIANT}@${STEP}] start"
    echo "  sft=${SFT_CKPT}"
    echo "  merged=${MERGED}"
    echo "  out=${RES}"
    echo "============================================"

    if [ ! -f "${MERGED}/config.json" ]; then
        rm -rf "${MERGED}"
        CUDA_VISIBLE_DEVICES=${GPU} \
        python -m verl.model_merger merge --backend fsdp \
            --local_dir "${SFT_CKPT}" \
            --target_dir "${MERGED}" \
            --use_cpu_initialization
    fi

    mkdir -p "${DUMP}"
    CUDA_VISIBLE_DEVICES=${GPU} \
    RAY_TMPDIR=/tmp/ray_lane${GPU}_${SLURM_JOB_ID:-local} \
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
        --dump_dir "${DUMP}" --rollouts_per_game 4 --num_cpus 12

    python -m recipe.alfworld.compute_pass_at_k \
        --dump_dir "${DUMP}" --rollouts_per_game 4 --out_json "${RES}"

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

    echo "---> [lane${GPU} ${VARIANT}@${STEP}] DONE"
}

run_lane() {
    local GPU=$1; shift
    local pairs=("$@")
    for pair in "${pairs[@]}"; do
        local V=$(echo $pair | awk '{print $1}')
        local S=$(echo $pair | awk '{print $2}')
        eval_one ${GPU} ${V} ${S} || echo "[lane${GPU} ${V}@${S}] FAILED, continuing"
    done
    echo "[lane${GPU}] finished all pairs"
}

run_lane 0 "${LANE0[@]}" 2>&1 | awk '{print "[L0] " $0}' &
P0=$!
run_lane 1 "${LANE1[@]}" 2>&1 | awk '{print "[L1] " $0}' &
P1=$!
wait $P0 $P1

echo ""
echo "==============================="
echo "Summary (${RESULTS_ROOT}):"
echo "==============================="
python3 - <<EOF
import json, glob, os
rows=[]
for f in sorted(glob.glob('${RESULTS_ROOT}/*.json')):
    try:
        d=json.load(open(f))
        o=d.get('overall',{})
        rows.append((d.get('variant','?'), d.get('step',-1),
                     o.get('pass@1',0), o.get('pass@2',0),
                     o.get('pass@3',0), o.get('pass@4',0)))
    except Exception as e:
        print(f'  bad {f}: {e}')
rows.sort(key=lambda r: (r[0], r[1]))
for v,s,p1,p2,p3,p4 in rows:
    print(f'  {v:<14} step={s:>4}  p@1={p1:.4f}  p@2={p2:.4f}  p@3={p3:.4f}  p@4={p4:.4f}')
print(f'total: {len(rows)} ckpts')
EOF
exit 0
