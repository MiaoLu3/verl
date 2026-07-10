#!/bin/bash
# =============================================================================
# DAgger pipeline (Phases 1+2+3 + explode-to-turn-level) for Qwen3-0.6B on
# S70x32 splits. Outputs an exploded turn-level parquet ready for two
# separate Phase-4 SFT jobs (from-A-init OR from-base-mix-with-A).
#
# Defaults targeted at S70x32 finer-grain experiments:
#   INIT_CKPT       SFT-A x32 (job 4185344's merged_hf)
#   FILTER_JSON     S70x32 part B (32 games)
#   TARGET_TOKENS   75211 (B_turnlevel response_loss_ones sum)
#   K_TEACHER_STEPS 3
#
# Output: /sft_data/dagger/${EXP_TAG}_p3_explode_turnlevel.parquet
# =============================================================================

#SBATCH --job-name=alfworld-dagger-pipe-qwen3-S70x32-2step-oci
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#SBATCH -A nvr_lpr_agentic
#SBATCH -p interactive
#SBATCH -N 1
#SBATCH -G 4
#SBATCH --cpus-per-task=32
#SBATCH --mem=720G
#SBATCH --time=04:00:00

set -eo pipefail

echo "=============================================="
echo "DAgger pipeline (P1+P2+P3+explode) Qwen3-0.6B S70x32  (OCI)"
echo "Job ID:     ${SLURM_JOB_ID:-local}"
echo "Node:       ${SLURMD_NODENAME:-local}"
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
export TOKENIZERS_PARALLELISM=true
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export RAY_agent_register_timeout_ms=300000
export VLLM_USE_V1=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn

# ---- knobs (override via env) ----
INIT_CKPT="${INIT_CKPT:-${UPSTREAM_VERL}/checkpoints/merged_hf/qwen3_0.6b_sft_S70x32_A_turnlevel_bs64_ep8_lr5e-5_v1}"
TEACHER_MODEL="${TEACHER_MODEL:-${UPSTREAM_VERL}/checkpoints/merged_hf/qwen3_8b_rl_step570}"
TEACHER_CKPT_STEP="${TEACHER_CKPT_STEP:-570}"
FILTER_JSON="${FILTER_JSON:-${UPSTREAM_VERL}/sft_data/splits/S70x32_fwon8_prop_v1/B_gids.json}"
ALF_CONFIG_PATH="${ALF_CONFIG_PATH:-${ALFWORLD_RECIPE}/config_tw.yaml}"
TARGET_TOKENS="${TARGET_TOKENS:-75211}"

K_TEACHER_STEPS=${K_TEACHER_STEPS:-3}
KEEP=${KEEP:-all}
PHASE2_TP=${PHASE2_TP:-4}
PHASE2_CONCURRENCY=${PHASE2_CONCURRENCY:-32}
PHASE2_MAX_MODEL_LEN=${PHASE2_MAX_MODEL_LEN:-16384}
PHASE2_MAX_TOKENS_PER_TURN=${PHASE2_MAX_TOKENS_PER_TURN:-4096}
ROLLOUT_TEMP=${ROLLOUT_TEMP:-0.4}
EVAL_POOL=${EVAL_POOL:-128}
EVAL_CONCURRENCY=${EVAL_CONCURRENCY:-256}
EVAL_NUM_CPUS=${EVAL_NUM_CPUS:-32}
PHASE3_SEED=${PHASE3_SEED:-42}
PHASE3_POLICY=${PHASE3_POLICY:-first_crossing}

EXP_TAG=${EXP_TAG:-qwen3_0.6b_dagger_S70x32_init_A_x32_on_B_x32_k3_v1}
TS="$(date +%Y%m%d_%H%M%S)"
JOB="${SLURM_JOB_ID:-local}"

PHASE1_DIR="${PHASE1_DIR:-${UPSTREAM_VERL}/student_rollouts/${EXP_TAG}_p1_${JOB}_${TS}}"
PHASE2_PARQUET="${UPSTREAM_VERL}/sft_data/dagger/${EXP_TAG}_p2_${JOB}_${TS}.parquet"
PHASE3_PARQUET="${UPSTREAM_VERL}/sft_data/dagger/${EXP_TAG}_p3_matched.parquet"
PHASE3_EXPLODE_PARQUET="${UPSTREAM_VERL}/sft_data/dagger/${EXP_TAG}_p3_explode_turnlevel.parquet"

echo "exp_tag             : ${EXP_TAG}"
echo "k_teacher_steps     : ${K_TEACHER_STEPS}"
echo "init_ckpt           : ${INIT_CKPT}"
echo "teacher_model       : ${TEACHER_MODEL}"
echo "filter_json         : ${FILTER_JSON}"
echo "target_tokens       : ${TARGET_TOKENS}"
echo "phase1_dir          : ${PHASE1_DIR}"
echo "phase2_parquet      : ${PHASE2_PARQUET}"
echo "phase3_parquet      : ${PHASE3_PARQUET}"
echo "phase3_explode      : ${PHASE3_EXPLODE_PARQUET}"

# Preflight
python -c "import verl; assert verl.__file__.startswith('${UPSTREAM_VERL}/verl/'); print('verl OK')"
python -c "from recipe.alfworld.eval_standalone import parse_args; print('eval_standalone OK')"
python -c "from recipe.alfworld.dagger_teacher_label_xtok_2step import parse_args; print('dagger_teacher_label_xtok_2step OK')"
python -c "from recipe.alfworld.dagger_match_token_budget import main; print('dagger_match_token_budget OK')"
python -c "from recipe.alfworld.explode_to_turn_level import explode_row; print('explode_to_turn_level OK')"

test -d "${INIT_CKPT}"             || { echo "ERROR: INIT_CKPT missing: ${INIT_CKPT}"; exit 1; }
test -f "${INIT_CKPT}/model.safetensors" || { echo "ERROR: INIT_CKPT has no model.safetensors"; exit 1; }
test -d "${TEACHER_MODEL}"         || { echo "ERROR: TEACHER_MODEL missing: ${TEACHER_MODEL}"; exit 1; }
test -f "${FILTER_JSON}"           || { echo "ERROR: FILTER_JSON missing: ${FILTER_JSON}"; exit 1; }

cleanup_runtime() {
    rm -f /tmp/rl-colocate-zmq-GPU-*.sock 2>/dev/null || true
    ray stop --force 2>&1 | tail -5 || true
    rm -rf /tmp/ray 2>/dev/null || true
}
cleanup_runtime

# =============================================================================
# Phase 1: student rollout on B's 32 games
# =============================================================================
echo ""
echo "=============================================="
echo "[Phase 1] student rollouts: model=${INIT_CKPT##*/}  filter=${FILTER_JSON##*/}"
echo "=============================================="
if [ -d "${PHASE1_DIR}" ] && [ -n "$(ls -A "${PHASE1_DIR}/by_task_type" 2>/dev/null)" ]; then
    n_jsonls=$(find "${PHASE1_DIR}/by_task_type" -name "*.jsonl" 2>/dev/null | wc -l)
    echo "[Phase 1] reuse existing dir (${n_jsonls} rollout jsonls): ${PHASE1_DIR}"
else
    mkdir -p "${PHASE1_DIR}"
    python -m recipe.alfworld.eval_standalone \
        --model_path "${INIT_CKPT}" \
        --tp 1 \
        --max_model_len 16384 \
        --gpu_memory_utilization 0.85 \
        --enforce_eager --dtype bfloat16 \
        --alf_config_path "${ALF_CONFIG_PATH}" \
        --split train \
        --gamefile_filter_json "${FILTER_JSON}" \
        --pool_size ${EVAL_POOL} --concurrency ${EVAL_CONCURRENCY} \
        --max_samples -1 \
        --seed_base 1042 \
        --history_length 0 --max_steps 50 \
        --prompt_length 4096 --response_length 12288 \
        --max_assistant_turns 50 --max_user_turns 50 \
        --max_tokens_per_turn 4096 \
        --temperature ${ROLLOUT_TEMP} --top_p 1.0 --top_k -1 \
        --teacher_rollout_dir "${PHASE1_DIR}" \
        --rollouts_per_game 1 \
        --num_cpus ${EVAL_NUM_CPUS}
    cleanup_runtime
    echo "[Phase 1] done -> ${PHASE1_DIR}"
fi

# =============================================================================
# Phase 2: cross-tokenizer k-step teacher relabel
# =============================================================================
echo ""
echo "=============================================="
echo "[Phase 2] k-step teacher relabel: teacher=${TEACHER_MODEL##*/} k=${K_TEACHER_STEPS} tp=${PHASE2_TP}"
echo "=============================================="
python -m recipe.alfworld.dagger_teacher_label_xtok_2step \
    --student_run_dir "${PHASE1_DIR}" \
    --student_model   "${INIT_CKPT}" \
    --teacher_model   "${TEACHER_MODEL}" \
    --alf_config_path "${ALF_CONFIG_PATH}" \
    --ckpt_step       "${TEACHER_CKPT_STEP}" \
    --out_parquet     "${PHASE2_PARQUET}" \
    --k_teacher_steps "${K_TEACHER_STEPS}" \
    --keep ${KEEP} \
    --tp ${PHASE2_TP} \
    --max_model_len ${PHASE2_MAX_MODEL_LEN} \
    --gpu_memory_utilization 0.85 \
    --enforce_eager --dtype bfloat16 \
    --concurrency ${PHASE2_CONCURRENCY} \
    --pool_size ${PHASE2_CONCURRENCY} \
    --num_cpus ${EVAL_NUM_CPUS} \
    --temperature 0.4 --top_p 1.0 --top_k -1 \
    --max_tokens_per_turn ${PHASE2_MAX_TOKENS_PER_TURN}
cleanup_runtime
echo "[Phase 2] done -> ${PHASE2_PARQUET}"

# =============================================================================
# Phase 3: token-budget match
# =============================================================================
echo ""
echo "=============================================="
echo "[Phase 3] token-budget match  target=${TARGET_TOKENS}  seed=${PHASE3_SEED}  policy=${PHASE3_POLICY}"
echo "=============================================="
python -m recipe.alfworld.dagger_match_token_budget \
    --dagger_parquet "${PHASE2_PARQUET}" \
    --target_parquet "${PHASE2_PARQUET}" \
    --target_token_override "${TARGET_TOKENS}" \
    --out_parquet    "${PHASE3_PARQUET}" \
    --seed ${PHASE3_SEED} --match_policy ${PHASE3_POLICY}
echo "[Phase 3] done -> ${PHASE3_PARQUET}"

# =============================================================================
# Phase 3b: explode K-turn rows into per-turn rows (1 row per teacher action)
# =============================================================================
echo ""
echo "=============================================="
echo "[Phase 3b] explode -> per-turn rows"
echo "=============================================="
python -m recipe.alfworld.explode_to_turn_level \
    --in_parquets "${PHASE3_PARQUET}" \
    --out_parquet "${PHASE3_EXPLODE_PARQUET}"
echo "[Phase 3b] done -> ${PHASE3_EXPLODE_PARQUET}"

echo ""
echo "=============================================="
echo "ALL PHASES (1+2+3+explode) DONE for ${EXP_TAG}"
echo "  out: ${PHASE3_EXPLODE_PARQUET}"
echo "=============================================="
