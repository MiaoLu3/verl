#!/bin/bash
# =============================================================================
# DAgger Phase 2: relabel student-visited states with the teacher's expert
# action — OCI variant.
#
# Reads a Phase-1 student-rollout dump and emits a single-turn SFT parquet
# whose rows are (student_state_prefix, teacher_action_at_that_state).
# Output schema matches PretokenizedSFTDataset.
#
# IMPORTANT — teacher ckpt:
#   The Marlowe baseline uses ``qwen3_8b_rl_step570`` (an 8B RL ckpt). That
#   model is NOT on OCI by default. Either:
#     (a) scp it from Marlowe to
#         ${UPSTREAM_VERL}/checkpoints/merged_hf/qwen3_8b_rl_step570 ,
#         OR
#     (b) override on submit:
#         TEACHER_MODEL=/path/to/local/teacher CKPT_STEP=<n> \
#             sbatch recipe/alfworld/submit_dagger_phase2_teacher_label_oci.sh
#   The fail-fast check below will refuse to start without a valid path.
#
# Usage:
#   sbatch recipe/alfworld/submit_dagger_phase2_teacher_label_oci.sh
# =============================================================================

#SBATCH --job-name=dagger-p2-teacher-label-qwen3-8b-step570-oci
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#SBATCH -A nvr_lpr_agentic
#SBATCH -p interactive
#SBATCH -N 1
#SBATCH -G 4
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --time=02:00:00

set -eo pipefail

echo "=============================================="
echo "DAgger Phase 2: teacher-label student states  (OCI)"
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
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=true
export VLLM_USE_V1=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
# OCI HF Hub 429 mitigation: model is fully cached so force offline lookups
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# ---- inputs / outputs ----
# Auto-pick the newest Phase-1 dump if not overridden. Override with:
#   STUDENT_RUN_DIR=/path sbatch ...
STUDENT_RUN_DIR="${STUDENT_RUN_DIR:-$(ls -dt ${UPSTREAM_VERL}/student_rollouts/dagger_qwen3_0.6b_S35x64_A_1r_16ep_on_B_* 2>/dev/null | head -1)}"
TEACHER_MODEL="${TEACHER_MODEL:-${UPSTREAM_VERL}/checkpoints/merged_hf/qwen3_8b_rl_step570}"
CKPT_STEP="${CKPT_STEP:-570}"

OUT_DIR="${UPSTREAM_VERL}/sft_data/dagger"
mkdir -p "${OUT_DIR}"
TS="$(date +%Y%m%d_%H%M%S)"
OUT_PARQUET="${OUT_DIR}/qwen3_0.6b_A_1r_16ep_on_B_step${CKPT_STEP}_T0.4_${SLURM_JOB_ID:-local}_${TS}.parquet"

test -d "${STUDENT_RUN_DIR}"  || { echo "ERROR: student_run_dir missing: ${STUDENT_RUN_DIR}"; exit 1; }
if [ ! -d "${TEACHER_MODEL}" ]; then
    echo "ERROR: teacher_model missing: ${TEACHER_MODEL}"
    echo "  Either scp the ckpt to that path, or override:"
    echo "    TEACHER_MODEL=/path/to/local CKPT_STEP=<n> sbatch $0"
    exit 1
fi

# How many student JSONLs are there?
N_TRAJ=$(find "${STUDENT_RUN_DIR}/by_task_type" -name '*.jsonl' 2>/dev/null | wc -l)
echo "[phase2] student_run_dir=${STUDENT_RUN_DIR}"
echo "[phase2] student trajectories found: ${N_TRAJ}"
echo "[phase2] teacher_model=${TEACHER_MODEL}  ckpt_step=${CKPT_STEP}"
echo "[phase2] out_parquet=${OUT_PARQUET}"

python -c "import verl; print(f'verl OK: {verl.__file__}')"
python -c "from recipe.alfworld.dagger_teacher_label import parse_args; print('dagger_teacher_label OK')"

echo "=============================================="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
echo "=============================================="

cleanup_runtime() {
    rm -f /tmp/rl-colocate-zmq-GPU-*.sock 2>/dev/null || true
    rm -rf /tmp/ray 2>/dev/null || true
}
cleanup_runtime

# ---- run labeler ----
python -m recipe.alfworld.dagger_teacher_label \
    --student_run_dir "${STUDENT_RUN_DIR}" \
    --teacher_model   "${TEACHER_MODEL}" \
    --ckpt_step       "${CKPT_STEP}" \
    --out_parquet     "${OUT_PARQUET}" \
    --keep all \
    --tp 4 \
    --max_model_len 16384 \
    --gpu_memory_utilization 0.85 \
    --enforce_eager --dtype bfloat16 \
    --concurrency 32 \
    --temperature 0.4 --top_p 1.0 --top_k -1 \
    --max_tokens_per_turn 4096

EXIT_CODE=$?
echo "=============================================="
echo "DAgger Phase 2 (OCI) exited with code ${EXIT_CODE}"
echo "Output parquet : ${OUT_PARQUET}"
echo "Manifest       : ${OUT_PARQUET%.parquet}.manifest.json"
echo "=============================================="
exit ${EXIT_CODE}
