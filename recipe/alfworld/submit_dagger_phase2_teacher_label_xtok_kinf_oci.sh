#!/bin/bash
# =============================================================================
# DAgger Phase 2 (cross-tokenizer, k-unbounded) — OCI variant.
#
# Sibling of submit_dagger_phase2_teacher_label_xtok_oci.sh, but runs the
# kinf labeler (`dagger_teacher_label_xtok_kinf.py`) — teacher rolls out
# until env done / drop / k_max per state, and per-step segment offsets
# are dumped so we can post-hoc truncate to any target k via
# `dagger_truncate_kinf_to_k.py`.
#
# Required overrides:
#   STUDENT_MODEL=/path/to/student-tokenizer-checkpoint
#   STUDENT_RUN_DIR=/path/to/student_rollouts/...
#   TEACHER_MODEL=/path/to/qwen3_8b_rl_step570  (default below)
#
# Optional:
#   K_MAX=50                   hard upper bound on teacher steps per state
#   MAX_ASSISTANT_TURNS=50     global per-game turn budget cap
#   MAX_STATES=-1              if >0, smoke-test with first N states only
#   TAG=newSFTAturn_kinf       output filename tag
#   CONCURRENCY=32             vLLM concurrency
#
# Usage:
#   STUDENT_MODEL=/lustre/.../merged_hf/qwen3_0.6b_sft_S35x64_A_turnlevel_bs128_ep8_lr5e-5_v1 \
#   STUDENT_RUN_DIR=/lustre/.../student_rollouts/phase1_qwen3_0.6b_new_sftA_turnlevel_on_B_seed1042 \
#   sbatch recipe/alfworld/submit_dagger_phase2_teacher_label_xtok_kinf_oci.sh
# =============================================================================

#SBATCH --job-name=dagger-p2-xtok-kinf-teacher-label-oci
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
echo "DAgger Phase 2 xtok-kinf (OCI)"
echo "Job ID:     ${SLURM_JOB_ID:-local}"
echo "Node:       ${SLURMD_NODENAME:-local}"
echo "GPUs:       ${SLURM_GPUS_ON_NODE:-unknown}"
echo "=============================================="

source ~/.bashrc
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /lustre/fs1/portfolios/nvr/projects/nvr_lpr_agentic/users/miaol/conda_envs/verl-agent
set -u

UPSTREAM_VERL="/lustre/fs1/portfolios/nvr/projects/nvr_lpr_agentic/users/miaol/verl"
cd "${UPSTREAM_VERL}"

export PYTHONPATH="${UPSTREAM_VERL}:${PYTHONPATH:-}"
export HF_HOME=/lustre/fsw/portfolios/nvr/projects/nvr_lpr_agentic/users/miaol/.cache/huggingface
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=true
export VLLM_USE_V1=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# ---- inputs / outputs ----
if [ -z "${STUDENT_MODEL:-}" ]; then
    echo "ERROR: STUDENT_MODEL must be set."
    echo "  e.g. STUDENT_MODEL=${UPSTREAM_VERL}/checkpoints/merged_hf/qwen3_0.6b_sft_S35x64_A_turnlevel_bs128_ep8_lr5e-5_v1"
    exit 1
fi
if [ -z "${STUDENT_RUN_DIR:-}" ]; then
    echo "ERROR: STUDENT_RUN_DIR must be set."
    echo "  e.g. STUDENT_RUN_DIR=${UPSTREAM_VERL}/student_rollouts/phase1_qwen3_0.6b_new_sftA_turnlevel_on_B_seed1042"
    exit 1
fi

TEACHER_MODEL="${TEACHER_MODEL:-${UPSTREAM_VERL}/checkpoints/merged_hf/qwen3_8b_rl_step570}"
CKPT_STEP="${CKPT_STEP:-570}"
K_MAX="${K_MAX:-50}"
MAX_ASSISTANT_TURNS="${MAX_ASSISTANT_TURNS:-50}"
MAX_STATES="${MAX_STATES:--1}"
CONCURRENCY="${CONCURRENCY:-32}"
TAG="${TAG:-newSFTAturn_kinf}"

OUT_DIR="${UPSTREAM_VERL}/sft_data/dagger"
mkdir -p "${OUT_DIR}"
TS="$(date +%Y%m%d_%H%M%S)"
OUT_PARQUET="${OUT_DIR}/${TAG}_kmax${K_MAX}_step${CKPT_STEP}_T0.4_${SLURM_JOB_ID:-local}_${TS}.parquet"

test -d "${STUDENT_RUN_DIR}" || { echo "ERROR: student_run_dir missing: ${STUDENT_RUN_DIR}"; exit 1; }
test -d "${STUDENT_MODEL}"   || { echo "ERROR: student_model missing: ${STUDENT_MODEL}"; exit 1; }
test -d "${TEACHER_MODEL}"   || { echo "ERROR: teacher_model missing: ${TEACHER_MODEL}"; exit 1; }

N_TRAJ=$(find "${STUDENT_RUN_DIR}/by_task_type" -name '*.jsonl' 2>/dev/null | wc -l)
echo "[kinf] student_run_dir=${STUDENT_RUN_DIR}  (${N_TRAJ} trajectories)"
echo "[kinf] student_model=${STUDENT_MODEL}"
echo "[kinf] teacher_model=${TEACHER_MODEL}  ckpt_step=${CKPT_STEP}"
echo "[kinf] k_max=${K_MAX}  max_assistant_turns=${MAX_ASSISTANT_TURNS}  max_states=${MAX_STATES}"
echo "[kinf] out_parquet=${OUT_PARQUET}"

python -c "import verl; print(f'verl OK: {verl.__file__}')"
python -c "from recipe.alfworld.dagger_teacher_label_xtok_kinf import parse_args; print('dagger_teacher_label_xtok_kinf OK')"
python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('${STUDENT_MODEL}'); AutoTokenizer.from_pretrained('${TEACHER_MODEL}'); print('both tokenizers loadable OK')"

echo "=============================================="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
echo "=============================================="

cleanup_runtime() {
    rm -f /tmp/rl-colocate-zmq-GPU-*.sock 2>/dev/null || true
    rm -rf /tmp/ray 2>/dev/null || true
}
cleanup_runtime

python -m recipe.alfworld.dagger_teacher_label_xtok_kinf \
    --student_run_dir "${STUDENT_RUN_DIR}" \
    --student_model   "${STUDENT_MODEL}" \
    --teacher_model   "${TEACHER_MODEL}" \
    --alf_config_path "${UPSTREAM_VERL}/recipe/alfworld/config_tw.yaml" \
    --ckpt_step       "${CKPT_STEP}" \
    --out_parquet     "${OUT_PARQUET}" \
    --k_max               "${K_MAX}" \
    --max_assistant_turns "${MAX_ASSISTANT_TURNS}" \
    --max_states          "${MAX_STATES}" \
    --keep all \
    --tp 4 \
    --max_model_len 24576 \
    --gpu_memory_utilization 0.85 \
    --enforce_eager --dtype bfloat16 \
    --concurrency "${CONCURRENCY}" \
    --temperature 0.4 --top_p 1.0 --top_k -1 \
    --max_tokens_per_turn 2048

EXIT_CODE=$?
echo "=============================================="
echo "DAgger Phase 2 xtok-kinf (OCI) exited with code ${EXIT_CODE}"
echo "Output parquet : ${OUT_PARQUET}"
echo "Manifest       : ${OUT_PARQUET%.parquet}.manifest.json"
echo "=============================================="
exit ${EXIT_CODE}
