#!/bin/bash
# =============================================================================
# DAgger Phase 2 (cross-tokenizer) — OCI variant.
#
# Sibling of submit_dagger_phase2_teacher_label_oci.sh, but bridges across
# tokenizer families (e.g. Qwen2.5-0.5B student + Qwen3-8B teacher).
# Reads a Phase-1 student-rollout dump, decodes each student-visited
# prefix with the STUDENT tokenizer, re-encodes with the TEACHER
# tokenizer, generates the teacher's expert action, and emits a
# messages-format parquet (compatible with MultiTurnSFTDataset — i.e.
# Qwen2.5 SFT pipeline).
#
# Required overrides:
#   STUDENT_MODEL=/path/to/qwen2.5-or-other-family-student
#   TEACHER_MODEL=/path/to/qwen3_8b_rl_step570  (default below; check it exists)
#   STUDENT_RUN_DIR=/path/to/student_rollouts/dagger_<student_tag>_*
#
# Usage:
#   STUDENT_MODEL=/lustre/.../checkpoints/merged_hf/qwen2.5_0.5b_sft_S35x64_fwon8_prop_v1_A_1r_16ep_oci_v1 \
#   STUDENT_RUN_DIR=/lustre/.../student_rollouts/dagger_qwen2.5_0.5b_..._on_B_<jobid>_<ts> \
#   sbatch recipe/alfworld/submit_dagger_phase2_teacher_label_xtok_oci.sh
# =============================================================================

#SBATCH --job-name=dagger-p2-xtok-teacher-label-oci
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
echo "DAgger Phase 2 (cross-tokenizer): teacher-label student states  (OCI)"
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
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# ---- inputs / outputs ----
# STUDENT_MODEL: required (no default — we don't want to silently mismatch).
if [ -z "${STUDENT_MODEL:-}" ]; then
    echo "ERROR: STUDENT_MODEL must be set (path to the student ckpt that produced"
    echo "       the Phase-1 dump; used as tokenizer for prefix decoding)."
    echo "Example:"
    echo "  STUDENT_MODEL=${UPSTREAM_VERL}/checkpoints/merged_hf/qwen2.5_0.5b_sft_S35x64_fwon8_prop_v1_A_1r_16ep_oci_v1 \\"
    echo "    sbatch $0"
    exit 1
fi

# Auto-pick the newest Phase-1 dump if not overridden.
STUDENT_RUN_DIR="${STUDENT_RUN_DIR:-$(ls -dt ${UPSTREAM_VERL}/student_rollouts/dagger_*_on_B_* 2>/dev/null | head -1)}"
TEACHER_MODEL="${TEACHER_MODEL:-${UPSTREAM_VERL}/checkpoints/merged_hf/qwen3_8b_rl_step570}"
CKPT_STEP="${CKPT_STEP:-570}"
TAG="${TAG:-xtok}"

OUT_DIR="${UPSTREAM_VERL}/sft_data/dagger"
mkdir -p "${OUT_DIR}"
TS="$(date +%Y%m%d_%H%M%S)"
OUT_PARQUET="${OUT_DIR}/${TAG}_step${CKPT_STEP}_T0.4_${SLURM_JOB_ID:-local}_${TS}.parquet"

test -d "${STUDENT_RUN_DIR}"  || { echo "ERROR: student_run_dir missing: ${STUDENT_RUN_DIR}"; exit 1; }
test -d "${STUDENT_MODEL}"    || { echo "ERROR: student_model missing: ${STUDENT_MODEL}"; exit 1; }
if [ ! -d "${TEACHER_MODEL}" ]; then
    echo "ERROR: teacher_model missing: ${TEACHER_MODEL}"
    echo "  Either scp the ckpt to that path, or override:"
    echo "    TEACHER_MODEL=/path/to/local CKPT_STEP=<n> sbatch $0"
    exit 1
fi

N_TRAJ=$(find "${STUDENT_RUN_DIR}/by_task_type" -name '*.jsonl' 2>/dev/null | wc -l)
echo "[phase2-xtok] student_run_dir=${STUDENT_RUN_DIR}"
echo "[phase2-xtok] student trajectories found: ${N_TRAJ}"
echo "[phase2-xtok] student_model=${STUDENT_MODEL}"
echo "[phase2-xtok] teacher_model=${TEACHER_MODEL}  ckpt_step=${CKPT_STEP}"
echo "[phase2-xtok] out_parquet=${OUT_PARQUET}"

python -c "import verl; print(f'verl OK: {verl.__file__}')"
python -c "from recipe.alfworld.dagger_teacher_label_xtok import parse_args; print('dagger_teacher_label_xtok OK')"
python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('${STUDENT_MODEL}'); AutoTokenizer.from_pretrained('${TEACHER_MODEL}'); print('both tokenizers loadable OK')"

echo "=============================================="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
echo "=============================================="

cleanup_runtime() {
    rm -f /tmp/rl-colocate-zmq-GPU-*.sock 2>/dev/null || true
    rm -rf /tmp/ray 2>/dev/null || true
}
cleanup_runtime

# ---- run labeler ----
python -m recipe.alfworld.dagger_teacher_label_xtok \
    --student_run_dir "${STUDENT_RUN_DIR}" \
    --student_model   "${STUDENT_MODEL}" \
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
echo "DAgger Phase 2 xtok (OCI) exited with code ${EXIT_CODE}"
echo "Output parquet : ${OUT_PARQUET}"
echo "Manifest       : ${OUT_PARQUET%.parquet}.manifest.json"
echo "=============================================="
exit ${EXIT_CODE}
