#!/bin/bash
# =============================================================================
# DAgger end-to-end pipeline (Phases 1→2→3→4) on OCI.
#
# Given an SFT-distilled student ckpt (e.g. SFT-A 16ep) and a teacher ckpt,
# this script runs the whole DAgger loop in one SLURM job:
#
#   Phase 1: student rollouts on a filtered game set (default: B's 64 games)
#   Phase 2: teacher relabel of every (state, expert_action) pair
#   Phase 3: token-budget match the dagger parquet to a reference parquet
#   Phase 4: continue-train the student on the matched parquet, merge, eval
#
# Resource sizing:
#   Phase 1:  1 GPU (tp=1)
#   Phase 2:  4 GPU (tp=4 for 8B teacher)
#   Phase 3:  CPU-only (~seconds)
#   Phase 4:  configurable; defaults to all 4 GPUs (FSDP) for fastest SFT
# We allocate 4 GPU for the whole 4h interactive window; phase 1 leaves 3 GPU
# idle for ~5 min, which is fine in this budget.
#
# Configurable env knobs (all optional):
#   INIT_CKPT          path to merged_hf student ckpt (DAgger Phase 1+4 init)
#   TEACHER_MODEL      path to merged_hf teacher ckpt (DAgger Phase 2)
#   FILTER_JSON        gamefile_id whitelist (Phase 1)
#   TARGET_PARQUET     parquet whose trainable_tokens is the Phase-3 target
#   EXP_TAG            unique tag used in all output names
#   EPOCHS BS NUM_GPUS_PHASE4 ...
#
# Usage:
#   sbatch recipe/alfworld/run_dagger_pipeline_qwen3_0.6b_oci.sh
# (override: INIT_CKPT=/path EXP_TAG=foo sbatch ...)
# =============================================================================

#SBATCH --job-name=alfworld-dagger-pipeline-qwen3-0.6b-oci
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
echo "DAgger end-to-end pipeline (Phases 1→4) on OCI"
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
export WANDB_ENTITY=miaolu-stanford-university
export WANDB_PROJECT=verl_agent_alfworld_sft
export RAY_agent_register_timeout_ms=300000
export VLLM_USE_V1=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn

# ---- knobs (override via env) ----
INIT_CKPT="${INIT_CKPT:-${UPSTREAM_VERL}/checkpoints/merged_hf/qwen3_0.6b_sft_S35x64_fwon8_prop_v1_A_1r_16ep_oci_v1}"
TEACHER_MODEL="${TEACHER_MODEL:-${UPSTREAM_VERL}/checkpoints/merged_hf/qwen3_8b_rl_step570}"
TEACHER_CKPT_STEP="${TEACHER_CKPT_STEP:-570}"
FILTER_JSON="${FILTER_JSON:-${UPSTREAM_VERL}/sft_data/splits/S35x64_fwon8_prop_v1/B_gids.json}"
TARGET_PARQUET="${TARGET_PARQUET:-${UPSTREAM_VERL}/sft_data/splits/S35x64_fwon8_prop_v1_1rollout/B.parquet}"

EPOCHS=${EPOCHS:-16}
BS=${BS:-16}
NUM_GPUS_PHASE4=${NUM_GPUS_PHASE4:-4}
PHASE2_TP=${PHASE2_TP:-4}
ROLLOUT_TEMP=${ROLLOUT_TEMP:-0.4}
EVAL_ROLLOUTS=${EVAL_ROLLOUTS:-8}
EVAL_POOL=${EVAL_POOL:-32}
EVAL_CONCURRENCY=${EVAL_CONCURRENCY:-32}
EVAL_NUM_CPUS=${EVAL_NUM_CPUS:-16}
PHASE3_SEED=${PHASE3_SEED:-42}
PHASE3_POLICY=${PHASE3_POLICY:-first_crossing}

EXP_TAG=${EXP_TAG:-dagger_init_A_on_B_seed42_v1}
PROJECT_NAME="verl_agent_alfworld_sft"
TS="$(date +%Y%m%d_%H%M%S)"
JOB="${SLURM_JOB_ID:-local}"

# Output paths -- all keyed off EXP_TAG so reruns under different tags don't collide.
PHASE1_DIR="${UPSTREAM_VERL}/student_rollouts/${EXP_TAG}_p1_${JOB}_${TS}"
PHASE2_PARQUET="${UPSTREAM_VERL}/sft_data/dagger/${EXP_TAG}_p2_${JOB}_${TS}.parquet"
PHASE3_PARQUET="${UPSTREAM_VERL}/sft_data/dagger/${EXP_TAG}_p3_matched.parquet"
SFT_CKPT_DIR="${UPSTREAM_VERL}/checkpoints/sft/qwen3_0.6b_${EXP_TAG}"
SFT_MERGED="${UPSTREAM_VERL}/checkpoints/merged_hf/qwen3_0.6b_sft_${EXP_TAG}"
EVAL_DUMP_DIR="${UPSTREAM_VERL}/trajectories/qwen3_0.6b_sft_${EXP_TAG}_eval_${JOB}_${TS}"
RESULTS_DIR="${UPSTREAM_VERL}/results/dagger_pipeline_${EXP_TAG}_${JOB}"
RESULT_JSON="${RESULTS_DIR}/result.json"
mkdir -p "${RESULTS_DIR}"

echo "exp_tag           : ${EXP_TAG}"
echo "init_ckpt         : ${INIT_CKPT}"
echo "teacher_model     : ${TEACHER_MODEL}"
echo "filter_json       : ${FILTER_JSON}"
echo "target_parquet    : ${TARGET_PARQUET}"
echo "phase1 dir        : ${PHASE1_DIR}"
echo "phase2 parquet    : ${PHASE2_PARQUET}"
echo "phase3 parquet    : ${PHASE3_PARQUET}"
echo "sft ckpt          : ${SFT_CKPT_DIR}"
echo "merged hf         : ${SFT_MERGED}"
echo "eval dump         : ${EVAL_DUMP_DIR}"
echo "results           : ${RESULTS_DIR}"

# Fail-fast preflight
python -c "import verl; assert verl.__file__.startswith('${UPSTREAM_VERL}/verl/'), f'wrong verl: {verl.__file__}'; print(f'verl OK: {verl.__file__}')"
python -c "from verl.trainer.sft_trainer import SFTTrainer; print('SFTTrainer OK')"
python -c "from recipe.alfworld.pretokenized_sft_dataset import PretokenizedSFTDataset; print('PretokenizedSFTDataset OK')"
python -c "from recipe.alfworld.eval_standalone import parse_args; print('eval_standalone OK')"
python -c "from recipe.alfworld.dagger_teacher_label import parse_args; print('dagger_teacher_label OK')"
python -c "from recipe.alfworld.compute_pass_at_k import pass_at_k; print('pass@k OK')"

test -d "${INIT_CKPT}"             || { echo "ERROR: INIT_CKPT missing: ${INIT_CKPT}"; exit 1; }
test -f "${INIT_CKPT}/model.safetensors" || { echo "ERROR: INIT_CKPT has no model.safetensors"; exit 1; }
test -d "${TEACHER_MODEL}"         || { echo "ERROR: TEACHER_MODEL missing: ${TEACHER_MODEL}"; exit 1; }
test -f "${FILTER_JSON}"           || { echo "ERROR: FILTER_JSON missing: ${FILTER_JSON}"; exit 1; }
test -f "${TARGET_PARQUET}"        || { echo "ERROR: TARGET_PARQUET missing: ${TARGET_PARQUET}"; exit 1; }

cleanup_runtime() {
    rm -f /tmp/rl-colocate-zmq-GPU-*.sock 2>/dev/null || true
    ray stop --force 2>&1 | tail -5 || true
    rm -rf /tmp/ray 2>/dev/null || true
}
cleanup_runtime
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true

# =============================================================================
# Phase 1: student rolls on the filtered game set
# =============================================================================
mkdir -p "${PHASE1_DIR}"
echo ""
echo "=============================================="
echo "[Phase 1] student rollouts: model=${INIT_CKPT##*/}  filter=${FILTER_JSON##*/}"
echo "=============================================="
python -m recipe.alfworld.eval_standalone \
    --model_path "${INIT_CKPT}" \
    --tp 1 \
    --max_model_len 16384 \
    --gpu_memory_utilization 0.85 \
    --enforce_eager --dtype bfloat16 \
    --alf_config_path "${ALFWORLD_RECIPE}/config_tw.yaml" \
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

# =============================================================================
# Phase 2: teacher relabel
# =============================================================================
echo ""
echo "=============================================="
echo "[Phase 2] teacher relabel: teacher=${TEACHER_MODEL##*/}  tp=${PHASE2_TP}"
echo "=============================================="
python -m recipe.alfworld.dagger_teacher_label \
    --student_run_dir "${PHASE1_DIR}" \
    --teacher_model   "${TEACHER_MODEL}" \
    --ckpt_step       "${TEACHER_CKPT_STEP}" \
    --out_parquet     "${PHASE2_PARQUET}" \
    --keep all \
    --tp ${PHASE2_TP} \
    --max_model_len 16384 \
    --gpu_memory_utilization 0.85 \
    --enforce_eager --dtype bfloat16 \
    --concurrency 32 \
    --temperature 0.4 --top_p 1.0 --top_k -1 \
    --max_tokens_per_turn 4096
cleanup_runtime
echo "[Phase 2] done -> ${PHASE2_PARQUET}"

# =============================================================================
# Phase 3: token-budget match
# =============================================================================
echo ""
echo "=============================================="
echo "[Phase 3] token-budget match  target=${TARGET_PARQUET##*/}  seed=${PHASE3_SEED}  policy=${PHASE3_POLICY}"
echo "=============================================="
python -m recipe.alfworld.dagger_match_token_budget \
    --dagger_parquet "${PHASE2_PARQUET}" \
    --target_parquet "${TARGET_PARQUET}" \
    --out_parquet    "${PHASE3_PARQUET}" \
    --seed ${PHASE3_SEED} --match_policy ${PHASE3_POLICY}
echo "[Phase 3] done -> ${PHASE3_PARQUET}"

# =============================================================================
# Phase 4: SFT continue from INIT_CKPT, merge, eval
# =============================================================================
rm -rf "${SFT_CKPT_DIR}"
mkdir -p "${SFT_CKPT_DIR}"
echo ""
echo "=============================================="
echo "[Phase 4a] SFT  init=${INIT_CKPT##*/}  bs=${BS}  epochs=${EPOCHS}  num_gpus=${NUM_GPUS_PHASE4}"
echo "=============================================="
torchrun --standalone --nnodes=1 --nproc-per-node=${NUM_GPUS_PHASE4} \
    -m verl.trainer.sft_trainer \
    data.train_files="[${PHASE3_PARQUET}]" \
    data.val_files=null \
    data.train_batch_size=${BS} \
    data.micro_batch_size_per_gpu=2 \
    data.max_length=16384 \
    data.truncation=error \
    data.pad_mode=no_padding \
    data.use_dynamic_bsz=True \
    data.max_token_len_per_gpu=24576 \
    data.num_workers=4 \
    data.custom_cls.path="${ALFWORLD_RECIPE}/pretokenized_sft_dataset.py" \
    data.custom_cls.name=PretokenizedSFTDataset \
    model=hf_model \
    model.path="${INIT_CKPT}" \
    model.trust_remote_code=True \
    model.use_remove_padding=True \
    model.enable_gradient_checkpointing=True \
    engine=fsdp \
    engine.strategy=fsdp2 \
    engine.fsdp_size=-1 \
    engine.param_offload=False \
    engine.optimizer_offload=False \
    engine.ulysses_sequence_parallel_size=1 \
    optim=fsdp \
    optim.lr=8e-6 \
    optim.lr_warmup_steps_ratio=0.05 \
    optim.weight_decay=0.01 \
    optim.betas="[0.9,0.95]" \
    optim.clip_grad=1.0 \
    optim.lr_scheduler_type=cosine \
    optim.min_lr_ratio=0.1 \
    trainer.project_name="${PROJECT_NAME}" \
    trainer.experiment_name="sft_qwen3_0.6b_${EXP_TAG}" \
    trainer.total_epochs=${EPOCHS} \
    trainer.save_freq=after_each_epoch \
    trainer.test_freq=-1 \
    trainer.logger=['console','wandb'] \
    trainer.default_local_dir="${SFT_CKPT_DIR}" \
    trainer.resume_mode=auto \
    trainer.nnodes=1 \
    trainer.n_gpus_per_node=${NUM_GPUS_PHASE4}

STEP=$(cat "${SFT_CKPT_DIR}/latest_checkpointed_iteration.txt")
echo "[Phase 4a] SFT done. final step=${STEP}"
cleanup_runtime

echo ""
echo "=============================================="
echo "[Phase 4b] Merge global_step_${STEP} -> ${SFT_MERGED##*/}"
echo "=============================================="
rm -rf "${SFT_MERGED}"
python -m verl.model_merger merge --backend fsdp \
    --local_dir "${SFT_CKPT_DIR}/global_step_${STEP}" \
    --target_dir "${SFT_MERGED}" \
    --use_cpu_initialization
cleanup_runtime

mkdir -p "${EVAL_DUMP_DIR}"
echo ""
echo "=============================================="
echo "[Phase 4c] Eval merged on valid_seen, ${EVAL_ROLLOUTS} rollouts/game"
echo "=============================================="
python -m recipe.alfworld.eval_standalone \
    --model_path "${SFT_MERGED}" \
    --tp 1 \
    --max_model_len 16384 \
    --gpu_memory_utilization 0.85 \
    --enforce_eager --dtype bfloat16 \
    --alf_config_path "${ALFWORLD_RECIPE}/config_tw.yaml" \
    --split valid_seen \
    --pool_size ${EVAL_POOL} --concurrency ${EVAL_CONCURRENCY} \
    --max_samples -1 \
    --seed_base 1042 \
    --history_length 0 --max_steps 50 \
    --prompt_length 4096 --response_length 12288 \
    --max_assistant_turns 50 --max_user_turns 50 \
    --max_tokens_per_turn 4096 \
    --temperature 0.4 --top_p 1.0 --top_k -1 \
    --dump_dir "${EVAL_DUMP_DIR}" \
    --rollouts_per_game ${EVAL_ROLLOUTS} \
    --num_cpus ${EVAL_NUM_CPUS}
cleanup_runtime

echo ""
echo "=============================================="
echo "[Phase 4d] pass@k -> ${RESULT_JSON}"
echo "=============================================="
python -m recipe.alfworld.compute_pass_at_k \
    --dump_dir "${EVAL_DUMP_DIR}" \
    --rollouts_per_game ${EVAL_ROLLOUTS} \
    --out_json "${RESULT_JSON}"

# Annotate result with full pipeline metadata
python -c "
import json
p = '${RESULT_JSON}'
with open(p) as f: d = json.load(f)
d['exp_tag']         = '${EXP_TAG}'
d['init_ckpt']       = '${INIT_CKPT}'
d['teacher_model']   = '${TEACHER_MODEL}'
d['filter_json']     = '${FILTER_JSON}'
d['target_parquet']  = '${TARGET_PARQUET}'
d['phase1_dir']      = '${PHASE1_DIR}'
d['phase2_parquet']  = '${PHASE2_PARQUET}'
d['phase3_parquet']  = '${PHASE3_PARQUET}'
d['sft_ckpt_dir']    = '${SFT_CKPT_DIR}'
d['merged_hf']       = '${SFT_MERGED}'
d['eval_dump_dir']   = '${EVAL_DUMP_DIR}'
d['epochs']          = ${EPOCHS}
d['batch_size']      = ${BS}
d['final_step']      = ${STEP}
with open(p, 'w') as f: json.dump(d, f, indent=2)
print(f'[meta] annotated {p}')
"

EXIT_CODE=$?
echo ""
echo "=============================================="
echo "DAgger pipeline (OCI) exited with code ${EXIT_CODE}"
echo "Results JSON: ${RESULT_JSON}"
echo "Merged HF   : ${SFT_MERGED}"
echo "=============================================="
exit ${EXIT_CODE}
