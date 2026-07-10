#!/bin/bash
# =============================================================================
# S35x64 r=90 prereq prep (single sbatch, sequential):
#   Phase 0.5  SFT psft_r90 BC half -> psft_r90 ckpt + merge
#   Phase 1    student rollout on the 13 dagger games (1 rollout each)
#   Phase 2    kinf teacher labeling (kmax=50, T=0.4) -> kinf parquet
#
# Output paths (fixed; the downstream `run_35_r90` script reads from these):
#   - checkpoints/merged_hf/qwen3_0.6b_sft_S35x64_psft_r90_v1
#   - student_rollouts/S35x64_AB_ablate_r90_p1
#   - sft_data/dagger/S35x64_r90_kinf_v1_kmax50_step570_T0.4.parquet
# =============================================================================

#SBATCH --job-name=run_35_r90
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#SBATCH -A nvr_lpr_agentic
#SBATCH -p interactive
#SBATCH -N 1
#SBATCH -G 2
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --time=03:00:00

set -eo pipefail

source ~/.bashrc
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /lustre/fs1/portfolios/nvr/projects/nvr_lpr_agentic/users/miaol/conda_envs/verl-agent
set -u

UPSTREAM=/lustre/fs1/portfolios/nvr/projects/nvr_lpr_agentic/users/miaol/verl
ALF=${UPSTREAM}/recipe/alfworld
ABLATE_DIR=${UPSTREAM}/sft_data/splits/S35x64_AB_ablate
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
export WANDB_ENTITY=miaolu-stanford-university
export WANDB_PROJECT=verl_agent_alfworld_sft
export RAY_agent_register_timeout_ms=300000

RATIO=90
SCHEME_TAG=S35x64_r${RATIO}
KINF_TAG=${SCHEME_TAG}_kinf_v1

# Inputs
BASE_CKPT=/lustre/fsw/portfolios/nvr/projects/nvr_lpr_agentic/users/miaol/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca
TEACHER_MODEL=${UPSTREAM}/checkpoints/merged_hf/qwen3_8b_rl_step570
TEACHER_CKPT_STEP=570
PSFT_TURNLEVEL=${ABLATE_DIR}/psft_r${RATIO}_turnlevel.parquet
PROLLOUT_GIDS_JSON=${ABLATE_DIR}/prollout_r${RATIO}_gids.json

# Outputs (FIXED paths)
PSFT_CKPT_DIR=${UPSTREAM}/checkpoints/sft/qwen3_0.6b_sft_S35x64_psft_r${RATIO}_v1
PSFT_MERGED=${UPSTREAM}/checkpoints/merged_hf/qwen3_0.6b_sft_S35x64_psft_r${RATIO}_v1
PHASE1_DIR=${UPSTREAM}/student_rollouts/S35x64_AB_ablate_r${RATIO}_p1
KINF_PARQUET=${UPSTREAM}/sft_data/dagger/${KINF_TAG}_kmax50_step570_T0.4.parquet

# Hyperparams (mirror run_AB_ablate_full_oci.sh table for r=90)
PSFT_BS=128
PSFT_EPOCHS=8
PSFT_LR=5e-5
PSFT_NUM_GPUS=2

EVAL_POOL=32
EVAL_CONCURRENCY=32
EVAL_NUM_CPUS=16
ROLLOUT_TEMP=0.4

TEACHER_TP=2
TEACHER_MAX_MODEL_LEN=24576
TEACHER_CONCURRENCY=16
TEACHER_POOL_SIZE=16
TEACHER_MAX_TOK_PER_TURN=2048

for D in "${TEACHER_MODEL}" "${BASE_CKPT}"; do
    test -d "$D" || { echo "ERROR missing dir: $D"; exit 1; }
done
test -f "${PSFT_TURNLEVEL}" || { echo "ERROR missing psft parquet: ${PSFT_TURNLEVEL}"; exit 1; }
test -f "${PROLLOUT_GIDS_JSON}" || { echo "ERROR missing prollout gids: ${PROLLOUT_GIDS_JSON}"; exit 1; }

echo "=============================================="
echo "run_35_r90_prep :: S35x64 r=90 prep bundle"
echo "Job ID: ${SLURM_JOB_ID:-local}  Node: ${SLURMD_NODENAME:-local}"
echo "=============================================="
echo "BASE_CKPT          = ${BASE_CKPT}"
echo "TEACHER_MODEL      = ${TEACHER_MODEL}"
echo "PSFT_TURNLEVEL     = ${PSFT_TURNLEVEL}"
echo "PROLLOUT_GIDS_JSON = ${PROLLOUT_GIDS_JSON}"
echo "PSFT_MERGED (out)  = ${PSFT_MERGED}"
echo "PHASE1_DIR (out)   = ${PHASE1_DIR}"
echo "KINF_PARQUET (out) = ${KINF_PARQUET}"

cleanup_runtime() {
    rm -f /tmp/rl-colocate-zmq-GPU-*.sock 2>/dev/null || true
    ray stop --force 2>&1 | tail -5 || true
    rm -rf /tmp/ray 2>/dev/null || true
}

# =============================================================================
# Phase 0.5  SFT psft_r90 -> merge
# =============================================================================
if [ -f "${PSFT_MERGED}/config.json" ]; then
    echo ""
    echo "[Phase 0.5] reusing existing PSFT merged ckpt: ${PSFT_MERGED}"
else
    echo ""
    echo "=============================================="
    echo "[Phase 0.5a] SFT P_sft  init=base  bs=${PSFT_BS} ep=${PSFT_EPOCHS} lr=${PSFT_LR}"
    echo "=============================================="
    rm -rf "${PSFT_CKPT_DIR}"
    mkdir -p "${PSFT_CKPT_DIR}"
    cleanup_runtime
    torchrun --standalone --nnodes=1 --nproc-per-node=${PSFT_NUM_GPUS} \
        -m verl.trainer.sft_trainer \
        data.train_files="[${PSFT_TURNLEVEL}]" \
        data.val_files=null \
        data.train_batch_size=${PSFT_BS} \
        data.micro_batch_size_per_gpu=2 \
        data.max_length=16384 \
        data.truncation=error \
        data.pad_mode=no_padding \
        data.use_dynamic_bsz=True \
        data.max_token_len_per_gpu=24576 \
        data.num_workers=4 \
        data.custom_cls.path="${ALF}/pretokenized_sft_dataset.py" \
        data.custom_cls.name=PretokenizedSFTDataset \
        model=hf_model \
        model.path="${BASE_CKPT}" \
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
        optim.lr=${PSFT_LR} \
        optim.lr_warmup_steps_ratio=0.05 \
        optim.weight_decay=0.01 \
        optim.betas="[0.9,0.95]" \
        optim.clip_grad=1.0 \
        optim.lr_scheduler_type=cosine \
        optim.min_lr_ratio=0.1 \
        trainer.project_name="verl_agent_alfworld_sft" \
        trainer.experiment_name="qwen3_0.6b_sft_S35x64_psft_r${RATIO}_v1" \
        trainer.total_epochs=${PSFT_EPOCHS} \
        trainer.save_freq=after_each_epoch \
        trainer.test_freq=-1 \
        trainer.logger=['console','wandb'] \
        trainer.default_local_dir="${PSFT_CKPT_DIR}" \
        trainer.resume_mode=auto \
        trainer.nnodes=1 \
        trainer.n_gpus_per_node=${PSFT_NUM_GPUS}
    PSFT_STEP=$(cat "${PSFT_CKPT_DIR}/latest_checkpointed_iteration.txt")
    cleanup_runtime

    echo ""
    echo "[Phase 0.5b] merge P_sft FSDP -> ${PSFT_MERGED##*/}  (step=${PSFT_STEP})"
    rm -rf "${PSFT_MERGED}"
    # Tolerate ray cleanup race in merger; verify output exists.
    python -m verl.model_merger merge --backend fsdp \
        --local_dir "${PSFT_CKPT_DIR}/global_step_${PSFT_STEP}" \
        --target_dir "${PSFT_MERGED}" \
        --use_cpu_initialization || echo "[Phase 0.5b] merger exit nonzero (likely ray cleanup race); checking output"
    test -f "${PSFT_MERGED}/config.json" || { echo "ERROR: merged config.json missing after merge"; exit 1; }
    cleanup_runtime
fi

# =============================================================================
# Phase 1  student rollout on the dagger games (gid filter)
# =============================================================================
mkdir -p "${PHASE1_DIR}/by_task_type"
N_DONE=$(find "${PHASE1_DIR}/by_task_type" -name '*.jsonl' 2>/dev/null | wc -l || echo 0)
if [ "${N_DONE}" -ge 13 ] && [ -f "${PHASE1_DIR}/summary.json" ]; then
    echo ""
    echo "[Phase 1] reusing existing student rollout dir (${N_DONE} jsonl found, summary.json present)"
else
    echo ""
    echo "=============================================="
    echo "[Phase 1] student rollout  model=${PSFT_MERGED##*/}  filter=${PROLLOUT_GIDS_JSON##*/}"
    echo "=============================================="
    cleanup_runtime
    python -m recipe.alfworld.eval_standalone \
        --model_path "${PSFT_MERGED}" \
        --tp 1 \
        --max_model_len 16384 \
        --gpu_memory_utilization 0.85 \
        --enforce_eager --dtype bfloat16 \
        --alf_config_path "${ALF}/config_tw.yaml" \
        --split train \
        --gamefile_filter_json "${PROLLOUT_GIDS_JSON}" \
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
fi

# =============================================================================
# Phase 2  kinf teacher labeling
# =============================================================================
if [ -f "${KINF_PARQUET}" ]; then
    echo ""
    echo "[Phase 2] reusing existing kinf parquet: ${KINF_PARQUET}"
else
    echo ""
    echo "=============================================="
    echo "[Phase 2] kinf labeling  teacher=${TEACHER_MODEL##*/}  tp=${TEACHER_TP} kmax=50"
    echo "=============================================="
    cleanup_runtime
    nvidia-smi --query-gpu=name,memory.total --format=csv || true
    python -m recipe.alfworld.dagger_teacher_label_xtok_kinf \
        --student_run_dir "${PHASE1_DIR}" \
        --student_model   "${PSFT_MERGED}" \
        --teacher_model   "${TEACHER_MODEL}" \
        --alf_config_path "${ALF}/config_tw.yaml" \
        --ckpt_step       "${TEACHER_CKPT_STEP}" \
        --out_parquet     "${KINF_PARQUET}" \
        --k_max 50 --max_assistant_turns 50 \
        --keep all \
        --tp ${TEACHER_TP} \
        --max_model_len ${TEACHER_MAX_MODEL_LEN} \
        --gpu_memory_utilization 0.85 \
        --enforce_eager --dtype bfloat16 \
        --concurrency ${TEACHER_CONCURRENCY} \
        --pool_size ${TEACHER_POOL_SIZE} \
        --num_cpus ${EVAL_NUM_CPUS} \
        --seed_base 12345 \
        --temperature ${ROLLOUT_TEMP} --top_p 1.0 --top_k -1 \
        --max_tokens_per_turn ${TEACHER_MAX_TOK_PER_TURN}
    cleanup_runtime
fi

echo ""
echo "=============================================="
echo "PREP DONE."
echo "  PSFT_MERGED  = ${PSFT_MERGED}"
echo "  PHASE1_DIR   = ${PHASE1_DIR}"
echo "  KINF_PARQUET = ${KINF_PARQUET}"
echo "=============================================="
exit 0
