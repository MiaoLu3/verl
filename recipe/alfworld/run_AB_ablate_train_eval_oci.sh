#!/bin/bash
# =============================================================================
# A+B-fraction ablation -- TRAIN + EVAL stage (Phase 4 + n=8 eval).
# Trains SFT from base Qwen3-0.6B on the P_sft + dagger mix parquet, merges,
# evaluates on valid_seen + valid_unseen with n=8 rollouts/game.
#
# Required env:
#   RATIO        percent (one of 0, 10, 20, 30, 40, 50)
#   MIX_PARQUET  path to mix parquet (P_sft turnlevel + dagger explode)
# Optional:
#   BASE_CKPT    path to base Qwen3-0.6B
#   BS=128 EPOCHS=8 LR=5e-5
# =============================================================================

#SBATCH --job-name=alfworld-AB-ablate-train-eval
#SBATCH --output=slurm-%x-r%j.out
#SBATCH --error=slurm-%x-r%j.err
#SBATCH -A nvr_lpr_agentic
#SBATCH -p interactive
#SBATCH -N 1
#SBATCH -G 2
#SBATCH --cpus-per-task=16
#SBATCH --mem=400G
#SBATCH --time=04:00:00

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
export TOKENIZERS_PARALLELISM=true
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_ENTITY=miaolu-stanford-university
export WANDB_PROJECT=verl_agent_alfworld_sft
export RAY_agent_register_timeout_ms=300000
export VLLM_USE_V1=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn

RATIO="${RATIO:?RATIO must be set}"
MIX_PARQUET="${MIX_PARQUET:?MIX_PARQUET must be set}"
BASE_CKPT="${BASE_CKPT:-/lustre/fsw/portfolios/nvr/projects/nvr_lpr_agentic/users/miaol/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca}"

EXP_TAG="qwen3_0.6b_sft_AB_ablate_r${RATIO}_dagger_k3_v1"
TS="$(date +%Y%m%d_%H%M%S)"
JOB="${SLURM_JOB_ID:-local}"

BS=${BS:-128}
EPOCHS=${EPOCHS:-8}
LR=${LR:-5e-5}
NUM_GPUS=${NUM_GPUS:-2}
EVAL_ROLLOUTS=${EVAL_ROLLOUTS:-8}
EVAL_POOL=${EVAL_POOL:-32}
EVAL_CONCURRENCY=${EVAL_CONCURRENCY:-32}
EVAL_NUM_CPUS=${EVAL_NUM_CPUS:-16}

SFT_CKPT_DIR="${UPSTREAM_VERL}/checkpoints/sft/${EXP_TAG}"
SFT_MERGED="${UPSTREAM_VERL}/checkpoints/merged_hf/${EXP_TAG}"
EVAL_DUMP_SEEN="${UPSTREAM_VERL}/trajectories/${EXP_TAG}_eval_seen_${JOB}_${TS}"
EVAL_DUMP_UNSEEN="${UPSTREAM_VERL}/trajectories/${EXP_TAG}_eval_unseen_${JOB}_${TS}"
RESULTS_DIR="${UPSTREAM_VERL}/results/AB_ablate_r${RATIO}_${JOB}"
mkdir -p "${RESULTS_DIR}"

echo "=============================================="
echo "AB-ablate train+eval  ratio=${RATIO}%  job=${JOB}"
echo "=============================================="
echo "MIX_PARQUET : ${MIX_PARQUET}"
echo "BASE_CKPT   : ${BASE_CKPT}"
echo "EXP_TAG     : ${EXP_TAG}"
echo "BS/EP/LR    : ${BS} / ${EPOCHS} / ${LR}"
echo "SFT_CKPT_DIR: ${SFT_CKPT_DIR}"
echo "SFT_MERGED  : ${SFT_MERGED}"
echo "RESULTS_DIR : ${RESULTS_DIR}"

test -f "${MIX_PARQUET}"          || { echo "ERROR: missing ${MIX_PARQUET}"; exit 1; }
test -d "${BASE_CKPT}"            || { echo "ERROR: missing ${BASE_CKPT}"; exit 1; }
python -c "import pandas as pd; df = pd.read_parquet('${MIX_PARQUET}'); print(f'MIX rows={len(df)} games={df[\"gamefile_id\"].nunique()} tok={int(df[\"response_loss_ones\"].sum())}')"

cleanup_runtime() {
    rm -f /tmp/rl-colocate-zmq-GPU-*.sock 2>/dev/null || true
    ray stop --force 2>&1 | tail -5 || true
    rm -rf /tmp/ray 2>/dev/null || true
}
cleanup_runtime
nvidia-smi --query-gpu=name,memory.total --format=csv || true

# =============================================================================
# Phase 4a: SFT from base on MIX_PARQUET
# =============================================================================
rm -rf "${SFT_CKPT_DIR}"
mkdir -p "${SFT_CKPT_DIR}"
echo ""
echo "=============================================="
echo "[Phase 4a] SFT on mix  init=base  bs=${BS}  ep=${EPOCHS}  lr=${LR}  num_gpus=${NUM_GPUS}"
echo "=============================================="
torchrun --standalone --nnodes=1 --nproc-per-node=${NUM_GPUS} \
    -m verl.trainer.sft_trainer \
    data.train_files="[${MIX_PARQUET}]" \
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
    optim.lr=${LR} \
    optim.lr_warmup_steps_ratio=0.05 \
    optim.weight_decay=0.01 \
    optim.betas="[0.9,0.95]" \
    optim.clip_grad=1.0 \
    optim.lr_scheduler_type=cosine \
    optim.min_lr_ratio=0.1 \
    trainer.project_name="verl_agent_alfworld_sft" \
    trainer.experiment_name="${EXP_TAG}" \
    trainer.total_epochs=${EPOCHS} \
    trainer.save_freq=after_each_epoch \
    trainer.test_freq=-1 \
    trainer.logger=['console','wandb'] \
    trainer.default_local_dir="${SFT_CKPT_DIR}" \
    trainer.resume_mode=auto \
    trainer.nnodes=1 \
    trainer.n_gpus_per_node=${NUM_GPUS}
STEP=$(cat "${SFT_CKPT_DIR}/latest_checkpointed_iteration.txt")
cleanup_runtime

# =============================================================================
# Phase 4b: merge FSDP -> HF
# =============================================================================
echo ""
echo "=============================================="
echo "[Phase 4b] merge global_step_${STEP} -> ${SFT_MERGED##*/}"
echo "=============================================="
rm -rf "${SFT_MERGED}"
python -m verl.model_merger merge --backend fsdp \
    --local_dir "${SFT_CKPT_DIR}/global_step_${STEP}" \
    --target_dir "${SFT_MERGED}" \
    --use_cpu_initialization
cleanup_runtime

# =============================================================================
# Phase 4c: eval n=8 on valid_seen + valid_unseen
# =============================================================================
run_eval() {
    local SPLIT=$1
    local DUMP_DIR=$2
    mkdir -p "${DUMP_DIR}"
    rm -f /tmp/rl-colocate-zmq-GPU-*.sock 2>/dev/null || true
    ray stop --force 2>&1 | tail -5 || true
    rm -rf /tmp/ray 2>/dev/null || true
    echo ""
    echo "=============================================="
    echo "[Eval] split=${SPLIT}  rollouts/game=${EVAL_ROLLOUTS}  dump=${DUMP_DIR##*/}"
    echo "=============================================="
    python -m recipe.alfworld.eval_standalone \
        --model_path "${SFT_MERGED}" \
        --tp 1 \
        --max_model_len 16384 \
        --gpu_memory_utilization 0.85 \
        --enforce_eager --dtype bfloat16 \
        --alf_config_path "${ALFWORLD_RECIPE}/config_tw.yaml" \
        --split ${SPLIT} \
        --pool_size ${EVAL_POOL} --concurrency ${EVAL_CONCURRENCY} \
        --max_samples -1 \
        --seed_base 1042 \
        --history_length 0 --max_steps 50 \
        --prompt_length 4096 --response_length 12288 \
        --max_assistant_turns 50 --max_user_turns 50 \
        --max_tokens_per_turn 4096 \
        --temperature 0.4 --top_p 1.0 --top_k -1 \
        --dump_dir "${DUMP_DIR}" \
        --rollouts_per_game ${EVAL_ROLLOUTS} \
        --num_cpus ${EVAL_NUM_CPUS}
    local RC=$?
    if [ "${RC}" -ne 0 ]; then echo "[Eval ${SPLIT}] failed rc=${RC}"; return ${RC}; fi
    local RJ="${RESULTS_DIR}/result_${SPLIT}.json"
    python -m recipe.alfworld.compute_pass_at_k \
        --dump_dir "${DUMP_DIR}" \
        --rollouts_per_game ${EVAL_ROLLOUTS} \
        --out_json "${RJ}"
    cat "${RJ}" 2>/dev/null || true
}

run_eval valid_seen   "${EVAL_DUMP_SEEN}"
run_eval valid_unseen "${EVAL_DUMP_UNSEEN}"

echo ""
echo "=============================================="
echo "AB-ablate train+eval done  ratio=${RATIO}%"
echo "Results: ${RESULTS_DIR}"
echo "Merged : ${SFT_MERGED}"
echo "=============================================="
exit 0
