#!/bin/bash
# =============================================================================
# S35x64 r=50% ablation -- "SELF-ROLLOUT" variant.
# Same setup as standard r=50% k3-mix EXCEPT student rolls out on A (the same
# games it was SFT'd on) instead of on B.
#   Phase 0.5  Use existing M_A ckpt (qwen3_0.6b_sft_S35x64_A_turnlevel_bs128_ep8_lr5e-5_v1)
#   Phase 1    student M_A rollout on A (filter = psft_r50_gids.json = A)
#   Phase 2    teacher xtok k=3 relabel
#   Phase 3    token-match against prollout_r50_turnlevel.parquet (= B's tokens, ~140k)
#   Phase 3.5  explode + concat with A_turnlevel
#   Phase 4    SFT from base on A_turnlevel + dagger_explode mix (bs=128 ep=8 lr=5e-5)
#   Eval n=8   valid_seen + valid_unseen
# =============================================================================

#SBATCH --job-name=AB-r50-selfroll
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
ABLATE_DIR="${UPSTREAM_VERL}/sft_data/splits/S35x64_AB_ablate"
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

TEACHER_MODEL="${UPSTREAM_VERL}/checkpoints/merged_hf/qwen3_8b_rl_step570"
TEACHER_CKPT_STEP=570
BASE_CKPT="/lustre/fsw/portfolios/nvr/projects/nvr_lpr_agentic/users/miaol/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca"

# Reuse the exact M_A ckpt that the original k3-mix used (NOT the new psft_r50 variant)
M_A_CKPT="${UPSTREAM_VERL}/checkpoints/merged_hf/qwen3_0.6b_sft_S35x64_A_turnlevel_bs128_ep8_lr5e-5_v1"

EXP_TAG="AB_ablate_r50_selfroll"
FINAL_TAG="qwen3_0.6b_sft_AB_ablate_r50_selfroll_dagger_k3_v1"
TS="$(date +%Y%m%d_%H%M%S)"
JOB="${SLURM_JOB_ID:-local}"

# Self-rollout: filter = psft_r50_gids = A (NOT prollout_r50)
ROLLOUT_FILTER_JSON="${ABLATE_DIR}/psft_r50_gids.json"
PSFT_TURNLEVEL="${ABLATE_DIR}/psft_r50_turnlevel.parquet"
# Token target: still match B's tokens (= prollout_r50_turnlevel) for fair compare with standard r=50
TOKEN_TARGET_PARQUET="${ABLATE_DIR}/prollout_r50_turnlevel.parquet"

PHASE1_DIR="${UPSTREAM_VERL}/student_rollouts/${EXP_TAG}_p1_${JOB}_${TS}"
PHASE2_PARQUET="${UPSTREAM_VERL}/sft_data/dagger/${EXP_TAG}_p2_${JOB}_${TS}.parquet"
PHASE3_PARQUET="${UPSTREAM_VERL}/sft_data/dagger/${EXP_TAG}_p3_matched.parquet"
PHASE3_EXPLODE_PARQUET="${UPSTREAM_VERL}/sft_data/dagger/${EXP_TAG}_p3_explode_turnlevel.parquet"
MIX_PARQUET="${UPSTREAM_VERL}/sft_data/dagger/${EXP_TAG}_psft_plus_dagger_explode.parquet"

FINAL_CKPT_DIR="${UPSTREAM_VERL}/checkpoints/sft/${FINAL_TAG}"
FINAL_MERGED="${UPSTREAM_VERL}/checkpoints/merged_hf/${FINAL_TAG}"
EVAL_DUMP_SEEN="${UPSTREAM_VERL}/trajectories/${FINAL_TAG}_eval_seen_${JOB}_${TS}"
EVAL_DUMP_UNSEEN="${UPSTREAM_VERL}/trajectories/${FINAL_TAG}_eval_unseen_${JOB}_${TS}"
RESULTS_DIR="${UPSTREAM_VERL}/results/AB_ablate_r50_selfroll_${JOB}"
mkdir -p "${RESULTS_DIR}"

FINAL_BS=128
FINAL_EPOCHS=8
FINAL_LR=5e-5
NUM_GPUS=2
EVAL_ROLLOUTS=8

echo "=============================================="
echo "AB r=50% SELF-ROLLOUT variant  job=${JOB}"
echo "=============================================="
echo "M_A ckpt          : ${M_A_CKPT}"
echo "TEACHER_MODEL     : ${TEACHER_MODEL}"
echo "ROLLOUT_FILTER    : ${ROLLOUT_FILTER_JSON} (= A_gids; same as P_sft)"
echo "TOKEN_TARGET      : ${TOKEN_TARGET_PARQUET} (= B_turnlevel ~140k tokens)"
echo "PSFT_TURNLEVEL    : ${PSFT_TURNLEVEL} (= A_turnlevel)"
echo "MIX_PARQUET       : ${MIX_PARQUET}"
echo "FINAL_TAG         : ${FINAL_TAG}"
echo "FINAL_BS/EP/LR    : ${FINAL_BS} / ${FINAL_EPOCHS} / ${FINAL_LR}"

python -c "import verl; assert verl.__file__.startswith('${UPSTREAM_VERL}/verl/'); print('verl OK')"
test -d "${M_A_CKPT}" || { echo "ERROR: M_A_CKPT missing: ${M_A_CKPT}"; exit 1; }
test -f "${M_A_CKPT}/model.safetensors" || { echo "ERROR: M_A_CKPT no safetensors"; exit 1; }
test -d "${TEACHER_MODEL}" || { echo "ERROR: TEACHER missing"; exit 1; }
test -f "${ROLLOUT_FILTER_JSON}" || { echo "ERROR: missing ${ROLLOUT_FILTER_JSON}"; exit 1; }
test -f "${TOKEN_TARGET_PARQUET}" || { echo "ERROR: missing ${TOKEN_TARGET_PARQUET}"; exit 1; }
test -f "${PSFT_TURNLEVEL}" || { echo "ERROR: missing ${PSFT_TURNLEVEL}"; exit 1; }

cleanup_runtime() {
    rm -f /tmp/rl-colocate-zmq-GPU-*.sock 2>/dev/null || true
    ray stop --force 2>&1 | tail -5 || true
    rm -rf /tmp/ray 2>/dev/null || true
}
cleanup_runtime
nvidia-smi --query-gpu=name,memory.total --format=csv || true

# =============================================================================
# Phase 1: student M_A rollout on A (self-rollout, filter = A_gids)
# =============================================================================
mkdir -p "${PHASE1_DIR}"
echo ""
echo "=============================================="
echo "[Phase 1] student M_A rollout on A games (self-rollout)"
echo "=============================================="
python -m recipe.alfworld.eval_standalone \
    --model_path "${M_A_CKPT}" \
    --tp 1 \
    --max_model_len 16384 \
    --gpu_memory_utilization 0.85 \
    --enforce_eager --dtype bfloat16 \
    --alf_config_path "${ALFWORLD_RECIPE}/config_tw.yaml" \
    --split train \
    --gamefile_filter_json "${ROLLOUT_FILTER_JSON}" \
    --pool_size 32 --concurrency 32 \
    --max_samples -1 \
    --seed_base 1042 \
    --history_length 0 --max_steps 50 \
    --prompt_length 4096 --response_length 12288 \
    --max_assistant_turns 50 --max_user_turns 50 \
    --max_tokens_per_turn 4096 \
    --temperature 0.4 --top_p 1.0 --top_k -1 \
    --teacher_rollout_dir "${PHASE1_DIR}" \
    --rollouts_per_game 1 \
    --num_cpus 16
cleanup_runtime

# =============================================================================
# Phase 2: teacher xtok k=3 relabel
# =============================================================================
echo ""
echo "=============================================="
echo "[Phase 2] teacher xtok k=3 (TP=2)"
echo "=============================================="
python -m recipe.alfworld.dagger_teacher_label_xtok_2step \
    --student_run_dir "${PHASE1_DIR}" \
    --student_model   "${M_A_CKPT}" \
    --teacher_model   "${TEACHER_MODEL}" \
    --alf_config_path "${ALFWORLD_RECIPE}/config_tw.yaml" \
    --ckpt_step       "${TEACHER_CKPT_STEP}" \
    --out_parquet     "${PHASE2_PARQUET}" \
    --k_teacher_steps 3 \
    --keep all \
    --tp 2 \
    --max_model_len 24576 \
    --gpu_memory_utilization 0.85 \
    --enforce_eager --dtype bfloat16 \
    --concurrency 32 \
    --pool_size 32 \
    --num_cpus 16 \
    --seed_base 12345 \
    --temperature 0.4 --top_p 1.0 --top_k -1 \
    --max_tokens_per_turn 2048
cleanup_runtime

# =============================================================================
# Phase 3: token-match to B's turnlevel parquet (~140k)
# =============================================================================
echo ""
echo "=============================================="
echo "[Phase 3] token-match to B-turnlevel (~140k tokens)"
echo "=============================================="
python -m recipe.alfworld.dagger_match_token_budget \
    --dagger_parquet "${PHASE2_PARQUET}" \
    --target_parquet "${TOKEN_TARGET_PARQUET}" \
    --out_parquet    "${PHASE3_PARQUET}" \
    --seed 42 --match_policy first_crossing

# =============================================================================
# Phase 3.5: explode + concat with A_turnlevel -> MIX
# =============================================================================
echo ""
echo "[Phase 3.5] explode + concat with A_turnlevel"
python -m recipe.alfworld.explode_to_turn_level \
    --in_parquets "${PHASE3_PARQUET}" \
    --out_parquet "${PHASE3_EXPLODE_PARQUET}"

python -c "
import pandas as pd
a = pd.read_parquet('${PSFT_TURNLEVEL}')
print(f'A_turnlevel: rows={len(a)} games={a[\"gamefile_id\"].nunique()} tok={int(a[\"response_loss_ones\"].sum())}')
b = pd.read_parquet('${PHASE3_EXPLODE_PARQUET}')
print(f'dagger explode (self-rollout on A): rows={len(b)} games={b[\"gamefile_id\"].nunique()} tok={int(b[\"response_loss_ones\"].sum())}')
mix = pd.concat([a,b], ignore_index=True)
mix.to_parquet('${MIX_PARQUET}', index=False)
print(f'MIX: rows={len(mix)} games={mix[\"gamefile_id\"].nunique()} tok={int(mix[\"response_loss_ones\"].sum())}')
"

# =============================================================================
# Phase 4a: SFT from base on MIX
# =============================================================================
rm -rf "${FINAL_CKPT_DIR}"
mkdir -p "${FINAL_CKPT_DIR}"
echo ""
echo "[Phase 4a] SFT mix bs=${FINAL_BS} ep=${FINAL_EPOCHS} lr=${FINAL_LR}"
torchrun --standalone --nnodes=1 --nproc-per-node=${NUM_GPUS} \
    -m verl.trainer.sft_trainer \
    data.train_files="[${MIX_PARQUET}]" \
    data.val_files=null \
    data.train_batch_size=${FINAL_BS} \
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
    optim.lr=${FINAL_LR} \
    optim.lr_warmup_steps_ratio=0.05 \
    optim.weight_decay=0.01 \
    optim.betas="[0.9,0.95]" \
    optim.clip_grad=1.0 \
    optim.lr_scheduler_type=cosine \
    optim.min_lr_ratio=0.1 \
    trainer.project_name="verl_agent_alfworld_sft" \
    trainer.experiment_name="${FINAL_TAG}" \
    trainer.total_epochs=${FINAL_EPOCHS} \
    trainer.save_freq=after_each_epoch \
    trainer.test_freq=-1 \
    trainer.logger=['console','wandb'] \
    trainer.default_local_dir="${FINAL_CKPT_DIR}" \
    trainer.resume_mode=auto \
    trainer.nnodes=1 \
    trainer.n_gpus_per_node=${NUM_GPUS}
FINAL_STEP=$(cat "${FINAL_CKPT_DIR}/latest_checkpointed_iteration.txt")
cleanup_runtime

# =============================================================================
# Phase 4b: merge
# =============================================================================
echo ""
echo "[Phase 4b] merge"
rm -rf "${FINAL_MERGED}"
python -m verl.model_merger merge --backend fsdp \
    --local_dir "${FINAL_CKPT_DIR}/global_step_${FINAL_STEP}" \
    --target_dir "${FINAL_MERGED}" \
    --use_cpu_initialization
cleanup_runtime

# =============================================================================
# Eval n=8 valid_seen + valid_unseen
# =============================================================================
run_eval() {
    local SPLIT=$1
    local DUMP_DIR=$2
    mkdir -p "${DUMP_DIR}"
    rm -f /tmp/rl-colocate-zmq-GPU-*.sock 2>/dev/null || true
    ray stop --force 2>&1 | tail -5 || true
    rm -rf /tmp/ray 2>/dev/null || true
    echo ""
    echo "[Eval] split=${SPLIT} rollouts=${EVAL_ROLLOUTS}"
    python -m recipe.alfworld.eval_standalone \
        --model_path "${FINAL_MERGED}" \
        --tp 1 \
        --max_model_len 16384 \
        --gpu_memory_utilization 0.85 \
        --enforce_eager --dtype bfloat16 \
        --alf_config_path "${ALFWORLD_RECIPE}/config_tw.yaml" \
        --split ${SPLIT} \
        --pool_size 32 --concurrency 32 \
        --max_samples -1 \
        --seed_base 1042 \
        --history_length 0 --max_steps 50 \
        --prompt_length 4096 --response_length 12288 \
        --max_assistant_turns 50 --max_user_turns 50 \
        --max_tokens_per_turn 4096 \
        --temperature 0.4 --top_p 1.0 --top_k -1 \
        --dump_dir "${DUMP_DIR}" \
        --rollouts_per_game ${EVAL_ROLLOUTS} \
        --num_cpus 16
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
echo "AB r=50% SELF-ROLLOUT done"
echo "Results: ${RESULTS_DIR}"
echo "Merged : ${FINAL_MERGED}"
echo "=============================================="
exit 0
