#!/bin/bash
# =============================================================================
# A+B-fraction ablation -- DATA PREP stage.
# Runs (per-ratio): Phase 0.5 (SFT on P_sft, skip if r=0)
#                   Phase 1   (student rollout on P_rollout)
#                   Phase 2   (teacher xtok k=3 relabel)
#                   Phase 3   (token-budget match against P_rollout turnlevel)
#                   Phase 3.5 (explode matched dagger to turn-level)
# Then chain run_AB_ablate_train_eval_oci.sh for Phase 4 + eval.
#
# Required env:
#   RATIO   percent (one of 0, 10, 20, 30, 40, 50)
# Optional:
#   TEACHER_MODEL  path to merged_hf teacher ckpt (default qwen3_8b_rl_step570)
#   BASE_CKPT      path to base Qwen3-0.6B (used as student when RATIO=0 and as
#                  init for SFT P_sft when RATIO>0)
# =============================================================================

#SBATCH --job-name=alfworld-AB-ablate-prep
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

RATIO="${RATIO:?RATIO must be set (0, 10, 20, 30, 40, or 50)}"
case "${RATIO}" in
    0|10|20|30|40|50) ;;
    *) echo "ERROR: RATIO=${RATIO} not in {0,10,20,30,40,50}"; exit 1;;
esac

TEACHER_MODEL="${TEACHER_MODEL:-${UPSTREAM_VERL}/checkpoints/merged_hf/qwen3_8b_rl_step570}"
TEACHER_CKPT_STEP="${TEACHER_CKPT_STEP:-570}"
BASE_CKPT="${BASE_CKPT:-/lustre/fsw/portfolios/nvr/projects/nvr_lpr_agentic/users/miaol/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca}"

EXP_TAG="AB_ablate_r${RATIO}"
TS="$(date +%Y%m%d_%H%M%S)"
JOB="${SLURM_JOB_ID:-local}"

PSFT_GIDS_JSON="${ABLATE_DIR}/psft_r${RATIO}_gids.json"
PROLLOUT_GIDS_JSON="${ABLATE_DIR}/prollout_r${RATIO}_gids.json"
PSFT_TURNLEVEL="${ABLATE_DIR}/psft_r${RATIO}_turnlevel.parquet"
PROLLOUT_TURNLEVEL="${ABLATE_DIR}/prollout_r${RATIO}_turnlevel.parquet"

PSFT_CKPT_DIR="${UPSTREAM_VERL}/checkpoints/sft/qwen3_0.6b_sft_psft_r${RATIO}_v1"
PSFT_MERGED="${UPSTREAM_VERL}/checkpoints/merged_hf/qwen3_0.6b_sft_psft_r${RATIO}_v1"

PHASE1_DIR="${UPSTREAM_VERL}/student_rollouts/${EXP_TAG}_p1_${JOB}_${TS}"
PHASE2_PARQUET="${UPSTREAM_VERL}/sft_data/dagger/${EXP_TAG}_p2_${JOB}_${TS}.parquet"
PHASE3_PARQUET="${UPSTREAM_VERL}/sft_data/dagger/${EXP_TAG}_p3_matched.parquet"
PHASE3_EXPLODE_PARQUET="${UPSTREAM_VERL}/sft_data/dagger/${EXP_TAG}_p3_explode_turnlevel.parquet"
MIX_PARQUET="${UPSTREAM_VERL}/sft_data/dagger/${EXP_TAG}_psft_plus_dagger_explode.parquet"

# Map ratio -> SFT-stage hyperparams (~similar update_steps to existing SFT-A baseline)
case "${RATIO}" in
    0)  PSFT_BS=0;   PSFT_SKIP=1 ;;
    10) PSFT_BS=16;  PSFT_SKIP=0 ;;
    20) PSFT_BS=32;  PSFT_SKIP=0 ;;
    30) PSFT_BS=64;  PSFT_SKIP=0 ;;
    40) PSFT_BS=96;  PSFT_SKIP=0 ;;
    50) PSFT_BS=128; PSFT_SKIP=0 ;;
esac
PSFT_EPOCHS=${PSFT_EPOCHS:-8}
PSFT_LR=${PSFT_LR:-5e-5}
PSFT_NUM_GPUS=${PSFT_NUM_GPUS:-2}
TEACHER_TP=${TEACHER_TP:-2}
ROLLOUT_TEMP=${ROLLOUT_TEMP:-0.4}
EVAL_POOL=${EVAL_POOL:-32}
EVAL_CONCURRENCY=${EVAL_CONCURRENCY:-32}
EVAL_NUM_CPUS=${EVAL_NUM_CPUS:-16}
PHASE3_SEED=${PHASE3_SEED:-42}
PHASE3_POLICY=${PHASE3_POLICY:-first_crossing}

# r=0 student is base; r>0 student is the trained P_sft ckpt
if [ "${RATIO}" = "0" ]; then
    STUDENT_FOR_ROLLOUT="${BASE_CKPT}"
else
    STUDENT_FOR_ROLLOUT="${PSFT_MERGED}"
fi

echo "=============================================="
echo "AB-ablate prep stage  ratio=${RATIO}%  job=${JOB}"
echo "=============================================="
echo "PSFT_GIDS         : ${PSFT_GIDS_JSON}"
echo "PROLLOUT_GIDS     : ${PROLLOUT_GIDS_JSON}"
echo "PSFT_TURNLEVEL    : ${PSFT_TURNLEVEL}"
echo "PROLLOUT_TURNLEVEL: ${PROLLOUT_TURNLEVEL}"
echo "PSFT_BS           : ${PSFT_BS} (skip=${PSFT_SKIP})"
echo "PSFT_MERGED       : ${PSFT_MERGED}"
echo "STUDENT_FOR_RLLOUT: ${STUDENT_FOR_ROLLOUT}"
echo "TEACHER_MODEL     : ${TEACHER_MODEL}"
echo "PHASE1_DIR        : ${PHASE1_DIR}"
echo "PHASE2_PARQUET    : ${PHASE2_PARQUET}"
echo "PHASE3_PARQUET    : ${PHASE3_PARQUET}"
echo "PHASE3_EXPLODE    : ${PHASE3_EXPLODE_PARQUET}"
echo "MIX_PARQUET       : ${MIX_PARQUET}"

python -c "import verl; assert verl.__file__.startswith('${UPSTREAM_VERL}/verl/'); print(f'verl OK: {verl.__file__}')"
python -c "from recipe.alfworld.eval_standalone import parse_args; print('eval_standalone OK')"
python -c "from recipe.alfworld.dagger_teacher_label_xtok import parse_args; print('dagger_teacher_label_xtok OK')" 2>&1 | tail -3
python -c "from recipe.alfworld.explode_to_turn_level import explode_row; print('explode_to_turn_level OK')"

test -f "${PROLLOUT_GIDS_JSON}"      || { echo "ERROR: missing ${PROLLOUT_GIDS_JSON}"; exit 1; }
test -f "${PROLLOUT_TURNLEVEL}"      || { echo "ERROR: missing ${PROLLOUT_TURNLEVEL}"; exit 1; }
test -d "${TEACHER_MODEL}"           || { echo "ERROR: TEACHER_MODEL missing: ${TEACHER_MODEL}"; exit 1; }
test -d "${BASE_CKPT}"               || { echo "ERROR: BASE_CKPT missing: ${BASE_CKPT}"; exit 1; }

cleanup_runtime() {
    rm -f /tmp/rl-colocate-zmq-GPU-*.sock 2>/dev/null || true
    ray stop --force 2>&1 | tail -5 || true
    rm -rf /tmp/ray 2>/dev/null || true
}
cleanup_runtime
nvidia-smi --query-gpu=name,memory.total --format=csv || true

# =============================================================================
# Phase 0.5: SFT on P_sft (skip if RATIO=0)
# =============================================================================
if [ "${PSFT_SKIP}" = "1" ]; then
    echo ""
    echo "[Phase 0.5] SKIPPED (ratio=0; rollout will use base Qwen3-0.6B)"
else
    test -f "${PSFT_TURNLEVEL}" || { echo "ERROR: missing ${PSFT_TURNLEVEL}"; exit 1; }
    echo ""
    echo "=============================================="
    echo "[Phase 0.5] SFT on P_sft  init=base  bs=${PSFT_BS}  epochs=${PSFT_EPOCHS}  lr=${PSFT_LR}"
    echo "=============================================="
    rm -rf "${PSFT_CKPT_DIR}"
    mkdir -p "${PSFT_CKPT_DIR}"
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
        optim.lr=${PSFT_LR} \
        optim.lr_warmup_steps_ratio=0.05 \
        optim.weight_decay=0.01 \
        optim.betas="[0.9,0.95]" \
        optim.clip_grad=1.0 \
        optim.lr_scheduler_type=cosine \
        optim.min_lr_ratio=0.1 \
        trainer.project_name="verl_agent_alfworld_sft" \
        trainer.experiment_name="qwen3_0.6b_sft_psft_r${RATIO}_v1" \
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
    echo "[Phase 0.5b] Merge P_sft FSDP -> HF"
    rm -rf "${PSFT_MERGED}"
    python -m verl.model_merger merge --backend fsdp \
        --local_dir "${PSFT_CKPT_DIR}/global_step_${PSFT_STEP}" \
        --target_dir "${PSFT_MERGED}" \
        --use_cpu_initialization
    cleanup_runtime
fi

test -d "${STUDENT_FOR_ROLLOUT}" || { echo "ERROR: STUDENT_FOR_ROLLOUT missing: ${STUDENT_FOR_ROLLOUT}"; exit 1; }
test -f "${STUDENT_FOR_ROLLOUT}/model.safetensors" || ls "${STUDENT_FOR_ROLLOUT}"/model*.safetensors >/dev/null 2>&1 || { echo "ERROR: STUDENT has no safetensors"; exit 1; }

# =============================================================================
# Phase 1: student rollout on P_rollout
# =============================================================================
mkdir -p "${PHASE1_DIR}"
echo ""
echo "=============================================="
echo "[Phase 1] student rollout: model=${STUDENT_FOR_ROLLOUT##*/}  filter=${PROLLOUT_GIDS_JSON##*/}"
echo "=============================================="
python -m recipe.alfworld.eval_standalone \
    --model_path "${STUDENT_FOR_ROLLOUT}" \
    --tp 1 \
    --max_model_len 16384 \
    --gpu_memory_utilization 0.85 \
    --enforce_eager --dtype bfloat16 \
    --alf_config_path "${ALFWORLD_RECIPE}/config_tw.yaml" \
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

# =============================================================================
# Phase 2: teacher xtok k=3 relabel
# =============================================================================
echo ""
echo "=============================================="
echo "[Phase 2] teacher xtok k=3 relabel  teacher=${TEACHER_MODEL##*/}  tp=${TEACHER_TP}"
echo "=============================================="
python -m recipe.alfworld.dagger_teacher_label_xtok_2step \
    --student_run_dir "${PHASE1_DIR}" \
    --student_model   "${STUDENT_FOR_ROLLOUT}" \
    --teacher_model   "${TEACHER_MODEL}" \
    --alf_config_path "${ALFWORLD_RECIPE}/config_tw.yaml" \
    --ckpt_step       "${TEACHER_CKPT_STEP}" \
    --out_parquet     "${PHASE2_PARQUET}" \
    --k_teacher_steps 3 \
    --keep all \
    --tp ${TEACHER_TP} \
    --max_model_len 24576 \
    --gpu_memory_utilization 0.85 \
    --enforce_eager --dtype bfloat16 \
    --concurrency 32 \
    --pool_size 32 \
    --num_cpus ${EVAL_NUM_CPUS} \
    --seed_base 12345 \
    --temperature 0.4 --top_p 1.0 --top_k -1 \
    --max_tokens_per_turn 2048
cleanup_runtime

# =============================================================================
# Phase 3: token-budget match against P_rollout turnlevel parquet
# =============================================================================
echo ""
echo "=============================================="
echo "[Phase 3] token-match  target=${PROLLOUT_TURNLEVEL##*/}  seed=${PHASE3_SEED}  policy=${PHASE3_POLICY}"
echo "=============================================="
python -m recipe.alfworld.dagger_match_token_budget \
    --dagger_parquet "${PHASE2_PARQUET}" \
    --target_parquet "${PROLLOUT_TURNLEVEL}" \
    --out_parquet    "${PHASE3_PARQUET}" \
    --seed ${PHASE3_SEED} --match_policy ${PHASE3_POLICY}

# =============================================================================
# Phase 3.5: explode matched dagger to turn-level + concat with P_sft turnlevel
# =============================================================================
echo ""
echo "=============================================="
echo "[Phase 3.5] explode -> turn-level"
echo "=============================================="
python -m recipe.alfworld.explode_to_turn_level \
    --in_parquets "${PHASE3_PARQUET}" \
    --out_parquet "${PHASE3_EXPLODE_PARQUET}"

# Concat: P_sft turnlevel + dagger explode -> mix parquet
python -c "
import pandas as pd, os, json
psft = '${PSFT_TURNLEVEL}'
dag  = '${PHASE3_EXPLODE_PARQUET}'
out  = '${MIX_PARQUET}'
ratio = ${RATIO}
parts = []
if ratio > 0:
    assert os.path.exists(psft), psft
    a = pd.read_parquet(psft)
    parts.append(a)
    print(f'P_sft (r={ratio}%): rows={len(a)} games={a[\"gamefile_id\"].nunique()} tok={int(a[\"response_loss_ones\"].sum())}')
b = pd.read_parquet(dag)
parts.append(b)
print(f'dagger explode: rows={len(b)} games={b[\"gamefile_id\"].nunique()} tok={int(b[\"response_loss_ones\"].sum())}')
mix = pd.concat(parts, ignore_index=True)
mix.to_parquet(out, index=False)
print(f'MIX (r={ratio}%): rows={len(mix)} games={mix[\"gamefile_id\"].nunique()} tok={int(mix[\"response_loss_ones\"].sum())}')
print(f'wrote {out}')
"

echo ""
echo "=============================================="
echo "Prep stage done for ratio=${RATIO}%."
echo "MIX parquet: ${MIX_PARQUET}"
echo "Hand off to run_AB_ablate_train_eval_oci.sh with:"
echo "  RATIO=${RATIO}  MIX_PARQUET=${MIX_PARQUET}"
echo "=============================================="
exit 0
