#!/bin/bash
# =============================================================================
# DAgger Phase 4 ONLY (SFT + merge + eval + pass@k) on OCI.
#
# Useful when Phase 1-3 already produced a matched parquet on disk and we
# only want to re-run training (e.g. to sweep batch size, lr, epochs).
# Reuses PretokenizedSFTDataset on the given parquet -- format is
# pipeline-agnostic (single-step xtok, k-step xtok, or Qwen3 single-family
# all share the same tokens_input_ids/tokens_loss_mask schema).
#
# Required env:
#   PHASE3_PARQUET   path to the matched parquet (must have tokens_input_ids
#                    and tokens_loss_mask columns)
#   INIT_CKPT        student ckpt to continue from
#   EXP_TAG          unique tag for this Phase 4 run
#
# Optional env:
#   BS=150  EPOCHS=16  NUM_GPUS_PHASE4=4  LR=8e-6
#   EVAL_TP=2  EVAL_CONCURRENCY=128  EVAL_POOL=64  EVAL_NUM_CPUS=16
#   EVAL_ROLLOUTS=8
#
# Usage:
#   PHASE3_PARQUET=/path/to/p3_matched.parquet \
#   INIT_CKPT=/path/to/qwen2.5_0.5b_sft_A \
#   EXP_TAG=qwen2.5_0.5b_dagger_..._bs75_v1 \
#   BS=75 \
#   sbatch recipe/alfworld/run_dagger_phase4_only_oci.sh
# =============================================================================

#SBATCH --job-name=alfworld-dagger-phase4-only-oci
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
echo "DAgger Phase 4 only (SFT + merge + eval) on OCI"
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

# ---- required env ----
PHASE3_PARQUET="${PHASE3_PARQUET:?PHASE3_PARQUET must be set (path to matched p3 parquet)}"
INIT_CKPT="${INIT_CKPT:?INIT_CKPT must be set (path to student merged_hf ckpt)}"
EXP_TAG="${EXP_TAG:?EXP_TAG must be set (unique tag for this Phase 4 run)}"

ALF_CONFIG_PATH="${ALF_CONFIG_PATH:-${ALFWORLD_RECIPE}/config_tw.yaml}"
EPOCHS=${EPOCHS:-16}
BS=${BS:-150}
LR=${LR:-8e-6}
NUM_GPUS_PHASE4=${NUM_GPUS_PHASE4:-4}
EVAL_ROLLOUTS=${EVAL_ROLLOUTS:-8}
EVAL_POOL=${EVAL_POOL:-64}
EVAL_CONCURRENCY=${EVAL_CONCURRENCY:-128}
EVAL_NUM_CPUS=${EVAL_NUM_CPUS:-16}
EVAL_TP=${EVAL_TP:-2}

PROJECT_NAME="verl_agent_alfworld_sft"
TS="$(date +%Y%m%d_%H%M%S)"
JOB="${SLURM_JOB_ID:-local}"
SFT_CKPT_DIR="${UPSTREAM_VERL}/checkpoints/sft/${EXP_TAG}"
SFT_MERGED="${UPSTREAM_VERL}/checkpoints/merged_hf/${EXP_TAG}"
EVAL_DUMP_DIR="${UPSTREAM_VERL}/trajectories/${EXP_TAG}_eval_${JOB}_${TS}"
RESULTS_DIR="${UPSTREAM_VERL}/results/dagger_phase4_${EXP_TAG}_${JOB}"
RESULT_JSON="${RESULTS_DIR}/result.json"
mkdir -p "${RESULTS_DIR}"

echo "exp_tag           : ${EXP_TAG}"
echo "phase3 parquet    : ${PHASE3_PARQUET}"
echo "init_ckpt         : ${INIT_CKPT}"
echo "bs / epochs / lr  : ${BS} / ${EPOCHS} / ${LR}"
echo "sft ckpt          : ${SFT_CKPT_DIR}"
echo "merged hf         : ${SFT_MERGED}"
echo "eval dump         : ${EVAL_DUMP_DIR}"
echo "results           : ${RESULTS_DIR}"

python -c "import verl; print(f'verl OK: {verl.__file__}')"
python -c "from verl.trainer.sft_trainer import SFTTrainer; print('SFTTrainer OK')"
python -c "from recipe.alfworld.pretokenized_sft_dataset import PretokenizedSFTDataset; print('PretokenizedSFTDataset OK')"

test -f "${PHASE3_PARQUET}"        || { echo "ERROR: PHASE3_PARQUET missing: ${PHASE3_PARQUET}"; exit 1; }
test -d "${INIT_CKPT}"             || { echo "ERROR: INIT_CKPT missing: ${INIT_CKPT}"; exit 1; }
test -f "${INIT_CKPT}/model.safetensors" || { echo "ERROR: INIT_CKPT has no model.safetensors"; exit 1; }
test -f "${ALF_CONFIG_PATH}"       || { echo "ERROR: ALF_CONFIG_PATH missing: ${ALF_CONFIG_PATH}"; exit 1; }

cleanup_runtime() {
    rm -f /tmp/rl-colocate-zmq-GPU-*.sock 2>/dev/null || true
    ray stop --force 2>&1 | tail -5 || true
    rm -rf /tmp/ray 2>/dev/null || true
}
cleanup_runtime
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true

# ---- Phase 4a: SFT ----
rm -rf "${SFT_CKPT_DIR}"
mkdir -p "${SFT_CKPT_DIR}"
echo ""
echo "=============================================="
echo "[Phase 4a] SFT init=${INIT_CKPT##*/}  bs=${BS}  epochs=${EPOCHS}  lr=${LR}  num_gpus=${NUM_GPUS_PHASE4}"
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
    optim.lr=${LR} \
    optim.lr_warmup_steps_ratio=0.05 \
    optim.weight_decay=0.01 \
    optim.betas="[0.9,0.95]" \
    optim.clip_grad=1.0 \
    optim.lr_scheduler_type=cosine \
    optim.min_lr_ratio=0.1 \
    trainer.project_name="${PROJECT_NAME}" \
    trainer.experiment_name="sft_${EXP_TAG}" \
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

# ---- Phase 4b: merge ----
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

# ---- Phase 4c: eval valid_seen ----
mkdir -p "${EVAL_DUMP_DIR}"
echo ""
echo "=============================================="
echo "[Phase 4c] Eval merged on valid_seen, ${EVAL_ROLLOUTS} rollouts/game, tp=${EVAL_TP}, concurrency=${EVAL_CONCURRENCY}"
echo "=============================================="
python -m recipe.alfworld.eval_standalone \
    --model_path "${SFT_MERGED}" \
    --tp ${EVAL_TP} \
    --max_model_len 16384 \
    --gpu_memory_utilization 0.85 \
    --enforce_eager --dtype bfloat16 \
    --alf_config_path "${ALF_CONFIG_PATH}" \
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

# ---- Phase 4d: pass@k ----
echo ""
echo "=============================================="
echo "[Phase 4d] pass@k -> ${RESULT_JSON}"
echo "=============================================="
python -m recipe.alfworld.compute_pass_at_k \
    --dump_dir "${EVAL_DUMP_DIR}" \
    --rollouts_per_game ${EVAL_ROLLOUTS} \
    --out_json "${RESULT_JSON}"

python -c "
import json
p = '${RESULT_JSON}'
with open(p) as f: d = json.load(f)
d['family']             = 'phase4_only'
d['exp_tag']            = '${EXP_TAG}'
d['init_ckpt']          = '${INIT_CKPT}'
d['phase3_parquet']     = '${PHASE3_PARQUET}'
d['sft_ckpt_dir']       = '${SFT_CKPT_DIR}'
d['merged_hf']          = '${SFT_MERGED}'
d['eval_dump_dir']      = '${EVAL_DUMP_DIR}'
d['epochs']             = ${EPOCHS}
d['batch_size']         = ${BS}
d['lr']                 = '${LR}'
d['final_step']         = ${STEP}
with open(p, 'w') as f: json.dump(d, f, indent=2)
print(f'[meta] annotated {p}')
"

EXIT_CODE=$?
echo ""
echo "=============================================="
echo "DAgger Phase 4 only (OCI) exited with code ${EXIT_CODE}"
echo "Results JSON: ${RESULT_JSON}"
echo "Merged HF   : ${SFT_MERGED}"
echo "=============================================="
exit ${EXIT_CODE}
