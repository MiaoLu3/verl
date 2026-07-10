#!/bin/bash
# =============================================================================
# DAgger SFT: continue-training the A-only SFT student on the Phase-3 matched
# DAgger parquet (token-budget-matched to S35x64 1rollout B). 16 epochs, OCI.
#
# Pipeline:
#   1. SFT(SFT_A_ckpt, dagger_matched_parquet, 16 epochs, bs=16)
#   2. Merge final FSDP shards -> HF
#   3. Eval merged ckpt on valid_seen, 8 rollouts/game
#   4. compute pass@k
#
# Comparison setup (same trainable_token budget):
#   • Direct baseline:  SFT(base, S35x64_1rollout_A+B, 16ep) → pass@1=0.742  (already done)
#   • DAgger (this):    SFT(SFT_A_16ep, dagger_matched_to_B, 16ep)
#
# Step counts (bs=16, 16 epochs):
#   dagger matched parquet: 750 rows → 47 step/epoch × 16 = 752 steps total
#   direct SFT-A+B:         128 rows →  8 step/epoch × 16 = 128 steps total
#   trainable_tokens both ≈ 140k per epoch (matched by Phase 3)
#
# Wall time estimate:
#   SFT 752 steps × ~5-10s = ~1-2h; Eval ~25 min; Total ~1.5-2.5h. interactive 4h plenty.
#
# Usage:
#   sbatch recipe/alfworld/run_sft_qwen3_0.6b_dagger_init_A_on_B_16ep_oci.sh
# =============================================================================

#SBATCH --job-name=alfworld-sft-qwen3-0.6b-dagger-init-A-on-B-16ep-oci
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#SBATCH -A nvr_lpr_agentic
#SBATCH -p interactive
#SBATCH -N 1
#SBATCH -G 2
#SBATCH --cpus-per-task=32
#SBATCH --mem=720G
#SBATCH --time=04:00:00

set -eo pipefail

echo "=============================================="
echo "ALFWorld DAgger SFT (Qwen3-0.6B, init from SFT-A 16ep, on B-matched dagger, 16ep)  (OCI)"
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

# ---- experiment knobs ----
INIT_CKPT="${INIT_CKPT:-${UPSTREAM_VERL}/checkpoints/merged_hf/qwen3_0.6b_sft_S35x64_fwon8_prop_v1_A_1r_16ep_oci_v1}"
DAGGER_PARQUET="${DAGGER_PARQUET:-${UPSTREAM_VERL}/sft_data/dagger/qwen3_0.6b_A_1r_16ep_on_B_step570_T0.4_matched_to_B_1rollout_seed42.parquet}"
NUM_GPUS=${NUM_GPUS:-2}
EPOCHS=${EPOCHS:-16}
BS=${BS:-16}
LR=${LR:-8e-6}
ROLLOUTS=${ROLLOUTS:-8}
EVAL_POOL=${EVAL_POOL:-32}
EVAL_CONCURRENCY=${EVAL_CONCURRENCY:-32}
EVAL_NUM_CPUS=${EVAL_NUM_CPUS:-16}
EVAL_TP=${EVAL_TP:-1}
EXP_TAG=${EXP_TAG:-dagger_init_A_on_B_seed42_v1}

PROJECT_NAME="verl_agent_alfworld_sft"
EXP_NAME="sft_qwen3_0.6b_${EXP_TAG}"
CKPT_DIR="${UPSTREAM_VERL}/checkpoints/sft/qwen3_0.6b_${EXP_TAG}"
MERGED="${UPSTREAM_VERL}/checkpoints/merged_hf/qwen3_0.6b_sft_${EXP_TAG}"
RESULTS_DIR="${UPSTREAM_VERL}/results/dagger_sft_qwen3_0.6b_${EXP_TAG}_${SLURM_JOB_ID:-local}"
TS="$(date +%Y%m%d_%H%M%S)"
DUMP_DIR="${UPSTREAM_VERL}/trajectories/qwen3_0.6b_sft_${EXP_TAG}_eval_${SLURM_JOB_ID:-local}_${TS}"
PER_RUN_RESULT="${RESULTS_DIR}/dagger_init_A_on_B.json"

mkdir -p "${RESULTS_DIR}"
echo "init_ckpt:        ${INIT_CKPT}"
echo "dagger_parquet:   ${DAGGER_PARQUET}"
echo "ckpt_dir:         ${CKPT_DIR}"
echo "merged hf:        ${MERGED}"
echo "results dir:      ${RESULTS_DIR}"
echo "dump dir (eval):  ${DUMP_DIR}"

# Fail-fast: imports + critical paths
python -c "import verl; assert verl.__file__.startswith('${UPSTREAM_VERL}/verl/'), f'wrong verl: {verl.__file__}'; print(f'verl OK: {verl.__file__}')"
python -c "from verl.trainer.sft_trainer import SFTTrainer; print('SFTTrainer OK')"
python -c "from recipe.alfworld.pretokenized_sft_dataset import PretokenizedSFTDataset; print('PretokenizedSFTDataset OK')"
python -c "from recipe.alfworld.eval_standalone import parse_args; print('eval_standalone OK')"
python -c "from recipe.alfworld.compute_pass_at_k import pass_at_k; print('pass@k OK')"
test -d "${INIT_CKPT}"      || { echo "ERROR: init_ckpt missing: ${INIT_CKPT}"; exit 1; }
test -f "${INIT_CKPT}/model.safetensors" || { echo "ERROR: init_ckpt has no model.safetensors: ${INIT_CKPT}"; exit 1; }
test -f "${DAGGER_PARQUET}" || { echo "ERROR: dagger_parquet missing: ${DAGGER_PARQUET}"; exit 1; }

# Sanity-print parquet stats
python -c "
import pyarrow.parquet as pq
t = pq.read_table('${DAGGER_PARQUET}', columns=['response_loss_ones','gamefile_id'])
n = t.num_rows
toks = sum(t.column('response_loss_ones').to_pylist())
gids = len(set(t.column('gamefile_id').to_pylist()))
print(f'[dagger parquet] rows={n} unique_gids={gids} trainable_tokens={toks}')
"

cleanup_runtime() {
    rm -f /tmp/rl-colocate-zmq-GPU-*.sock 2>/dev/null || true
    ray stop --force 2>&1 | tail -5 || true
    rm -rf /tmp/ray 2>/dev/null || true
}

cleanup_runtime
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true

# ---- 1. SFT ----
rm -rf "${CKPT_DIR}"
mkdir -p "${CKPT_DIR}"

echo ""
echo "=============================================="
echo "[1/4] SFT  init=${INIT_CKPT##*/}  bs=${BS}  epochs=${EPOCHS}"
echo "=============================================="
torchrun --standalone --nnodes=1 --nproc-per-node=${NUM_GPUS} \
    -m verl.trainer.sft_trainer \
    data.train_files="[${DAGGER_PARQUET}]" \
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
    trainer.experiment_name="${EXP_NAME}" \
    trainer.total_epochs=${EPOCHS} \
    trainer.save_freq=after_each_epoch \
    trainer.test_freq=-1 \
    trainer.logger=['console','wandb'] \
    trainer.default_local_dir="${CKPT_DIR}" \
    trainer.resume_mode=auto \
    trainer.nnodes=1 \
    trainer.n_gpus_per_node=${NUM_GPUS}

STEP=$(cat "${CKPT_DIR}/latest_checkpointed_iteration.txt")
echo "---> SFT done. final step=${STEP}"

cleanup_runtime

# ---- 2. Merge final ckpt to HF ----
rm -rf "${MERGED}"
echo ""
echo "=============================================="
echo "[2/4] Merge global_step_${STEP} -> ${MERGED##*/}"
echo "=============================================="
python -m verl.model_merger merge --backend fsdp \
    --local_dir "${CKPT_DIR}/global_step_${STEP}" \
    --target_dir "${MERGED}" \
    --use_cpu_initialization

cleanup_runtime

# ---- 3. Eval on valid_seen (8 rollouts/game) ----
mkdir -p "${DUMP_DIR}"
echo ""
echo "=============================================="
echo "[3/4] Eval merged ckpt on valid_seen, ${ROLLOUTS} rollouts/game"
echo "=============================================="
python -m recipe.alfworld.eval_standalone \
    --model_path "${MERGED}" \
    --tp ${EVAL_TP} \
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
    --dump_dir "${DUMP_DIR}" \
    --rollouts_per_game ${ROLLOUTS} \
    --num_cpus ${EVAL_NUM_CPUS}

cleanup_runtime

# ---- 4. pass@k ----
echo ""
echo "=============================================="
echo "[4/4] pass@k -> ${PER_RUN_RESULT}"
echo "=============================================="
python -m recipe.alfworld.compute_pass_at_k \
    --dump_dir "${DUMP_DIR}" \
    --rollouts_per_game ${ROLLOUTS} \
    --out_json "${PER_RUN_RESULT}"

# Annotate result JSON with metadata
python -c "
import json
p = '${PER_RUN_RESULT}'
with open(p) as f: d = json.load(f)
d['exp_tag']        = '${EXP_TAG}'
d['init_ckpt']      = '${INIT_CKPT}'
d['dagger_parquet'] = '${DAGGER_PARQUET}'
d['epochs']         = ${EPOCHS}
d['batch_size']     = ${BS}
d['final_step']     = ${STEP}
d['ckpt_dir']       = '${CKPT_DIR}'
d['merged_hf']      = '${MERGED}'
d['eval_dump_dir']  = '${DUMP_DIR}'
with open(p, 'w') as f: json.dump(d, f, indent=2)
print(f'[meta] annotated {p}')
"

EXIT_CODE=$?
echo ""
echo "=============================================="
echo "DAgger SFT pipeline (OCI) exited with code ${EXIT_CODE}"
echo "Results JSON: ${PER_RUN_RESULT}"
echo "Merged HF   : ${MERGED}"
echo "=============================================="
exit ${EXIT_CODE}
