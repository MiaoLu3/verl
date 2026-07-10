#!/bin/bash
# =============================================================================
# Bundled S19x128 r=90% k-ablation pipeline (single sbatch, sequential):
#   Phase 2 (kinf) -> truncate (k=1/3/5/inf keep) + filter (A/B)
#   -> explode -> concat with psft_r90 BC -> 6x (SFT + merge + eval + pass@k)
#
# Single job, 2 GPUs. Job name: test_19
# =============================================================================

#SBATCH --job-name=test_19
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#SBATCH -A nvr_lpr_agentic
#SBATCH -p interactive
#SBATCH -N 1
#SBATCH -G 2
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --time=04:00:00

set -eo pipefail

echo "=============================================="
echo "test_19 :: S19x128 r=90 k-ablation bundle"
echo "Job ID:  ${SLURM_JOB_ID:-local}"
echo "Node:    ${SLURMD_NODENAME:-local}"
echo "GPUs:    ${SLURM_GPUS_ON_NODE:-unknown}"
echo "=============================================="

source ~/.bashrc
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /lustre/fs1/portfolios/nvr/projects/nvr_lpr_agentic/users/miaol/conda_envs/verl-agent
set -u

UPSTREAM=/lustre/fs1/portfolios/nvr/projects/nvr_lpr_agentic/users/miaol/verl
ALF=${UPSTREAM}/recipe/alfworld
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

# ---- inputs ----
STUDENT_MODEL=${UPSTREAM}/checkpoints/merged_hf/qwen3_0.6b_sft_S19x128_psft_r90_v1
STUDENT_RUN_DIR=${UPSTREAM}/student_rollouts/S19x128_AB_ablate_r90_p1_4248372_20260506_060559
TEACHER_MODEL=${UPSTREAM}/checkpoints/merged_hf/qwen3_8b_rl_step570
BC_PARQUET=${UPSTREAM}/sft_data/splits/S19x128_AB_ablate/psft_r90_turnlevel.parquet
BASE_CKPT=/lustre/fsw/portfolios/nvr/projects/nvr_lpr_agentic/users/miaol/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca

# ---- outputs ----
SCHEME_TAG=S19x128_r90
KINF_TAG=${SCHEME_TAG}_kinf_v1
KINF_PARQUET=${UPSTREAM}/sft_data/dagger/${KINF_TAG}_kmax50_step570_T0.4.parquet

# Hyperparams
FINAL_BS=256
FINAL_EPOCHS=8
FINAL_LR=5e-5
NUM_GPUS=2

for D in "${STUDENT_MODEL}" "${STUDENT_RUN_DIR}" "${TEACHER_MODEL}" "${BASE_CKPT}"; do
    test -d "$D" || { echo "ERROR missing: $D"; exit 1; }
done
test -f "${BC_PARQUET}" || { echo "ERROR missing BC: ${BC_PARQUET}"; exit 1; }

echo "STUDENT_MODEL = ${STUDENT_MODEL}"
echo "STUDENT_RUN   = ${STUDENT_RUN_DIR}"
echo "TEACHER_MODEL = ${TEACHER_MODEL}"
echo "BC_PARQUET    = ${BC_PARQUET}"
echo "BASE_CKPT     = ${BASE_CKPT}"
echo "KINF_PARQUET  = ${KINF_PARQUET}"
echo "FINAL_BS/EP/LR= ${FINAL_BS}/${FINAL_EPOCHS}/${FINAL_LR}  NUM_GPUS=${NUM_GPUS}"

python -c "import verl; print(f'verl OK: {verl.__file__}')"
python -c "from recipe.alfworld.dagger_teacher_label_xtok_kinf import parse_args; print('kinf labeler OK')"
python -c "from recipe.alfworld.dagger_truncate_kinf_to_k import truncate_row; print('truncate OK')"
python -c "from recipe.alfworld.explode_to_turn_level import explode_row; print('explode OK')"
python -c "from verl.trainer.sft_trainer import SFTTrainer; print('SFTTrainer OK')"
python -c "from recipe.alfworld.eval_standalone import parse_args; print('eval_standalone OK')"

cleanup_runtime() {
    rm -f /tmp/rl-colocate-zmq-GPU-*.sock 2>/dev/null || true
    ray stop --force 2>&1 | tail -5 || true
    rm -rf /tmp/ray 2>/dev/null || true
}

# =============================================================================
# Phase 2: kinf labeling (skip if output already exists)
# =============================================================================
echo ""
echo "=============================================="
echo "[Phase 2] kinf labeling (tp=2, k_max=50)"
echo "=============================================="
if [ -f "${KINF_PARQUET}" ]; then
    echo "[Phase 2] reusing existing kinf parquet: ${KINF_PARQUET}"
else
    cleanup_runtime
    nvidia-smi --query-gpu=name,memory.total --format=csv || true
    python -m recipe.alfworld.dagger_teacher_label_xtok_kinf \
        --student_run_dir "${STUDENT_RUN_DIR}" \
        --student_model   "${STUDENT_MODEL}" \
        --teacher_model   "${TEACHER_MODEL}" \
        --alf_config_path "${ALF}/config_tw.yaml" \
        --out_parquet     "${KINF_PARQUET}" \
        --k_max 50 --max_assistant_turns 50 \
        --keep all \
        --tp 2 --max_model_len 24576 \
        --gpu_memory_utilization 0.85 \
        --enforce_eager --dtype bfloat16 \
        --concurrency 16 \
        --temperature 0.4 --top_p 1.0 --top_k -1 \
        --max_tokens_per_turn 2048
    cleanup_runtime
fi

# =============================================================================
# Truncate + filter -> 6 multi-turn parquets
# =============================================================================
echo ""
echo "=============================================="
echo "[Variants] truncate + filter"
echo "=============================================="

DAG_DIR=${UPSTREAM}/sft_data/dagger
for K in 1 3 5; do
    python -m recipe.alfworld.dagger_truncate_kinf_to_k \
        --kinf_parquet  "${KINF_PARQUET}" \
        --student_model "${STUDENT_MODEL}" \
        --k ${K} --keep_partial keep \
        --out_parquet   "${DAG_DIR}/${KINF_TAG}_k${K}_keep.parquet"
done

# kinf (lt16k) and filter A/B all from one python pass on the source kinf parquet
python <<PY
import pandas as pd
df = pd.read_parquet("${KINF_PARQUET}")
sub = df[df["k_eff"] >= 1].copy()
# kinf with seq_len <= 16384 filter
unfilt = sub[sub["pretok_input_len"] <= 16384].reset_index(drop=True)
unfilt.to_parquet("${DAG_DIR}/${KINF_TAG}_kinf_lt16k.parquet", index=False)
print(f"kinf_lt16k:  rows={len(unfilt)} tok={int(unfilt['response_loss_ones'].sum())}")
# Filter A
fA = sub[(sub["stop_reason"] == "env_done") & (sub["pretok_input_len"] <= 16384)].reset_index(drop=True)
fA.to_parquet("${DAG_DIR}/${KINF_TAG}_filterA_tsucc_lt16k.parquet", index=False)
print(f"filterA:     rows={len(fA)} tok={int(fA['response_loss_ones'].sum())}")
# Filter B
fB = sub[(sub["stop_reason"] == "env_done") & (~sub["student_won"]) & (sub["pretok_input_len"] <= 16384)].reset_index(drop=True)
fB.to_parquet("${DAG_DIR}/${KINF_TAG}_filterB_tsucc_sfail_lt16k.parquet", index=False)
print(f"filterB:     rows={len(fB)} tok={int(fB['response_loss_ones'].sum())}")
PY

# =============================================================================
# Explode each -> turn-level (skip empty parquets to avoid sys.exit in explode)
# =============================================================================
echo ""
echo "=============================================="
echo "[Variants] explode -> turn-level"
echo "=============================================="
VARIANTS=(k1_keep k3_keep k5_keep kinf_lt16k filterA_tsucc_lt16k filterB_tsucc_sfail_lt16k)
for VAR in "${VARIANTS[@]}"; do
    IN_PQ="${DAG_DIR}/${KINF_TAG}_${VAR}.parquet"
    OUT_PQ="${DAG_DIR}/${KINF_TAG}_${VAR}_explode_turnlevel.parquet"
    # check row count of input
    NROWS=$(python -c "import pandas as pd; print(len(pd.read_parquet('${IN_PQ}')))" 2>/dev/null || echo 0)
    if [ "${NROWS}" = "0" ]; then
        echo "[Variants] SKIP ${VAR}: input has 0 rows"
        continue
    fi
    python -m recipe.alfworld.explode_to_turn_level \
        --in_parquets "${IN_PQ}" \
        --out_parquet "${OUT_PQ}"
done

# =============================================================================
# Concat with BC psft_r90_turnlevel -> 6 mix parquets
# =============================================================================
echo ""
echo "=============================================="
echo "[Variants] concat BC + dagger -> mix parquets"
echo "=============================================="
python <<PY
import os, pandas as pd
a = pd.read_parquet("${BC_PARQUET}")
for VAR, LABEL in [
    ("k1_keep", "k1_keep"),
    ("k3_keep", "k3_keep"),
    ("k5_keep", "k5_keep"),
    ("kinf_lt16k", "kinf_lt16k"),
    ("filterA_tsucc_lt16k", "filterA"),
    ("filterB_tsucc_sfail_lt16k", "filterB"),
]:
    exp_pq = f"${DAG_DIR}/${KINF_TAG}_{VAR}_explode_turnlevel.parquet"
    if not os.path.exists(exp_pq):
        print(f"{LABEL:<14}  SKIP (no exploded parquet -- variant was empty)")
        continue
    d = pd.read_parquet(exp_pq)
    if len(d) == 0:
        print(f"{LABEL:<14}  SKIP (exploded parquet has 0 rows)")
        continue
    common = [c for c in a.columns if c in d.columns]
    mix = pd.concat([a[common], d[common]], ignore_index=True)
    out = f"${DAG_DIR}/BC_r90_plus_${KINF_TAG}_{LABEL}_explode_mix.parquet"
    mix.to_parquet(out, index=False)
    print(f"{LABEL:<14}  BC={len(a)}r/{int(a['response_loss_ones'].sum())}tok + dagger={len(d)}r/{int(d['response_loss_ones'].sum())}tok = MIX {len(mix)}r/{int(mix['response_loss_ones'].sum())}tok  max_pretok={int(mix['pretok_input_len'].max())}")
PY

# =============================================================================
# For each variant, sequential: SFT + merge + eval + pass@k
# =============================================================================
RESULTS_ROOT=${UPSTREAM}/results/${SCHEME_TAG}_kinf_ablation_${SLURM_JOB_ID:-local}
mkdir -p "${RESULTS_ROOT}"

for LABEL in k1_keep k3_keep k5_keep kinf_lt16k filterA filterB; do
    MIX_PQ=${UPSTREAM}/sft_data/dagger/BC_r90_plus_${KINF_TAG}_${LABEL}_explode_mix.parquet
    if [ ! -f "${MIX_PQ}" ]; then
        echo "[SFT+eval ${LABEL}] SKIP -- mix parquet missing (variant was empty)"
        continue
    fi
    EXP_TAG=${SCHEME_TAG}_kinf_v1_${LABEL}_BCplus
    CKPT_DIR=${UPSTREAM}/checkpoints/sft/qwen3_0.6b_${EXP_TAG}
    MERGED=${UPSTREAM}/checkpoints/merged_hf/qwen3_0.6b_sft_${EXP_TAG}
    TS=$(date +%Y%m%d_%H%M%S)
    DUMP_DIR=${UPSTREAM}/trajectories/qwen3_0.6b_sft_${EXP_TAG}_eval_${SLURM_JOB_ID:-local}_${TS}
    PER_RUN_RESULT=${RESULTS_ROOT}/${LABEL}.json

    echo ""
    echo "=============================================="
    echo "[SFT+eval ${LABEL}] mix=${MIX_PQ##*/}"
    echo "  ckpt=${CKPT_DIR##*/}  bs=${FINAL_BS} ep=${FINAL_EPOCHS} lr=${FINAL_LR}"
    echo "=============================================="

    cleanup_runtime
    rm -rf "${CKPT_DIR}"
    mkdir -p "${CKPT_DIR}" "${DUMP_DIR}"

    # ---- SFT ----
    torchrun --standalone --nnodes=1 --nproc-per-node=${NUM_GPUS} \
        -m verl.trainer.sft_trainer \
        data.train_files="[${MIX_PQ}]" \
        data.val_files=null \
        data.train_batch_size=${FINAL_BS} \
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
        optim.lr=${FINAL_LR} \
        optim.lr_warmup_steps_ratio=0.05 \
        optim.weight_decay=0.01 \
        optim.betas="[0.9,0.95]" \
        optim.clip_grad=1.0 \
        optim.lr_scheduler_type=cosine \
        optim.min_lr_ratio=0.1 \
        trainer.project_name="verl_agent_alfworld_sft" \
        trainer.experiment_name="sft_${EXP_TAG}" \
        trainer.total_epochs=${FINAL_EPOCHS} \
        trainer.save_freq=after_each_epoch \
        trainer.test_freq=-1 \
        trainer.logger=['console','wandb'] \
        trainer.default_local_dir="${CKPT_DIR}" \
        trainer.resume_mode=auto \
        trainer.nnodes=1 \
        trainer.n_gpus_per_node=${NUM_GPUS}

    STEP=$(cat "${CKPT_DIR}/latest_checkpointed_iteration.txt")
    echo "---> [${LABEL}] SFT done. step=${STEP}"

    cleanup_runtime

    # ---- Merge ----
    rm -rf "${MERGED}"
    python -m verl.model_merger merge --backend fsdp \
        --local_dir "${CKPT_DIR}/global_step_${STEP}" \
        --target_dir "${MERGED}" \
        --use_cpu_initialization

    cleanup_runtime

    # ---- Eval valid_seen ----
    python -m recipe.alfworld.eval_standalone \
        --model_path "${MERGED}" \
        --tp 1 \
        --max_model_len 16384 \
        --gpu_memory_utilization 0.85 \
        --enforce_eager --dtype bfloat16 \
        --alf_config_path "${ALF}/config_tw.yaml" \
        --split valid_seen \
        --pool_size 32 --concurrency 32 \
        --max_samples -1 \
        --seed_base 1042 \
        --history_length 0 --max_steps 50 \
        --prompt_length 4096 --response_length 12288 \
        --max_assistant_turns 50 --max_user_turns 50 \
        --max_tokens_per_turn 4096 \
        --temperature 0.4 --top_p 1.0 --top_k -1 \
        --dump_dir "${DUMP_DIR}" \
        --rollouts_per_game 8 \
        --num_cpus 16

    cleanup_runtime

    # ---- pass@k ----
    python -m recipe.alfworld.compute_pass_at_k \
        --dump_dir "${DUMP_DIR}" \
        --rollouts_per_game 8 \
        --out_json "${PER_RUN_RESULT}"

    python -c "
import json
p = '${PER_RUN_RESULT}'
with open(p) as f: d = json.load(f)
d['exp_tag']        = '${EXP_TAG}'
d['mix_parquet']    = '${MIX_PQ}'
d['init_ckpt']      = '${BASE_CKPT}'
d['merged_hf']      = '${MERGED}'
d['final_step']     = ${STEP}
d['batch_size']     = ${FINAL_BS}
d['epochs']         = ${FINAL_EPOCHS}
d['lr']             = '${FINAL_LR}'
d['eval_dump_dir']  = '${DUMP_DIR}'
with open(p, 'w') as f: json.dump(d, f, indent=2)
print(f'[meta] annotated {p}')
"
    echo "---> [${LABEL}] DONE. result=${PER_RUN_RESULT}"
done

# Final summary
echo ""
echo "=============================================="
echo "ALL DONE. summary:"
echo "=============================================="
for LABEL in k1_keep k3_keep k5_keep kinf_lt16k filterA filterB; do
    F=${RESULTS_ROOT}/${LABEL}.json
    [ -f "$F" ] && python -c "
import json
d=json.load(open('${F}'))
o=d.get('overall',{})
print(f'  ${LABEL:<14}  final_step={d.get(\"final_step\",\"?\"):>4}  pass@1={o.get(\"pass@1\",0):.4f}  pass@3={o.get(\"pass@3\",0):.4f}  pass@5={o.get(\"pass@5\",0):.4f}  pass@8={o.get(\"pass@8\",0):.4f}')
"
done

echo "Results in: ${RESULTS_ROOT}"
exit 0
