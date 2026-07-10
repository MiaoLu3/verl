#!/bin/bash
# =============================================================================
# Continuation of test_19 (S19x128 r=90 kinf bundled ablation):
#   First run (job 4328143) hit 4h TIMEOUT after k1/k3/k5 completed and
#   kinf_lt16k SFT+merge finished but eval didn't write result.json.
# This job finishes:
#   - kinf_lt16k: eval only
#   - filterA: full SFT + merge + eval
#   - filterB: full SFT + merge + eval (parquet is non-empty for r=90, 38 rows)
# =============================================================================

#SBATCH --job-name=test_19_cont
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

BASE_CKPT=/lustre/fsw/portfolios/nvr/projects/nvr_lpr_agentic/users/miaol/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca
FINAL_BS=256
FINAL_EPOCHS=8
FINAL_LR=5e-5
NUM_GPUS=2

# Results go under the ORIGINAL test_19 results dir for unified summary
RESULTS_ROOT=${UPSTREAM}/results/S19x128_r90_kinf_ablation_4328143
mkdir -p "${RESULTS_ROOT}"

cleanup_runtime() {
    rm -f /tmp/rl-colocate-zmq-GPU-*.sock 2>/dev/null || true
    ray stop --force 2>&1 | tail -5 || true
    rm -rf /tmp/ray 2>/dev/null || true
}

do_eval_only() {
    local LABEL=$1
    local MERGED=$2
    local PER_RUN_RESULT=${RESULTS_ROOT}/${LABEL}.json
    if [ -f "${PER_RUN_RESULT}" ]; then
        echo "[${LABEL}] SKIP -- result already exists"
        return 0
    fi
    local TS=$(date +%Y%m%d_%H%M%S)
    local DUMP_DIR=${UPSTREAM}/trajectories/qwen3_0.6b_sft_S19x128_r90_kinf_v1_${LABEL}_BCplus_eval_${SLURM_JOB_ID:-local}_${TS}
    mkdir -p "${DUMP_DIR}"
    echo "=============================================="
    echo "[eval ${LABEL}]  merged=${MERGED##*/}"
    echo "=============================================="
    cleanup_runtime
    python -m recipe.alfworld.eval_standalone \
        --model_path "${MERGED}" \
        --tp 1 --max_model_len 16384 \
        --gpu_memory_utilization 0.85 \
        --enforce_eager --dtype bfloat16 \
        --alf_config_path "${ALF}/config_tw.yaml" \
        --split valid_seen \
        --pool_size 32 --concurrency 32 \
        --max_samples -1 --seed_base 1042 \
        --history_length 0 --max_steps 50 \
        --prompt_length 4096 --response_length 12288 \
        --max_assistant_turns 50 --max_user_turns 50 \
        --max_tokens_per_turn 4096 \
        --temperature 0.4 --top_p 1.0 --top_k -1 \
        --dump_dir "${DUMP_DIR}" --rollouts_per_game 8 --num_cpus 16
    cleanup_runtime
    python -m recipe.alfworld.compute_pass_at_k \
        --dump_dir "${DUMP_DIR}" --rollouts_per_game 8 --out_json "${PER_RUN_RESULT}"
    python -c "
import json
p='${PER_RUN_RESULT}'
d=json.load(open(p))
d['exp_tag']='S19x128_r90_kinf_v1_${LABEL}_BCplus'
d['merged_hf']='${MERGED}'
d['eval_dump_dir']='${DUMP_DIR}'
json.dump(d, open(p,'w'), indent=2)
print(f'[meta] annotated {p}')"
    echo "---> [${LABEL}] eval DONE"
}

do_full_variant() {
    local LABEL=$1
    local MIX_PQ=${UPSTREAM}/sft_data/dagger/BC_r90_plus_S19x128_r90_kinf_v1_${LABEL}_explode_mix.parquet
    local EXP_TAG=S19x128_r90_kinf_v1_${LABEL}_BCplus
    local CKPT_DIR=${UPSTREAM}/checkpoints/sft/qwen3_0.6b_${EXP_TAG}
    local MERGED=${UPSTREAM}/checkpoints/merged_hf/qwen3_0.6b_sft_${EXP_TAG}
    local PER_RUN_RESULT=${RESULTS_ROOT}/${LABEL}.json
    if [ -f "${PER_RUN_RESULT}" ]; then
        echo "[${LABEL}] SKIP -- result already exists"
        return 0
    fi
    if [ ! -f "${MIX_PQ}" ]; then
        echo "[${LABEL}] SKIP -- mix parquet missing"
        return 0
    fi
    local TS=$(date +%Y%m%d_%H%M%S)
    local DUMP_DIR=${UPSTREAM}/trajectories/qwen3_0.6b_sft_${EXP_TAG}_eval_${SLURM_JOB_ID:-local}_${TS}
    echo "=============================================="
    echo "[SFT+eval ${LABEL}]  mix=${MIX_PQ##*/}  bs=${FINAL_BS} ep=${FINAL_EPOCHS} lr=${FINAL_LR}"
    echo "=============================================="
    cleanup_runtime
    rm -rf "${CKPT_DIR}"
    mkdir -p "${CKPT_DIR}" "${DUMP_DIR}"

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

    local STEP=$(cat "${CKPT_DIR}/latest_checkpointed_iteration.txt")
    echo "---> [${LABEL}] SFT done. step=${STEP}"
    cleanup_runtime

    rm -rf "${MERGED}"
    python -m verl.model_merger merge --backend fsdp \
        --local_dir "${CKPT_DIR}/global_step_${STEP}" \
        --target_dir "${MERGED}" \
        --use_cpu_initialization
    cleanup_runtime

    python -m recipe.alfworld.eval_standalone \
        --model_path "${MERGED}" \
        --tp 1 --max_model_len 16384 \
        --gpu_memory_utilization 0.85 \
        --enforce_eager --dtype bfloat16 \
        --alf_config_path "${ALF}/config_tw.yaml" \
        --split valid_seen \
        --pool_size 32 --concurrency 32 \
        --max_samples -1 --seed_base 1042 \
        --history_length 0 --max_steps 50 \
        --prompt_length 4096 --response_length 12288 \
        --max_assistant_turns 50 --max_user_turns 50 \
        --max_tokens_per_turn 4096 \
        --temperature 0.4 --top_p 1.0 --top_k -1 \
        --dump_dir "${DUMP_DIR}" --rollouts_per_game 8 --num_cpus 16
    cleanup_runtime

    python -m recipe.alfworld.compute_pass_at_k \
        --dump_dir "${DUMP_DIR}" --rollouts_per_game 8 --out_json "${PER_RUN_RESULT}"
    python -c "
import json
p='${PER_RUN_RESULT}'
d=json.load(open(p))
d['exp_tag']='${EXP_TAG}'
d['mix_parquet']='${MIX_PQ}'
d['init_ckpt']='${BASE_CKPT}'
d['merged_hf']='${MERGED}'
d['final_step']=${STEP}
d['batch_size']=${FINAL_BS}
d['epochs']=${FINAL_EPOCHS}
d['lr']='${FINAL_LR}'
d['eval_dump_dir']='${DUMP_DIR}'
json.dump(d, open(p,'w'), indent=2)
print(f'[meta] annotated {p}')"
    echo "---> [${LABEL}] DONE"
}

# kinf_lt16k: SFT+merge already done from prior run, only eval needed
do_eval_only kinf_lt16k ${UPSTREAM}/checkpoints/merged_hf/qwen3_0.6b_sft_S19x128_r90_kinf_v1_kinf_lt16k_BCplus

# filterA / filterB: full SFT+merge+eval
do_full_variant filterA
do_full_variant filterB

echo ""
echo "=============================================="
echo "Summary (all variants under ${RESULTS_ROOT}):"
echo "=============================================="
for L in k1_keep k3_keep k5_keep kinf_lt16k filterA filterB; do
    F=${RESULTS_ROOT}/${L}.json
    [ -f "$F" ] && python -c "
import json
d=json.load(open('$F'))
o=d.get('overall',{})
print(f'  ${L:<14}  step={d.get(\"final_step\",\"?\"):>4}  pass@1={o.get(\"pass@1\",0):.4f}  pass@3={o.get(\"pass@3\",0):.4f}  pass@5={o.get(\"pass@5\",0):.4f}  pass@8={o.get(\"pass@8\",0):.4f}')"
done
exit 0
