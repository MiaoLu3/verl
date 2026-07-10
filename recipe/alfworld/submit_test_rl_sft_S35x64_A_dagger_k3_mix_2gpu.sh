#!/bin/bash
# =============================================================================
# TEST RL run on Qwen3-0.6B SFT-A+DAgger-k3-mix (S35x64, current best SFT
# pass@1=0.8277, job 4184994's merged_hf).
# 2-GPU configuration — head-to-head with SFT-A+B counterpart.
# =============================================================================

#SBATCH --job-name=test_S35x64_A_turnlevel_plus_dagger_k3_explode_bs128_ep8_lr5e-5_v1
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#SBATCH -A nvr_lpr_agentic
#SBATCH -p interactive
#SBATCH -N 1
#SBATCH -G 2
#SBATCH --cpus-per-task=32
#SBATCH --mem=720G
#SBATCH --time=4:00:00

set -eo pipefail

echo "=============================================="
echo "TEST RL  init=qwen3_0.6b_sft_S35x64_A_turnlevel_plus_dagger_k3_explode_bs128_ep8_lr5e-5_v1  (OCI 2GPU)"
echo "Job ID:     ${SLURM_JOB_ID}"
echo "Node:       ${SLURMD_NODENAME}"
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
export RAY_agent_register_timeout_ms=300000
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_ENTITY=miaolu-stanford-university
export WANDB_PROJECT=verl_agent_alfworld

SFT_INIT_CKPT="${UPSTREAM_VERL}/checkpoints/merged_hf/qwen3_0.6b_sft_S35x64_A_turnlevel_plus_dagger_k3_explode_bs128_ep8_lr5e-5_v1"
if [ ! -f "${SFT_INIT_CKPT}/model.safetensors" ]; then
    echo "ERROR: SFT init ckpt missing: ${SFT_INIT_CKPT}"
    exit 1
fi
echo "SFT init ckpt:   ${SFT_INIT_CKPT}"

export ALFWORLD_TRAJ_DUMP_DIR="${UPSTREAM_VERL}/trajectories/test_rl_S35x64_A_dagger_k3_mix_bs128_ep8_lr5e-5_v1_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${ALFWORLD_TRAJ_DUMP_DIR}"
echo "Trajectory dump dir: ${ALFWORLD_TRAJ_DUMP_DIR}"

# Cleanup
rm -f /tmp/rl-colocate-zmq-GPU-*.sock 2>/dev/null || true
ray stop --force 2>&1 | tail -5 || true
rm -rf /tmp/ray 2>/dev/null || true

# Fail-fast checks
python -c "import verl; assert verl.__file__.startswith('${UPSTREAM_VERL}/verl/'); print('verl OK')"
python -c "from recipe.alfworld.alfworld_agent_loop import AlfWorldAgentLoop; print('AlfWorldAgentLoop OK')"
python -c "from transformers import AutoTokenizer, AutoConfig; AutoConfig.from_pretrained('${SFT_INIT_CKPT}'); AutoTokenizer.from_pretrained('${SFT_INIT_CKPT}'); print('SFT init ckpt loadable OK')"

GAMEFILES_ROOT="${ALFWORLD_DATA}/json_2.1.1/train_excl_S35x64_AB"
if [ ! -d "${GAMEFILES_ROOT}" ]; then
    echo "ERROR: leakage-free gamefiles dir missing: ${GAMEFILES_ROOT}"
    exit 1
fi
GAMEFILE_COUNT=$(ls "${GAMEFILES_ROOT}" | wc -l)
echo "alfworld gamefile count (leakage-free): ${GAMEFILE_COUNT}"

mkdir -p /tmp/alfworld_stub
[ -f /tmp/alfworld_stub_train.parquet ] || python -c "import pandas as pd; pd.DataFrame({'x':[0]}).to_parquet('/tmp/alfworld_stub_train.parquet')"
[ -f /tmp/alfworld_stub_val.parquet ]   || python -c "import pandas as pd; pd.DataFrame({'x':[0]}).to_parquet('/tmp/alfworld_stub_val.parquet')"

bash "${ALFWORLD_RECIPE}/run_alfworld.sh" \
    actor_rollout_ref.model.path="${SFT_INIT_CKPT}" \
    +data.alf_config_path="${ALFWORLD_RECIPE}/config_tw_excl_S35x64_AB.yaml" \
    trainer.n_gpus_per_node=2 \
    trainer.val_only=False \
    trainer.total_training_steps=null \
    trainer.total_epochs=6 \
    trainer.test_freq=5 \
    trainer.save_freq=5 \
    trainer.resume_mode=auto \
    trainer.experiment_name=test_S35x64_A_turnlevel_plus_dagger_k3_explode_bs128_ep8_lr5e-5_v1

EXIT_CODE=$?
echo "TEST RL S35x64_A_dagger_k3_mix exited with code ${EXIT_CODE}"
exit ${EXIT_CODE}
