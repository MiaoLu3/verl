#!/bin/bash
# =============================================================================
# ALFWorld RL w/ think on Qwen3-0.6B DAgger-SFT (init=A → dagger-on-B, bs=150,
# 16ep) — OCI 8 GPU.
# =============================================================================
# Mirrors submit_alfworld_qwen3_0.6b_rl_with_think_sft_S35x64_AB_16ep_oci.sh
# but starts the RL run from the DAgger-trained student (job 4160386):
#   merged_hf/qwen3_0.6b_sft_dagger_init_A_on_B_seed42_bs150_evaltp2_v1
#
# Eval: pass@1=0.7420 (matches direct SFT-AB), pass@8=0.9429.
#
# Same leakage-free RL data (config_tw_excl_S35x64_AB.yaml) as the SFT-AB RL
# run, since the DAgger student trained on dagger-labeled state prefixes from
# B's 64 games — those games shouldn't appear in RL training data either.
#
# Usage:
#   sbatch recipe/alfworld/submit_alfworld_qwen3_0.6b_rl_with_think_dagger_AB_bs150_oci.sh
# =============================================================================

#SBATCH --job-name=alfworld-qwen3-0.6b-rl-wt-dagger-AB-bs150-oci
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#SBATCH -A nvr_lpr_agentic
#SBATCH -p interactive
#SBATCH -N 1
#SBATCH -G 8
#SBATCH --cpus-per-task=32
#SBATCH --mem=720G
#SBATCH --time=4:00:00

set -eo pipefail

echo "=============================================="
echo "ALFWorld Qwen3-0.6B RL w/ think -- DAgger init (A→B bs=150 16ep)  (OCI, 8GPU)"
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

# DAgger-SFT-merged HF init checkpoint
SFT_INIT_CKPT="${UPSTREAM_VERL}/checkpoints/merged_hf/qwen3_0.6b_sft_dagger_init_A_on_B_seed42_bs150_evaltp2_v1"
if [ ! -f "${SFT_INIT_CKPT}/model.safetensors" ]; then
    echo "ERROR: DAgger SFT init ckpt missing: ${SFT_INIT_CKPT}"
    exit 1
fi
echo "DAgger SFT init ckpt:   ${SFT_INIT_CKPT}"

# Local JSONL trajectory dumper
export ALFWORLD_TRAJ_DUMP_DIR="${UPSTREAM_VERL}/trajectories/qwen3_0.6b_rl_wt_dagger_AB_bs150_oci_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${ALFWORLD_TRAJ_DUMP_DIR}"
echo "Trajectory dump dir: ${ALFWORLD_TRAJ_DUMP_DIR}"

echo "Working dir:     $(pwd)"
echo "Python:          $(which python)"
echo "HF_HOME:         ${HF_HOME}"
echo "ALFWORLD_DATA:   ${ALFWORLD_DATA}"

# Cleanup
echo "--- pre-run cleanup ---"
rm -f /tmp/rl-colocate-zmq-GPU-*.sock 2>/dev/null || true
ray stop --force 2>&1 | tail -5 || true
rm -rf /tmp/ray 2>/dev/null || true
echo "ray: clean"

# Fail-fast checks
python -c "import verl; assert verl.__file__.startswith('${UPSTREAM_VERL}/verl/'), f'wrong verl: {verl.__file__}'; print(f'verl OK: {verl.__file__}')"
python -c "from recipe.alfworld.alfworld_agent_loop import AlfWorldAgentLoop; print('AlfWorldAgentLoop OK')"
python -c "from recipe.alfworld.alfworld_dataset import AlfWorldDataset; print('AlfWorldDataset OK')"
python -c "import vllm, torch, transformers, ray; print(f'vllm={vllm.__version__} torch={torch.__version__} transformers={transformers.__version__} ray={ray.__version__}')"
python -c "from transformers import AutoTokenizer, AutoConfig; AutoConfig.from_pretrained('${SFT_INIT_CKPT}'); AutoTokenizer.from_pretrained('${SFT_INIT_CKPT}'); print('DAgger SFT init ckpt loadable OK')"

GAMEFILES_ROOT="${ALFWORLD_DATA}/json_2.1.1/train_excl_S35x64_AB"
if [ ! -d "${GAMEFILES_ROOT}" ]; then
    echo "ERROR: leakage-free gamefiles dir missing: ${GAMEFILES_ROOT}"
    exit 1
fi
GAMEFILE_COUNT=$(ls "${GAMEFILES_ROOT}" | wc -l)
if [ "${GAMEFILE_COUNT}" -le 0 ]; then
    echo "ERROR: gamefiles empty: ${GAMEFILES_ROOT}"
    exit 1
fi
echo "alfworld gamefile count (leakage-free): ${GAMEFILE_COUNT}"

mkdir -p /tmp/alfworld_stub
[ -f /tmp/alfworld_stub_train.parquet ] || python -c "import pandas as pd; pd.DataFrame({'x':[0]}).to_parquet('/tmp/alfworld_stub_train.parquet')"
[ -f /tmp/alfworld_stub_val.parquet ]   || python -c "import pandas as pd; pd.DataFrame({'x':[0]}).to_parquet('/tmp/alfworld_stub_val.parquet')"

echo "=============================================="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
echo "=============================================="

# Same RL config as the SFT-AB run, but model.path is the DAgger ckpt and
# experiment_name is distinct so we don't collide with the SFT-AB RL ckpts.
bash "${ALFWORLD_RECIPE}/run_alfworld.sh" \
    actor_rollout_ref.model.path="${SFT_INIT_CKPT}" \
    +data.alf_config_path="${ALFWORLD_RECIPE}/config_tw_excl_S35x64_AB.yaml" \
    trainer.n_gpus_per_node=8 \
    trainer.val_only=False \
    trainer.total_training_steps=null \
    trainer.total_epochs=5 \
    trainer.test_freq=5 \
    trainer.save_freq=5 \
    trainer.resume_mode=auto \
    trainer.experiment_name=agent_loop_qwen3_0.6b_rl_with_think_dagger_AB_bs150_oci

EXIT_CODE=$?
echo "=============================================="
echo "ALFWorld Qwen3-0.6B RL w/ think DAgger-init (OCI, 8GPU) exited with code ${EXIT_CODE}"
echo "=============================================="
exit ${EXIT_CODE}
