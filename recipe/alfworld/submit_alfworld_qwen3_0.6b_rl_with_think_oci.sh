#!/bin/bash
# =============================================================================
# ALFWorld RL w/ think on Qwen3-0.6B — OCI (oci-nrt-cs-001) cluster variant.
# 8-GPU configuration on the `interactive` partition.
# =============================================================================
# Mirrors submit_alfworld_qwen3_0.6b_rl_with_think.sh (Marlowe) but with
# SBATCH directives, account, partition, paths, and conda env adapted for
# the oci-nrt-cs-001 cluster.
#
# Cluster notes:
#   cluster  = oci-nrt-cs-001
#   account  = nvr_lpr_agentic
#   partitions: interactive (4h, QoS=interactive), batch_short (2h),
#               batch_block1 (4h, default), batch_long (8h), backfill (7d).
#               This script targets `interactive` for 4h development runs.
#
# Usage:
#   sbatch recipe/alfworld/submit_alfworld_qwen3_0.6b_rl_with_think_oci.sh
# =============================================================================

#SBATCH --job-name=alfworld-qwen3-0.6b-rl-wt-oci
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
echo "ALFWorld Qwen3-0.6B RL w/ think (OCI, 8GPU) -- job starting"
echo "Job ID:     ${SLURM_JOB_ID}"
echo "Node:       ${SLURMD_NODENAME}"
echo "GPUs:       ${SLURM_GPUS_ON_NODE:-unknown}"
echo "=============================================="

# OCI ~/.bashrc references unbound vars (e.g. force_color_prompt) so we keep
# nounset off through env setup, then turn it on for the rest of the script.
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
# HF Hub 429 rate-limit hit on 1.7b chain 7 (job 4135033). Model is fully
# cached so force offline mode for tokenizer/config metadata lookups.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_ENTITY=miaolu-stanford-university
export WANDB_PROJECT=verl_agent_alfworld

# Local JSONL trajectory dumper
export ALFWORLD_TRAJ_DUMP_DIR="${UPSTREAM_VERL}/trajectories/qwen3_0.6b_rl_wt_oci_$(date +%Y%m%d_%H%M%S)"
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

GAMEFILES_ROOT="${ALFWORLD_DATA}/json_2.1.1/train"
if [ ! -d "${GAMEFILES_ROOT}" ]; then
    echo "ERROR: gamefiles dir missing: ${GAMEFILES_ROOT}"
    exit 1
fi
GAMEFILE_COUNT=$(ls "${GAMEFILES_ROOT}" | wc -l)
if [ "${GAMEFILE_COUNT}" -le 0 ]; then
    echo "ERROR: gamefiles empty: ${GAMEFILES_ROOT}"
    exit 1
fi
echo "alfworld gamefile count: ${GAMEFILE_COUNT}"

mkdir -p /tmp/alfworld_stub
[ -f /tmp/alfworld_stub_train.parquet ] || python -c "import pandas as pd; pd.DataFrame({'x':[0]}).to_parquet('/tmp/alfworld_stub_train.parquet')"
[ -f /tmp/alfworld_stub_val.parquet ]   || python -c "import pandas as pd; pd.DataFrame({'x':[0]}).to_parquet('/tmp/alfworld_stub_val.parquet')"

echo "=============================================="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
echo "=============================================="

# Run with Qwen3-0.6B override. Leave enable_thinking at default True:
# counter-intuitively, enable_thinking=False prefills <think></think> into
# the assistant prompt, which double-closes against our template's <think>
# instruction. Default True produces a plain "<|im_start|>assistant\n"
# prefix and lets the model emit its own <think>...</think><action>...
bash "${ALFWORLD_RECIPE}/run_alfworld.sh" \
    actor_rollout_ref.model.path=Qwen/Qwen3-0.6B \
    trainer.n_gpus_per_node=8 \
    trainer.val_only=False \
    trainer.total_training_steps=null \
    trainer.total_epochs=6 \
    trainer.test_freq=5 \
    trainer.save_freq=5 \
    trainer.resume_mode=auto \
    trainer.experiment_name=agent_loop_qwen3_0.6b_rl_with_think_oci

EXIT_CODE=$?
echo "=============================================="
echo "ALFWorld Qwen3-0.6B RL w/ think (OCI, 8GPU) exited with code ${EXIT_CODE}"
echo "=============================================="
exit ${EXIT_CODE}
