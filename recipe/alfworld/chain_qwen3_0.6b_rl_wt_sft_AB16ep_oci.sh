#!/bin/bash
# =============================================================================
# Chain watchdog for the Qwen3-0.6B RL-w/-think SFT-init S35x64 AB 16ep run.
# Polls the active job; when it terminates, sbatches the next chain so
# resume_mode=auto picks up the latest RL checkpoint. Stops after MAX_CHAINS
# chains or when sbatch fails.
#
# Usage:
#   nohup recipe/alfworld/chain_qwen3_0.6b_rl_wt_sft_AB16ep_oci.sh \
#         <starting_job_id> > recipe/alfworld/_chain_logs/<name>.log 2>&1 &
# =============================================================================
set -u

SUBMIT_SCRIPT="recipe/alfworld/submit_alfworld_qwen3_0.6b_rl_with_think_sft_S35x64_AB_16ep_oci.sh"
MAX_CHAINS=12
POLL_INTERVAL=60

cd /lustre/fs1/portfolios/nvr/projects/nvr_lpr_agentic/users/miaol/verl

JOB_ID="${1:-}"
if [ -z "$JOB_ID" ]; then
    echo "[$(date '+%F %T')] [ERROR] no starting job id given"
    exit 2
fi

CHAIN=1
echo "[$(date '+%F %T')] [CHAIN $CHAIN/$MAX_CHAINS] watching initial job $JOB_ID"

while true; do
    # Wait for job to leave the queue
    while true; do
        STATE=$(squeue -j "$JOB_ID" -h --format="%T" 2>/dev/null | head -1)
        if [ -z "$STATE" ]; then
            break
        fi
        sleep "$POLL_INTERVAL"
    done

    FINAL=$(sacct -j "$JOB_ID" --format=State,ExitCode,Elapsed -X -n -P 2>/dev/null | head -1)
    echo "[$(date '+%F %T')] [CHAIN $CHAIN/$MAX_CHAINS] job $JOB_ID finished: $FINAL"

    # Don't auto-resume on user-cancel
    case "$FINAL" in
        CANCELLED*|""|FAILED*) :;;
    esac
    if echo "$FINAL" | grep -q "^CANCELLED"; then
        echo "[$(date '+%F %T')] [STOP] job was CANCELLED — exiting watchdog (no resume)"
        exit 0
    fi

    if [ "$CHAIN" -ge "$MAX_CHAINS" ]; then
        echo "[$(date '+%F %T')] [STOP] reached MAX_CHAINS=$MAX_CHAINS — exiting"
        exit 0
    fi

    CHAIN=$((CHAIN + 1))
    echo "[$(date '+%F %T')] [CHAIN $CHAIN/$MAX_CHAINS] sbatch'ing $SUBMIT_SCRIPT"
    SUBMIT_OUT=$(sbatch "$SUBMIT_SCRIPT" 2>&1)
    echo "[$(date '+%F %T')] [CHAIN $CHAIN/$MAX_CHAINS] sbatch said: $SUBMIT_OUT"

    NEW_ID=$(echo "$SUBMIT_OUT" | awk '/Submitted batch job/ {print $4}')
    if [ -z "$NEW_ID" ]; then
        echo "[$(date '+%F %T')] [ERROR] sbatch failed — exiting watchdog"
        exit 3
    fi
    JOB_ID="$NEW_ID"
done
