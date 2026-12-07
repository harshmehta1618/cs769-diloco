#!/usr/bin/env bash
# ==============================================================================
# CS769 DiLoCo Project — SLURM Cluster Batch Submission Script
# ==============================================================================
# Usage:
#   sbatch scripts/slurm_template.sbatch E0
#   sbatch scripts/slurm_template.sbatch E1
#   sbatch scripts/slurm_template.sbatch E2
# ==============================================================================

#SBATCH --job-name=cs769_diloco
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --mem=64G
#SBATCH --output=logs/slurm_%x_%j.out
#SBATCH --error=logs/slurm_%x_%j.err

set -eo pipefail

# Experiment selection from first positional argument (defaults to E0)
EXPERIMENT="${1:-E0}"

echo "=================================================================="
echo "  SLURM Job ID:      $SLURM_JOB_ID"
echo "  Running on Host:   $(hostname)"
echo "  Allocated GPUs:    $CUDA_VISIBLE_DEVICES"
echo "  Experiment Target: $EXPERIMENT"
echo "  Start Time:        $(date)"
echo "=================================================================="

# Portable Python 3.11 + torch 2.6 (cu124) env; system python on nodes is 3.6/3.10/3.11 and has no torch.
# Prefer the self-resuming queue instead: scripts/submit_pool.sh (see WORK_REPORT.md).
source "$HOME/envs/diloco/bin/activate"
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p logs

# Run the selected experiment across seeds
python scripts/run_experiments.py \
    --experiment "$EXPERIMENT" \
    --seeds 0 1 2

echo "=================================================================="
echo "  Job finished at: $(date)"
echo "=================================================================="
