#!/usr/bin/env bash
#SBATCH -J diloco-prep-extra
#SBATCH -c 32
#SBATCH --mem=200G
#SBATCH -t 03:00:00
#SBATCH -o logs/data/%x_%j.out
# CPU-only: (1) source-skewed C4 shards, (2) FineWeb-Edu second corpus
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; source "$HOME/envs/diloco/bin/activate"; export HF_HUB_OFFLINE=1
[ "${DO_SKEW:-1}" = 1 ] && python -u scripts/prepare_skew.py --M 4 --procs 16 2>&1 | grep -v "Token indices"
[ "${DO_FWEDU:-0}" = 1 ] && python -u scripts/prepare_data.py fwedu --procs 24 2>&1 | grep -v "Token indices"
[ "${DO_SKEW:-1}" = 1 ] || true
