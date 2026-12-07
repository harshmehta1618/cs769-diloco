#!/usr/bin/env bash
#SBATCH -J diloco-tokenize
#SBATCH -c 32
#SBATCH --mem=128G
#SBATCH -t 02:00:00
#SBATCH -o logs/data/%x_%j.out
# CPU-only job: tokenizes data/c4_raw -> data/c4_gpt2/{train,val}.bin
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$HOME/envs/diloco/bin/activate"
export HF_HUB_OFFLINE=1
python -u scripts/prepare_data.py tokenize --train_tokens 2150000000 --procs 16
