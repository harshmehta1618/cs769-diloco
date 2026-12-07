#!/usr/bin/env bash
#SBATCH -J diloco-validate
#SBATCH --gres=gpu:1
#SBATCH -c 6
#SBATCH --mem=48G
#SBATCH -t 00:30:00
#SBATCH -o logs/bench/%x_%j.out
# GPU validation: bit-exact resume test + short real-data run (loss must fall well below ln(V)=10.8)
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$HOME/envs/diloco/bin/activate"
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCHINDUCTOR_CACHE_DIR="$HOME/.cache/torchinductor"
python tests/test_resume.py --device cuda
python scripts/train.py --config configs/e1_pilot_60m.yaml --override run_name=val_e1_diloco output_dir=runs/_bench/$SLURM_JOB_ID data.token_budget=8000000 2>&1 | grep -E "compile|val_loss|throughput|Error|Traceback"
