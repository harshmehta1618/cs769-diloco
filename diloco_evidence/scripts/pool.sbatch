#!/usr/bin/env bash
# Pool job body — submit via scripts/submit_pool.sh, not directly.
set -uo pipefail
export POOL_START=$(date +%s)
cd "$SLURM_SUBMIT_DIR"
source "$HOME/envs/diloco/bin/activate"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$HOME/.cache/torchinductor"
export OMP_NUM_THREADS=4
echo "job=$SLURM_JOB_ID host=$(hostname) gpus=$CUDA_VISIBLE_DEVICES start=$(date)"
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
# python in background + wait so the USR1 signal reaches the trap promptly
python -u scripts/run_queue.py worker --time_limit_min "$POOL_MIN" --resubmit "$POOL_ARGS" &
PID=$!
trap 'kill -USR1 $PID 2>/dev/null' USR1 TERM
wait $PID; wait $PID
echo "end=$(date)"
