#!/usr/bin/env bash
#SBATCH -J diloco-bench
#SBATCH --gres=gpu:1
#SBATCH -c 6
#SBATCH --mem=48G
#SBATCH -t 01:00:00
#SBATCH -o logs/bench/%x_%j.out
# Measures tok/s and peak memory per experiment shape (synthetic tokens; same speed as real data).
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$HOME/envs/diloco/bin/activate"
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCHINDUCTOR_CACHE_DIR="$HOME/.cache/torchinductor"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
O="data.corpus=synthetic output_dir=runs/_bench/$SLURM_JOB_ID eval.checkpoint_every_minutes=0 eval.checkpoint_every_tokens=1000000000000"
b() { name=$1; cfg=$2; shift 2
  python scripts/train.py --config $cfg --override run_name=$name $O "$@" 2>&1 | grep -E "Session throughput|compile|Error|error|OOM" | sed "s/^/[$name] /"; }
b e2_dp     configs/e2_attribution_160m.yaml distribution.method=dp_adamw data.token_budget=12000000 data.eval_token_budget=500000 eval.eval_every_tokens=1000000000000 data.shard_mode=iid
b e2_diloco configs/e2_attribution_160m.yaml distribution.method=diloco distribution.H_inner_steps=20 data.token_budget=12000000 data.eval_token_budget=500000 eval.eval_every_tokens=1000000000000
b e3_diloco configs/e3_horizon_h.yaml distribution.method=diloco distribution.H_inner_steps=50 data.token_budget=6000000 data.eval_token_budget=500000
b e4_m8     configs/e4_worker_scaling.yaml distribution.method=diloco distribution.M_workers=8 distribution.H_inner_steps=20 data.token_budget=6000000 data.eval_token_budget=500000
b e1_diloco configs/e1_pilot_60m.yaml distribution.method=diloco data.token_budget=6000000
b e2_dp_eager configs/e2_attribution_160m.yaml distribution.method=dp_adamw runtime.compile=false data.token_budget=6000000 data.eval_token_budget=500000 eval.eval_every_tokens=1000000000000
