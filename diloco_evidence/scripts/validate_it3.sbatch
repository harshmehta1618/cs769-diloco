#!/usr/bin/env bash
#SBATCH -J diloco-validate3
#SBATCH --gres=gpu:1
#SBATCH -c 6
#SBATCH --mem=60G
#SBATCH -t 01:00:00
#SBATCH -o logs/bench/%x_%j.out
# Exercises every new iteration-3 code path for a few minutes each before the campaign.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; source "$HOME/envs/diloco/bin/activate"
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCHINDUCTOR_CACHE_DIR="$HOME/.cache/torchinductor"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
O="output_dir=runs/_bench/v3_$SLURM_JOB_ID eval.checkpoint_every_minutes=0 data.eval_token_budget=500000 eval.eval_every_tokens=1000000000000"
t() { n=$1; c=$2; shift 2; python scripts/train.py --config $c --override run_name=$n $O "$@" 2>&1 \
      | grep -E "throughput|compile|Error|Traceback|OOM|pg_ref_angle|final_val" | grep -v "Token indices" | tail -3 | sed "s/^/[$n] /"; }
t clone_pa configs/it3_160m.yaml distribution.method=clone_periodic_avg distribution.H_inner_steps=10 data.token_budget=3000000 --log_geometry
t shuffle  configs/it3_160m.yaml distribution.method=diloco data.shard_mode=shuffle distribution.H_inner_steps=10 data.token_budget=3000000 --log_geometry
t snoo128  configs/it3_160m.yaml distribution.method=snoo distribution.grad_accumulation=4 distribution.H_inner_steps=5 data.token_budget=3000000 --log_geometry
t m410_dl  configs/it3_410m.yaml distribution.method=diloco distribution.H_inner_steps=10 data.token_budget=6000000
t m410_dp  configs/it3_410m.yaml distribution.method=dp_adamw data.token_budget=6000000
t m60_dp   configs/it3_60m.yaml  distribution.method=dp_adamw data.token_budget=6000000
grep -c pg_ref_angle runs/_bench/v3_$SLURM_JOB_ID/shuffle/run_summary.jsonl; grep pg_ref_angle runs/_bench/v3_$SLURM_JOB_ID/shuffle/run_summary.jsonl | tail -1 | cut -c1-400
python scripts/eval_downstream.py runs/e2_dp_adamw_160m_seed0
python scripts/grad_noise.py runs/e2_dp_adamw_160m_seed0
