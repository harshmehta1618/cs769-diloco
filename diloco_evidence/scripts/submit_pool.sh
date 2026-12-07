#!/usr/bin/env bash
# Submit one self-resubmitting pool job.
#   bash scripts/submit_pool.sh <partition> <n_gpus> <hours>
#   e.g. bash scripts/submit_pool.sh a40 1 24
# Partitions/QOS on Prajna: a40 (max 4d, 3 running/6 queued per user),
# l40 (max 2d, 4/5), dgx (max 6d, 4/5).
set -uo pipefail
PART="${1:?partition}"; NGPU="${2:-1}"; HOURS="${3:-24}"
cd "$(dirname "$0")/.."
mkdir -p logs/pool
CPUS=$(( 6 * NGPU )); MEM=$(( 48 * NGPU ))G
submit() {
  sbatch --parsable \
    -p "$PART" --qos="$PART" \
    --job-name="diloco-pool-$PART" \
    --nodes=1 --ntasks=1 --gres=gpu:"$NGPU" --cpus-per-task="$CPUS" --mem="$MEM" \
    --time="$HOURS:00:00" \
    --exclude=cn45-l40 \
    --signal=B:USR1@300 \
    --output=logs/pool/%x_%j.out \
    --export=ALL,POOL_ARGS="$PART $NGPU $HOURS",POOL_MIN="$(( HOURS * 60 ))" \
    scripts/pool.sbatch
}
# From inside a pool job (self-resubmission) the per-user submit cap can be momentarily
# full while sibling pools resubmit; retry for up to ~4 min (a slot frees as jobs end).
TRIES=1; [ -n "${SLURM_JOB_ID:-}" ] && TRIES=12
for i in $(seq 1 $TRIES); do
  submit && exit 0
  [ "$i" -lt "$TRIES" ] && { echo "submit refused (attempt $i/$TRIES); retrying in 20s" >&2; sleep 20; }
done
exit 1
