#!/bin/bash
#SBATCH --job-name=ace_fmo7
#SBATCH --partition=emergency_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=480G
#SBATCH --time=12:00:00
#SBATCH --output=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/fmo7/results_ace/slurm_%x_%j.out
#SBATCH --error=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/fmo7/results_ace/slurm_%x_%j.err

set -euo pipefail
ROOT=/hpc2hdd/home/hzhou361/autoresearch/tnbt
FMO=/hpc2hdd/home/hzhou361/autoresearch/FMO
PY=$FMO/.venv/bin/python
GROUP="${GROUP:-all}"
SHARDS="${SHARDS:-8}"

mkdir -p "$ROOT/benchmarks/fmo7/results_ace"
cd "$ROOT"

export PYTHONPATH="$ROOT:$FMO"
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

echo "=== ACE FMO7 Wave 2 | group=$GROUP | shards=$SHARDS | host=$(hostname) | $(date) ==="

pids=()
for ((i=0; i<SHARDS; i++)); do
    srun --exact --exclusive -N1 -n1 -c8 --mem=56G \
        "$PY" -u "$ROOT/benchmarks/fmo7/wave2_ace_fmo7.py" \
            --group "$GROUP" --shard "${i}/${SHARDS}" \
            --out-dir "$ROOT/benchmarks/fmo7/results_ace" \
        > "$ROOT/benchmarks/fmo7/results_ace/shard_${GROUP}_${i}.log" 2>&1 &
    pids+=($!)
done

fail=0
for pid in "${pids[@]}"; do
    wait "$pid" || fail=$((fail + 1))
done
echo "=== DONE $(date) | failed_shards=$fail ==="
exit "$fail"
