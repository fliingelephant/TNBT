#!/bin/bash
#SBATCH --job-name=ace_qd
#SBATCH --partition=emergency_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=480G
#SBATCH --time=12:00:00
#SBATCH --output=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/qd_superradiance/results_ace/slurm_%x_%j.out
#SBATCH --error=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/qd_superradiance/results_ace/slurm_%x_%j.err

set -euo pipefail
ROOT=/hpc2hdd/home/hzhou361/autoresearch/tnbt
FMO=/hpc2hdd/home/hzhou361/autoresearch/FMO
PY=$FMO/.venv/bin/python
GROUP="${GROUP:-all}"
SHARDS="${SHARDS:-3}"
CPUS="${CPUS:-20}"
MEM="${MEM:-155G}"

mkdir -p "$ROOT/benchmarks/qd_superradiance/results_ace"
cd "$ROOT"

export PYTHONPATH="$ROOT:$FMO"
export OMP_NUM_THREADS="$CPUS"
export MKL_NUM_THREADS="$CPUS"

echo "=== ACE QD Wave 2 | group=$GROUP | shards=$SHARDS (c=$CPUS mem=$MEM) | host=$(hostname) | $(date) ==="

pids=()
for ((i=0; i<SHARDS; i++)); do
    srun --exact --exclusive -N1 -n1 -c"$CPUS" --mem="$MEM" \
        "$PY" -u "$ROOT/benchmarks/qd_superradiance/wave2_ace_qd.py" \
            --group "$GROUP" --shard "${i}/${SHARDS}" \
            --out-dir "$ROOT/benchmarks/qd_superradiance/results_ace" \
        > "$ROOT/benchmarks/qd_superradiance/results_ace/shard_${GROUP}_${i}.log" 2>&1 &
    pids+=($!)
done

fail=0
for pid in "${pids[@]}"; do
    wait "$pid" || fail=$((fail + 1))
done
echo "=== DONE $(date) | failed_shards=$fail ==="
exit "$fail"
