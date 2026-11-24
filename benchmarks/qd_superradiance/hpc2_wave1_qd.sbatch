#!/bin/bash
#SBATCH --job-name=qd_w1
#SBATCH --partition=emergency_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=480G
#SBATCH --time=08:00:00
#SBATCH --output=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/qd_superradiance/results_wave1/slurm_%x_%j.out
#SBATCH --error=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/qd_superradiance/results_wave1/slurm_%x_%j.err

set -euo pipefail
ROOT=/hpc2hdd/home/hzhou361/autoresearch/tnbt
FMO=/hpc2hdd/home/hzhou361/autoresearch/FMO
PY=$FMO/.venv/bin/python
GROUP="${GROUP:-all}"
SHARDS="${SHARDS:-8}"

mkdir -p "$ROOT/benchmarks/qd_superradiance/results_wave1"
cd "$ROOT"

export PYTHONPATH="$ROOT:$FMO"
export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=1
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=8"

echo "=== QD Wave 1 | group=$GROUP | shards=$SHARDS | host=$(hostname) | $(date) ==="

pids=()
for ((i=0; i<SHARDS; i++)); do
    srun --exact --exclusive -N1 -n1 -c8 --mem=56G \
        "$PY" -u "$ROOT/benchmarks/qd_superradiance/wave1_qd.py" \
            --group "$GROUP" --shard "${i}/${SHARDS}" \
            --out-dir "$ROOT/benchmarks/qd_superradiance/results_wave1" \
        > "$ROOT/benchmarks/qd_superradiance/results_wave1/shard_${GROUP}_${i}.log" 2>&1 &
    pids+=($!)
done

fail=0
for pid in "${pids[@]}"; do
    wait "$pid" || fail=$((fail + 1))
done
echo "=== DONE $(date) | failed_shards=$fail ==="
exit "$fail"
