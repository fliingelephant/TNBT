#!/bin/bash
#SBATCH --job-name=fmo8_uni
#SBATCH --partition=i64m512re
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=4
#SBATCH --mem=480G
#SBATCH --time=08:00:00
#SBATCH --output=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/fmo8_411/results_wave3/slurm_%x_%j.out
#SBATCH --error=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/fmo8_411/results_wave3/slurm_%x_%j.err

set -euo pipefail
ROOT=/hpc2hdd/home/hzhou361/autoresearch/tnbt
FMO=/hpc2hdd/home/hzhou361/autoresearch/FMO
PY=$FMO/.venv/bin/python
GROUP="${GROUP:-all}"
SHARDS="${SHARDS:-16}"

mkdir -p "$ROOT/benchmarks/fmo8_411/results_wave3"
cd "$ROOT"

export PYTHONPATH="$ROOT:$FMO"
export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=4"

echo "=== FMO8 411-mode Unitary Wave 3 | group=$GROUP | shards=$SHARDS | host=$(hostname) | $(date) ==="

pids=()
for ((i=0; i<SHARDS; i++)); do
    srun --exact --exclusive -N1 -n1 -c4 --mem=28G \
        "$PY" -u "$ROOT/benchmarks/fmo8_411/wave3_fmo8_unitary.py" \
            --zip "$ROOT/benchmarks/fmo8_411/data/SM-Choi-TFD.zip" \
            --group "$GROUP" --shard "${i}/${SHARDS}" \
            --out-dir "$ROOT/benchmarks/fmo8_411/results_wave3" \
        > "$ROOT/benchmarks/fmo8_411/results_wave3/shard_${GROUP}_${i}.log" 2>&1 &
    pids+=($!)
done

fail=0
for pid in "${pids[@]}"; do
    wait "$pid" || fail=$((fail + 1))
done
echo "=== DONE $(date) | failed_shards=$fail ==="
exit "$fail"
