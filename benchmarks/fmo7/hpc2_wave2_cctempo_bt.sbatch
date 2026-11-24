#!/bin/bash
#SBATCH --job-name=cct_bt
#SBATCH --partition=i64m512re
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=4
#SBATCH --mem=240G
#SBATCH --time=06:00:00
#SBATCH --output=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/fmo7/results_cctempo_upgrade/slurm_%x_%j.out
#SBATCH --error=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/fmo7/results_cctempo_upgrade/slurm_%x_%j.err

set -euo pipefail
ROOT=/hpc2hdd/home/hzhou361/autoresearch/tnbt
FMO=/hpc2hdd/home/hzhou361/autoresearch/FMO
PY=$FMO/.venv/bin/python
SHARDS=8

mkdir -p "$ROOT/benchmarks/fmo7/results_cctempo_upgrade"
cd "$ROOT"

export PYTHONPATH="$ROOT:$FMO"
export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=4"

echo "=== Temporal CCTEMPO Upgrade | shards=$SHARDS | host=$(hostname) | $(date) ==="

pids=()
for ((i=0; i<SHARDS; i++)); do
    srun --exact --exclusive -N1 -n1 -c4 --mem=28G \
        "$PY" -u "$ROOT/benchmarks/fmo7/wave2_cctempo_upgrade.py" \
            --shard "${i}/${SHARDS}" \
            --out-dir "$ROOT/benchmarks/fmo7/results_cctempo_upgrade" \
        > "$ROOT/benchmarks/fmo7/results_cctempo_upgrade/shard_${i}.log" 2>&1 &
    pids+=($!)
done

fail=0
for pid in "${pids[@]}"; do
    wait "$pid" || fail=$((fail + 1))
done
echo "=== DONE $(date) | failed_shards=$fail ==="
exit "$fail"
