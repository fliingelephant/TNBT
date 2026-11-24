#!/bin/bash
#SBATCH --job-name=fmo8_uni
#SBATCH --partition=emergency_acd
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=3
#SBATCH --cpus-per-task=4
#SBATCH --mem=100G
#SBATCH --time=06:00:00
#SBATCH --output=/data/user/hzhou361/projects/tnbt/benchmarks/fmo8_411/results_wave3/slurm_%x_%j.out
#SBATCH --error=/data/user/hzhou361/projects/tnbt/benchmarks/fmo8_411/results_wave3/slurm_%x_%j.err

set -euo pipefail
ROOT=/data/user/hzhou361/projects/tnbt
FMO=/data/user/hzhou361/projects/FMO
PY=$ROOT/.venv_gpu/bin/python
GROUP="${GROUP:-all}"
SHARDS="${SHARDS:-6}"
S_START="${S_START:-0}"
S_END="${S_END:-3}"

mkdir -p "$ROOT/benchmarks/fmo8_411/results_wave3"
cd "$ROOT"

export PYTHONPATH="$ROOT:$FMO"
export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=4"

echo "=== FMO8 Unitary (HPC3) | group=$GROUP | shards=${S_START}..$((S_END-1))/${SHARDS} | host=$(hostname) | $(date) ==="

pids=()
for ((i=S_START; i<S_END; i++)); do
    srun --exact --exclusive -N1 -n1 -c4 --mem=30G \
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
