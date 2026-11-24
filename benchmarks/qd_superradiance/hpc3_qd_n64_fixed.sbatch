#!/bin/bash
#SBATCH --job-name=qd_n64_fix
#SBATCH --partition=emergency_acd
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --output=/data/user/hzhou361/projects/tnbt/benchmarks/qd_superradiance/results_wave1_n64fix/slurm_%x_%j.out
#SBATCH --error=/data/user/hzhou361/projects/tnbt/benchmarks/qd_superradiance/results_wave1_n64fix/slurm_%x_%j.err

set -euo pipefail
ROOT=/data/user/hzhou361/projects/tnbt
FMO=/data/user/hzhou361/projects/FMO
PY=$ROOT/.venv_gpu/bin/python

mkdir -p "$ROOT/benchmarks/qd_superradiance/results_wave1_n64fix"
cd "$ROOT"

export PYTHONPATH="$ROOT:$FMO"
export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=1
export OMP_NUM_THREADS=12
export OPENBLAS_NUM_THREADS=12
export MKL_NUM_THREADS=12
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=12"

echo "=== QD N=48/64 Fixed (preserve_vacuum + exact LAPACK CPU) | host=$(hostname) | $(date) ==="

"$PY" -u "$ROOT/benchmarks/qd_superradiance/wave1_qd.py" \
    --group beyond_n64_h100 --shard 0/1 --no-skip \
    --out-dir "$ROOT/benchmarks/qd_superradiance/results_wave1_n64fix"

echo "=== DONE $(date) ==="
