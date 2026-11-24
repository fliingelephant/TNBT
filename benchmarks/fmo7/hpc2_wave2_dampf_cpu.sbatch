#!/bin/bash
#SBATCH --job-name=dampf_cpu
#SBATCH --partition=i64m512re
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --time=06:00:00
#SBATCH --output=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/fmo7/results_dampf/slurm_%x_%j.out
#SBATCH --error=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/fmo7/results_dampf/slurm_%x_%j.err

set -euo pipefail
ROOT=/hpc2hdd/home/hzhou361/autoresearch/tnbt
FMO=/hpc2hdd/home/hzhou361/autoresearch/FMO
PY=$FMO/.venv/bin/python

mkdir -p "$ROOT/benchmarks/fmo7/results_dampf"
cd "$ROOT"

export PYTHONPATH="$ROOT:$FMO:$FMO/baselines/dampf_jax"
export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"

echo "=== DAMPF CPU Faithful LAPACK Audit + Pareto | host=$(hostname) | $(date) ==="

# 1. Faithful Zenodo BD27 10-fs lapack audit (28 workers = 1 thread per electronic block)
"$PY" -u "$ROOT/benchmarks/fmo7/wave2_dampf_pareto.py" \
    --mode audit_lapack --execution threaded --workers 28 \
    --out-dir "$ROOT/benchmarks/fmo7/results_dampf"

# 2. Faithful 1000-fs lapack check at chi=4,6,8,10 (28 workers)
"$PY" -u "$ROOT/benchmarks/fmo7/wave2_dampf_pareto.py" \
    --mode pareto --kernels lapack --execution threaded --workers 28 --chis 4,6,8,10 --steps 1000 \
    --out-dir "$ROOT/benchmarks/fmo7/results_dampf"

echo "=== DONE $(date) ==="
