#!/bin/bash
#SBATCH --job-name=dampf_gpu
#SBATCH --partition=emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/fmo7/results_dampf/slurm_%x_%j.out
#SBATCH --error=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/fmo7/results_dampf/slurm_%x_%j.err

set -euo pipefail
ROOT=/hpc2hdd/home/hzhou361/autoresearch/tnbt
FMO=/hpc2hdd/home/hzhou361/autoresearch/FMO
PY=$FMO/.venv-cuda12/bin/python

mkdir -p "$ROOT/benchmarks/fmo7/results_dampf"
cd "$ROOT"

export PYTHONPATH="$ROOT:$FMO:$FMO/baselines/dampf_jax"
export JAX_ENABLE_X64=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false

echo "=== DAMPF GPU (env kernels, batched) | host=$(hostname) | $(date) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

# 1. Zenodo BD27 10-fs audit with GPU-native env kernels (exact match to dampf_jax README)
"$PY" -u "$ROOT/benchmarks/fmo7/wave2_dampf_pareto.py" \
    --mode audit_env --execution batched --out-dir "$ROOT/benchmarks/fmo7/results_dampf"

# 2. Full 1000-fs Pareto sweep on A800 GPU (chi=4,6,8,10,12,16,20)
"$PY" -u "$ROOT/benchmarks/fmo7/wave2_dampf_pareto.py" \
    --mode pareto --kernels env --execution batched --chis 4,6,8,10,12,16,20 --steps 1000 \
    --out-dir "$ROOT/benchmarks/fmo7/results_dampf"

echo "=== DONE $(date) ==="
