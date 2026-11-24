#!/bin/bash
#SBATCH --job-name=qd_n64_h100
#SBATCH --partition=emergency_acd
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --output=/data/user/hzhou361/projects/tnbt/benchmarks/qd_superradiance/results_wave1/slurm_%x_%j.out
#SBATCH --error=/data/user/hzhou361/projects/tnbt/benchmarks/qd_superradiance/results_wave1/slurm_%x_%j.err

set -euo pipefail
ROOT=/data/user/hzhou361/projects/tnbt
FMO=/data/user/hzhou361/projects/FMO
PY=$ROOT/.venv_gpu/bin/python

module load cuda/12.8 2>/dev/null || true
NV_LIBS=$(find "$ROOT/.venv_gpu/lib" -maxdepth 4 -type d -name "lib" -path "*/nvidia/*" 2>/dev/null | paste -sd: -)
export LD_LIBRARY_PATH="/usr/local/cuda-12.8/lib64:/usr/local/cuda-12.8/extras/CUPTI/lib64:${NV_LIBS}:${LD_LIBRARY_PATH:-}"

mkdir -p "$ROOT/benchmarks/qd_superradiance/results_wave1"
cd "$ROOT"

export PYTHONPATH="$ROOT:$FMO"
export JAX_ENABLE_X64=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false

echo "=== QD N=48/64 H100 (dt=0.25, B=64/80) | host=$(hostname) | $(date) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
"$PY" -c "import jax; print('JAX:', jax.__version__, jax.devices(), jax.default_backend()); assert jax.default_backend() == 'gpu'"

"$PY" -u "$ROOT/benchmarks/qd_superradiance/wave1_qd.py" \
    --group beyond_n64_h100 --shard 0/1 \
    --out-dir "$ROOT/benchmarks/qd_superradiance/results_wave1"

echo "=== DONE $(date) ==="
