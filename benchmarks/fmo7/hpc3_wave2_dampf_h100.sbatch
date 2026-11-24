#!/bin/bash
#SBATCH --job-name=dampf_h100
#SBATCH --partition=emergency_acd
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --output=/data/user/hzhou361/projects/tnbt/benchmarks/fmo7/results_dampf/slurm_%x_%j.out
#SBATCH --error=/data/user/hzhou361/projects/tnbt/benchmarks/fmo7/results_dampf/slurm_%x_%j.err

set -euo pipefail
ROOT=/data/user/hzhou361/projects/tnbt
FMO=/data/user/hzhou361/projects/FMO
PY=$ROOT/.venv_gpu/bin/python
RUN_AUDIT="${RUN_AUDIT:-1}"
CHIS_RAW="${CHIS:-4:6:8:10:12:16}"
CHIS_CSV="${CHIS_RAW//:/,}"

module load cuda/12.8 2>/dev/null || true
NV_LIBS=$(find "$ROOT/.venv_gpu/lib" -maxdepth 4 -type d -name "lib" -path "*/nvidia/*" 2>/dev/null | paste -sd: -)
export LD_LIBRARY_PATH="/usr/local/cuda-12.8/lib64:/usr/local/cuda-12.8/extras/CUPTI/lib64:${NV_LIBS}:${LD_LIBRARY_PATH:-}"

mkdir -p "$ROOT/benchmarks/fmo7/results_dampf"
cd "$ROOT"

export FMO_ROOT="$FMO"
export PYTHONPATH="$ROOT:$FMO:$FMO/baselines/dampf_jax"
export JAX_PLATFORMS=cuda
export JAX_ENABLE_X64=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false

echo "=== DAMPF H100 (env kernels, batched) | CHIS=$CHIS_CSV | host=$(hostname) | $(date) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
"$PY" -c "import jax; print('JAX:', jax.__version__, jax.devices(), jax.default_backend()); assert jax.default_backend() == 'gpu'"

if [ "$RUN_AUDIT" = "1" ]; then
    "$PY" -u "$ROOT/benchmarks/fmo7/wave2_dampf_pareto.py" \
        --mode audit_env --execution batched --out-dir "$ROOT/benchmarks/fmo7/results_dampf"
fi

if [ -n "$CHIS_CSV" ]; then
    "$PY" -u "$ROOT/benchmarks/fmo7/wave2_dampf_pareto.py" \
        --mode pareto --kernels env --execution batched --chis "$CHIS_CSV" --steps 1000 \
        --out-dir "$ROOT/benchmarks/fmo7/results_dampf"
fi

echo "=== DONE $(date) ==="
