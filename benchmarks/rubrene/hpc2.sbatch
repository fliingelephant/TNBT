#!/usr/bin/env bash
#SBATCH --job-name=rubrene
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=benchmarks/rubrene/runs/logs/%x-%j.out
#SBATCH --error=benchmarks/rubrene/runs/logs/%x-%j.err

# Submit from the worktree root. Pass a Python module or a Slurm multi-prog file.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONPATH="${RUBRENE_SOURCE:-$PWD}"
export PYTHONSAFEPATH=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 JAX_ENABLE_X64=1
export JAX_DEFAULT_MATMUL_PRECISION=highest
threads=${SLURM_CPUS_PER_TASK:?}
export OMP_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"
export XDG_CACHE_HOME="$PWD/benchmarks/rubrene/runs/cache"
export JAX_COMPILATION_CACHE_DIR="$XDG_CACHE_HOME/jax"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export TMPDIR="$PWD/benchmarks/rubrene/runs/tmp/$SLURM_JOB_ID"
if [[ ${SLURM_GPUS_ON_NODE:-0} == 0 ]]; then
    export JAX_PLATFORMS=cpu
else
    export JAX_PLATFORMS=cuda
    export XLA_PYTHON_CLIENT_PREALLOCATE=false
fi
mkdir -p "$JAX_COMPILATION_CACHE_DIR" "$TMPDIR"
printf 'job=%s node=%s device=%s cores=%s source=%s\n' "$SLURM_JOB_ID" "$(hostname)" "$JAX_PLATFORMS" "$threads" "$PYTHONPATH"
if [[ ${1:-} == --multi-prog ]]; then
    export PATH="$(dirname "${TNBT_PYTHON:?}"):$PATH"
    exec srun --label --cpus-per-task="$threads" --cpu-bind=verbose,cores --multi-prog "$2"
fi
exec srun --cpus-per-task="$threads" --cpu-bind=verbose,cores "${TNBT_PYTHON:-python}" -m "$@"
