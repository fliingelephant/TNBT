#!/bin/bash
#SBATCH --job-name=pyrazine
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=.runs/logs/%x-%j.out
#SBATCH --error=.runs/logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONPATH="$PWD"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 JAX_ENABLE_X64=True
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export TMPDIR="$PWD/.runs/tmp/$SLURM_JOB_ID"
export XDG_CACHE_HOME="$PWD/.runs/cache" JAX_COMPILATION_CACHE_DIR="$PWD/.runs/cache/jax"
export MPLCONFIGDIR="$PWD/.runs/cache/mpl" CUDA_CACHE_PATH="$PWD/.runs/cache/cuda"
mkdir -p "$TMPDIR" "$JAX_COMPILATION_CACHE_DIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH"
PYTHON="${PYRAZINE_PYTHON:-/hpc2hdd/home/hzhou361/autoresearch/tnbt/.venv_gpu/bin/python}"
if [[ -n "${SLURM_JOB_GPUS:-${SLURM_GPUS_ON_NODE:-}}" ]]; then
    module load cuda/12.8
    nvidia_libs=$("$PYTHON" -c 'import glob,sys; print(":".join(glob.glob(sys.prefix+"/lib/python*/site-packages/nvidia/*/lib")))')
    cuda_root="${CUDA_HOME:-/usr/local/cuda-12.8}"
    export LD_LIBRARY_PATH="$nvidia_libs:$cuda_root/lib64:$cuda_root/extras/CUPTI/lib64:${LD_LIBRARY_PATH:-}"
    export JAX_PLATFORMS=cuda
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
    export JAX_PLATFORMS=cpu
fi
echo "$SLURM_JOB_ID $(hostname) $(uname -m) $JAX_PLATFORMS $PWD"
"$PYTHON" -c 'import jax, numpy, pathlib, platform, tnbt; assert platform.machine() == "x86_64" and jax.config.x64_enabled; assert pathlib.Path(tnbt.__file__).resolve().is_relative_to(pathlib.Path.cwd()); print("jax",jax.__version__,"numpy",numpy.__version__,"devices",jax.devices(),flush=True)'
exec /usr/bin/time -v "$PYTHON" "$@"
