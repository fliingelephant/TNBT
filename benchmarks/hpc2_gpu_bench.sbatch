#!/bin/bash
#SBATCH --job-name=tnbt-gpu-a800
#SBATCH --partition=emergency_gpu
#SBATCH --account=root
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --chdir=/hpc2hdd/home/hzhou361/autoresearch/tnbt
#SBATCH --output=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/gpu_a800_%j.out
#SBATCH --error=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/gpu_a800_%j.err

set -euo pipefail
module load cuda/12.8 || true
export JAX_ENABLE_X64=True
export PYTHONUNBUFFERED=1
export PYTHONPATH="/hpc2hdd/home/hzhou361/autoresearch/tnbt"

# Add pip-installed NVIDIA cu12 libraries (cuDNN, etc.) and system CUDA/CUPTI to LD_LIBRARY_PATH
NVIDIA_LIBS=$(python3 -c "import glob; print(':'.join(sorted(glob.glob('/hpc2hdd/home/hzhou361/autoresearch/tnbt/.venv_gpu/lib/python*/site-packages/nvidia/*/lib'))))")
CUDA_CUPTI="${CUDA_HOME:-/usr/local/cuda-12.8}/extras/CUPTI/lib64:${CUDA_HOME:-/usr/local/cuda-12.8}/lib64"
export LD_LIBRARY_PATH="${NVIDIA_LIBS}:${CUDA_CUPTI}:${LD_LIBRARY_PATH:-}"
echo "CUDA_HOME=${CUDA_HOME:-unset} LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-unset}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

PY="/hpc2hdd/home/hzhou361/autoresearch/tnbt/.venv_gpu/bin/python"
JAX_PLATFORMS=cuda "$PY" -c "import jax; print('JAX:', jax.__version__, 'backend:', jax.default_backend(), 'devices:', jax.devices())"

echo "=== 1. GPU Benchmark (A800, JIT vs steady-state exec) ==="
JAX_PLATFORMS=cuda "$PY" benchmarks/gpu_bench.py --save benchmarks/gpu_a800_results.json

echo "=== 2. Same-Node 8-Core CPU Baseline ==="
JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 \
    XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=8" \
    "$PY" benchmarks/gpu_bench.py --save benchmarks/cpu8_on_gpu_node_results.json
echo "ALL GPU BENCHMARKS DONE"
