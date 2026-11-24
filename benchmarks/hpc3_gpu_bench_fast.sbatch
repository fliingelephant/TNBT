#!/bin/bash
#SBATCH --job-name=tnbt-h100-fast
#SBATCH --partition=emergency_acd
#SBATCH --account=d_jinguoliu_team
#SBATCH --exclude=ACD1-18
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --chdir=/data/user/hzhou361/projects/tnbt
#SBATCH --output=/data/user/hzhou361/projects/tnbt/benchmarks/gpu_h100_fast_%j.out
#SBATCH --error=/data/user/hzhou361/projects/tnbt/benchmarks/gpu_h100_fast_%j.err

set -euo pipefail
module load cuda/12.8
export LD_LIBRARY_PATH="/share/bak_cuda128/cudnn-linux-x86_64-9.7.1.26_cuda12-archive/lib:/usr/local/cuda-12.8/lib64:/usr/local/cuda-12.8/extras/CUPTI/lib64:${LD_LIBRARY_PATH:-}"
export JAX_ENABLE_X64=True
export PYTHONUNBUFFERED=1
export PYTHONPATH="/data/user/hzhou361/projects/tnbt"

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
PY="/data/user/hzhou361/projects/tnbt/.venv_gpu/bin/python"
JAX_PLATFORMS=cuda "$PY" -c "import jax; print('JAX:', jax.__version__, 'backend:', jax.default_backend(), 'devices:', jax.devices())"

echo "=== 1. H100 GPU Benchmark (JIT vs steady-state exec) ==="
JAX_PLATFORMS=cuda "$PY" benchmarks/gpu_bench.py --save benchmarks/gpu_h100_fast_results.json

echo "=== 2. Same-Node 8-Core CPU Baseline (Apples-to-Apples) ==="
JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 \
    XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=8" \
    "$PY" benchmarks/gpu_bench.py --save benchmarks/cpu8_on_h100_fast_results.json
echo "H100 FAST BENCHMARK DONE"
