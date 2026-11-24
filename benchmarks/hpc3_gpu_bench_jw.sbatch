#!/bin/bash
#SBATCH --job-name=tnbt-h100-jw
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
#SBATCH --output=/data/user/hzhou361/projects/tnbt/benchmarks/gpu_h100_jw_%j.out
#SBATCH --error=/data/user/hzhou361/projects/tnbt/benchmarks/gpu_h100_jw_%j.err

set -euo pipefail
module load cuda/12.8
export LD_LIBRARY_PATH="/share/bak_cuda128/cudnn-linux-x86_64-9.7.1.26_cuda12-archive/lib:/usr/local/cuda-12.8/lib64:/usr/local/cuda-12.8/extras/CUPTI/lib64:${LD_LIBRARY_PATH:-}"
export JAX_ENABLE_X64=True
export PYTHONUNBUFFERED=1
export PYTHONPATH="/data/user/hzhou361/projects/tnbt"

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
PY="/data/user/hzhou361/projects/tnbt/.venv_gpu/bin/python"
JAX_PLATFORMS=cuda "$PY" -c "import jax; print('JAX:', jax.__version__, 'backend:', jax.default_backend(), 'devices:', jax.devices())"

echo "=== 1. H100 GPU Benchmark AFTER JW-SVD + guarded clear_caches (JIT vs TRUE warm exec) ==="
JAX_PLATFORMS=cuda "$PY" benchmarks/gpu_bench.py --save benchmarks/gpu_h100_jw_results.json

echo "=== 2. Same-Node 8-Core CPU Baseline AFTER guarded clear_caches (Apples-to-Apples) ==="
JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 \
    XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=8" \
    "$PY" benchmarks/gpu_bench.py --save benchmarks/cpu8_on_h100_jw_results.json
echo "H100 JW BENCHMARK DONE"
