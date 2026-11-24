#!/bin/bash
#SBATCH --job-name=tnbt-lh2-4pb
#SBATCH --partition=emergency_cpu
#SBATCH --account=root
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --chdir=/hpc2hdd/home/hzhou361/autoresearch/tnbt
#SBATCH --output=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/lh2_24/results/slurm_%j.out
#SBATCH --error=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/lh2_24/results/slurm_%j.err

set -euo pipefail
module load slurm || true
unset LD_LIBRARY_PATH
export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=True
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=24
export MKL_NUM_THREADS=24
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=24"
export PYTHONPATH="/hpc2hdd/home/hzhou361/autoresearch/tnbt:/hpc2hdd/home/hzhou361/autoresearch/FMO"

PY="/hpc2hdd/home/hzhou361/autoresearch/FMO/.venv/bin/python"
OUT="benchmarks/lh2_24/results"
mkdir -p "$OUT"

srun --exact --exclusive --nodes=1 --ntasks=1 --cpus-per-task=24 --mem=28G \
    "$PY" benchmarks/lh2_24/run.py --metric full --backbone-bt --arm-rank 16 --back-rank 24 --step-fs 4.0 --ohmic-fit nnls --t-max 4000 \
    --save "$OUT/full_sinh_a16_b24_dt4_4ps.npz" \
    > "$OUT/full_sinh_a16_b24_dt4_4ps.log" 2>&1

echo "LH2 4PS B COMPLETE"
