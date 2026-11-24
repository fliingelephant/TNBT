#!/bin/bash
#SBATCH --job-name=tnbt-lh2-diag
#SBATCH --partition=emergency_cpu
#SBATCH --account=root
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=12
#SBATCH --mem=72G
#SBATCH --time=02:30:00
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
export OPENBLAS_NUM_THREADS=12
export MKL_NUM_THREADS=12
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=12"
export PYTHONPATH="/hpc2hdd/home/hzhou361/autoresearch/tnbt:/hpc2hdd/home/hzhou361/autoresearch/FMO"

PY="/hpc2hdd/home/hzhou361/autoresearch/FMO/.venv/bin/python"
OUT="benchmarks/lh2_24/results"
mkdir -p "$OUT"

run_step() {
    local tag="$1"; shift
    srun --exact --exclusive --nodes=1 --ntasks=1 --cpus-per-task=12 --mem=16G \
        "$PY" benchmarks/lh2_24/run.py "$@" --save "$OUT/${tag}.npz" \
        > "$OUT/${tag}.log" 2>&1 &
}

run_step local_a12_b16_dt4        --metric local --no-backbone-bt --arm-rank 12 --back-rank 16 --step-fs 4.0 --t-max 1000
run_step full_noback_a12_b16_dt4  --metric full  --no-backbone-bt --arm-rank 12 --back-rank 16 --step-fs 4.0 --t-max 1000
run_step full_a16_b24_dt4         --metric full  --backbone-bt    --arm-rank 16 --back-rank 24 --step-fs 4.0 --t-max 1000
run_step full_nnls_a12_b16_dt4    --metric full  --backbone-bt    --arm-rank 12 --back-rank 16 --step-fs 4.0 --ohmic-fit nnls --t-max 1000

wait
echo "ALL 4 LH2 DIAG RUNS COMPLETE"
