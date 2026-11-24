#!/bin/bash
#SBATCH --job-name=tnbt-lhc2-a
#SBATCH --partition=emergency_cpu
#SBATCH --account=root
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --chdir=/hpc2hdd/home/hzhou361/autoresearch/tnbt
#SBATCH --output=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/lhc2_14/results/slurm_%j.out
#SBATCH --error=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/lhc2_14/results/slurm_%j.err

set -euo pipefail
module load slurm || true
unset LD_LIBRARY_PATH
export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=True
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=8"
export PYTHONPATH="/hpc2hdd/home/hzhou361/autoresearch/tnbt:/hpc2hdd/home/hzhou361/autoresearch/FMO"

PY="/hpc2hdd/home/hzhou361/autoresearch/FMO/.venv/bin/python"
OUT="benchmarks/lhc2_14/results"
mkdir -p "$OUT"

run_step() {
    local tag="$1"; shift
    srun --exact --exclusive --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=11G \
        "$PY" benchmarks/lhc2_14/run.py "$@" --save "$OUT/${tag}.npz" \
        > "$OUT/${tag}.log" 2>&1 &
}

# Wave 1: 4-tier BT ablation at (8, 12, dt=4, 2000 fs)
run_step plain_a8_b12_dt4       --metric plain --no-backbone-bt --arm-rank 8 --back-rank 12 --step-fs 4.0 --t-max 2000
run_step local_a8_b12_dt4       --metric local --no-backbone-bt --arm-rank 8 --back-rank 12 --step-fs 4.0 --t-max 2000
run_step full_noback_a8_b12_dt4 --metric full  --no-backbone-bt --arm-rank 8 --back-rank 12 --step-fs 4.0 --t-max 2000
run_step full_a8_b12_dt4        --metric full  --backbone-bt    --arm-rank 8 --back-rank 12 --step-fs 4.0 --t-max 2000
wait

# Wave 2: (12, 16) ablations + no-high-freq physics comparison + 4 ps full trajectory
run_step local_a12_b16_dt4       --metric local --no-backbone-bt --arm-rank 12 --back-rank 16 --step-fs 4.0 --t-max 2000
run_step full_noback_a12_b16_dt4 --metric full  --no-backbone-bt --arm-rank 12 --back-rank 16 --step-fs 4.0 --t-max 2000
run_step full_nohigh_a12_b16_dt4 --metric full  --backbone-bt    --arm-rank 12 --back-rank 16 --step-fs 4.0 --t-max 2000 --no-high
run_step full_a12_b16_dt4_4ps    --metric full  --backbone-bt    --arm-rank 12 --back-rank 16 --step-fs 4.0 --t-max 4000
wait

echo "LHC2 PART A COMPLETE"
