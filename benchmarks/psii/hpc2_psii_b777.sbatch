#!/bin/bash
#SBATCH --job-name=tnbt-psii-b777
#SBATCH --partition=emergency_cpu
#SBATCH --account=root
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=180G
#SBATCH --time=08:00:00
#SBATCH --chdir=/hpc2hdd/home/hzhou361/autoresearch/tnbt
#SBATCH --output=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/psii/results/slurm_b777_%j.out
#SBATCH --error=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/psii/results/slurm_b777_%j.err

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
OUT="benchmarks/psii/results"
mkdir -p "$OUT"

run_step() {
    local tag="$1"; shift
    srun --exact --exclusive --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=22G \
        "$PY" benchmarks/psii/run.py --temp-k 300 --t-max 4000 --dual-guide "$@" --save "$OUT/${tag}.npz" \
        > "$OUT/${tag}.log" 2>&1 &
}

# === WAVE 1 (8 parallel): Exact 1-to-1 vs Fleming PNAS 2024 (B777, 37 sites, 4 ps) ===
# 4-tier BT Pareto on cp43_508 + rank convergence (12,16), (16,24) + cp47_603, cp47_trap, rc_pd1
run_step b777_cp43_plain_a8      --init cp43_508  --metric plain --no-backbone-bt --arm-rank 8  --back-rank 12 --step-fs 4.0
run_step b777_cp43_local_a8      --init cp43_508  --metric local --no-backbone-bt --arm-rank 8  --back-rank 12 --step-fs 4.0
run_step b777_cp43_noback_a8     --init cp43_508  --metric full  --no-backbone-bt --arm-rank 8  --back-rank 12 --step-fs 4.0
run_step b777_cp43_full_a8       --init cp43_508  --metric full  --backbone-bt    --arm-rank 8  --back-rank 12 --step-fs 4.0
run_step b777_cp43_full_a12      --init cp43_508  --metric full  --backbone-bt    --arm-rank 12 --back-rank 16 --step-fs 4.0
run_step b777_cp47_full_a8       --init cp47_603  --metric full  --backbone-bt    --arm-rank 8  --back-rank 12 --step-fs 4.0
run_step b777_trap_full_a8       --init cp47_trap --metric full  --backbone-bt    --arm-rank 8  --back-rank 12 --step-fs 4.0
run_step b777_rc_full_a8         --init rc_pd1    --metric full  --backbone-bt    --arm-rank 8  --back-rank 12 --step-fs 4.0
wait
echo "PSII CORE B777 WAVE 1 DONE"

# === WAVE 2 (8 parallel): Tighter convergence (a=16, dt=2, D=8, local/plain a=12) + cp43/cp47 uniform + 77 K ===
run_step b777_cp43_full_a16      --init cp43_508     --metric full  --backbone-bt    --arm-rank 16 --back-rank 24 --step-fs 4.0
run_step b777_cp43_full_a12_dt2  --init cp43_508     --metric full  --backbone-bt    --arm-rank 12 --back-rank 16 --step-fs 2.0 --max-lags 100
run_step b777_cp43_full_a12_D8   --init cp43_508     --metric full  --backbone-bt    --arm-rank 12 --back-rank 16 --step-fs 4.0 --degree 8
run_step b777_cp43_local_a12     --init cp43_508     --metric local --no-backbone-bt --arm-rank 12 --back-rank 16 --step-fs 4.0
run_step b777_cp43_plain_a12     --init cp43_508     --metric plain --no-backbone-bt --arm-rank 12 --back-rank 16 --step-fs 4.0
run_step b777_cp47_full_a12      --init cp47_603     --metric full  --backbone-bt    --arm-rank 12 --back-rank 16 --step-fs 4.0
run_step b777_trap_full_a12      --init cp47_trap    --metric full  --backbone-bt    --arm-rank 12 --back-rank 16 --step-fs 4.0
run_step b777_rc_full_a12        --init rc_pd1       --metric full  --backbone-bt    --arm-rank 12 --back-rank 16 --step-fs 4.0
wait
echo "PSII CORE B777 ALL DONE"
