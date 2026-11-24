#!/bin/bash
#SBATCH --job-name=tnbt-psii-v48
#SBATCH --partition=emergency_cpu
#SBATCH --account=root
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=180G
#SBATCH --time=08:00:00
#SBATCH --chdir=/hpc2hdd/home/hzhou361/autoresearch/tnbt
#SBATCH --output=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/psii/results/slurm_v48_%j.out
#SBATCH --error=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/psii/results/slurm_v48_%j.err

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
        "$PY" benchmarks/psii/run.py --temp-k 300 --t-max 4000 --vib-48 --dual-guide "$@" --save "$OUT/${tag}.npz" \
        > "$OUT/${tag}.log" 2>&1 &
}

# === WAVE 1 (8 parallel): Full 37-site PSII Core + ALL 48 Chl-a modes (99 modes/site = 3,663 oscillators!) ===
# Exact Fleming damping (10.09 cm^-1) across all 4 initial states + rank convergence + undamped (gamma=0) control
run_step v48_cp43_full_a8        --init cp43_508  --metric full  --backbone-bt    --arm-rank 8  --back-rank 12 --step-fs 4.0
run_step v48_cp43_full_a12       --init cp43_508  --metric full  --backbone-bt    --arm-rank 12 --back-rank 16 --step-fs 4.0
run_step v48_cp47_full_a8        --init cp47_603  --metric full  --backbone-bt    --arm-rank 8  --back-rank 12 --step-fs 4.0
run_step v48_trap_full_a8        --init cp47_trap --metric full  --backbone-bt    --arm-rank 8  --back-rank 12 --step-fs 4.0
run_step v48_rc_full_a8          --init rc_pd1    --metric full  --backbone-bt    --arm-rank 8  --back-rank 12 --step-fs 4.0
run_step v48_cp43_local_a8       --init cp43_508  --metric local --no-backbone-bt --arm-rank 8  --back-rank 12 --step-fs 4.0
run_step v48_cp43_plain_a8       --init cp43_508  --metric plain --no-backbone-bt --arm-rank 8  --back-rank 12 --step-fs 4.0
run_step v48g0_cp43_full_a8      --init cp43_508  --metric full  --backbone-bt    --arm-rank 8  --back-rank 12 --step-fs 4.0 --vib-gamma 0.0
wait
echo "PSII CORE +48VIB WAVE 1 DONE"

# === WAVE 2 (8 parallel): Convergence (dt=2, D=8, a=12 on cp47/trap/rc) + undamped controls ===
run_step v48_cp43_full_a12_dt2   --init cp43_508  --metric full  --backbone-bt    --arm-rank 12 --back-rank 16 --step-fs 2.0 --max-lags 100
run_step v48_cp43_full_a12_D8    --init cp43_508  --metric full  --backbone-bt    --arm-rank 12 --back-rank 16 --step-fs 4.0 --degree 8
run_step v48_cp47_full_a12       --init cp47_603  --metric full  --backbone-bt    --arm-rank 12 --back-rank 16 --step-fs 4.0
run_step v48_trap_full_a12       --init cp47_trap --metric full  --backbone-bt    --arm-rank 12 --back-rank 16 --step-fs 4.0
run_step v48_rc_full_a12         --init rc_pd1    --metric full  --backbone-bt    --arm-rank 12 --back-rank 16 --step-fs 4.0
run_step v48g0_cp47_full_a8      --init cp47_603  --metric full  --backbone-bt    --arm-rank 8  --back-rank 12 --step-fs 4.0 --vib-gamma 0.0
run_step v48g0_trap_full_a8      --init cp47_trap --metric full  --backbone-bt    --arm-rank 8  --back-rank 12 --step-fs 4.0 --vib-gamma 0.0
run_step v48g0_rc_full_a8        --init rc_pd1    --metric full  --backbone-bt    --arm-rank 8  --back-rank 12 --step-fs 4.0 --vib-gamma 0.0
wait
echo "PSII CORE +48VIB ALL DONE"
