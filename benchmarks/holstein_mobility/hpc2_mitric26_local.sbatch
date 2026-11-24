#!/bin/bash
#SBATCH --job-name=tnbt-m26-loc
#SBATCH --partition=emergency_cpu
#SBATCH --account=root
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --chdir=/hpc2hdd/home/hzhou361/autoresearch/tnbt
#SBATCH --output=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/holstein_mobility/results/slurm_%j.out
#SBATCH --error=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/holstein_mobility/results/slurm_%j.err

set -euo pipefail
module load slurm || true
unset LD_LIBRARY_PATH
export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=True
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=16
export MKL_NUM_THREADS=16
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=16"
export PYTHONPATH="/hpc2hdd/home/hzhou361/autoresearch/tnbt:/hpc2hdd/home/hzhou361/autoresearch/FMO"

PY="/hpc2hdd/home/hzhou361/autoresearch/FMO/.venv/bin/python"
OUT="benchmarks/holstein_mobility/results"
mkdir -p "$OUT"

launch() {
    local tag="$1"
    shift
    srun --exact --exclusive --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=30G \
        "$PY" benchmarks/holstein_mobility/run.py "$@" --out "$OUT/${tag}.npz" \
        > "$OUT/${tag}.log" 2>&1 &
}

# === WAVE 1 (4 tasks): Mitric PRB 2026 Fig 1 damped series with P_loc + local whitening (g/w0 = 0.15, 0.25, 0.50, 0.80) ===
launch m26_loc_g015_a8 --n-sites 15 --w0 0.3333333333333333 --lam-h 0.5 --gamma-over-w0 0.15 --temp 1.0 --match-var --t-eq 8.0 --t-max 16.0 --dt 0.1 --degree 8 --alpha-cap 1.6 --arm-rank 8 --back-rank 12 --metric local
launch m26_loc_g025_a8 --n-sites 15 --w0 0.3333333333333333 --lam-h 0.5 --gamma-over-w0 0.25 --temp 1.0 --match-var --t-eq 8.0 --t-max 16.0 --dt 0.1 --degree 8 --alpha-cap 1.6 --arm-rank 8 --back-rank 12 --metric local
launch m26_loc_g050_a8 --n-sites 15 --w0 0.3333333333333333 --lam-h 0.5 --gamma-over-w0 0.50 --temp 1.0 --match-var --t-eq 8.0 --t-max 16.0 --dt 0.1 --degree 8 --alpha-cap 1.6 --arm-rank 8 --back-rank 12 --metric local
launch m26_loc_g080_a8 --n-sites 15 --w0 0.3333333333333333 --lam-h 0.5 --gamma-over-w0 0.80 --temp 1.0 --match-var --t-eq 8.0 --t-max 16.0 --dt 0.1 --degree 8 --alpha-cap 1.6 --arm-rank 8 --back-rank 12 --metric local
wait
echo "MITRIC26 LOC WAVE 1 DONE"

# === WAVE 2 (2 tasks): g/w0 = 1.70 + g/w0 = 0.50 a=12 convergence check ===
launch m26_loc_g170_a8  --n-sites 15 --w0 0.3333333333333333 --lam-h 0.5 --gamma-over-w0 1.70 --temp 1.0 --match-var --t-eq 8.0 --t-max 16.0 --dt 0.1 --degree 8 --alpha-cap 1.6 --arm-rank 8  --back-rank 12 --metric local
launch m26_loc_g050_a12 --n-sites 15 --w0 0.3333333333333333 --lam-h 0.5 --gamma-over-w0 0.50 --temp 1.0 --match-var --t-eq 8.0 --t-max 16.0 --dt 0.1 --degree 8 --alpha-cap 1.6 --arm-rank 12 --back-rank 16 --metric local
wait
echo "MITRIC26 LOC WAVE 2 DONE"
