#!/bin/bash
#SBATCH --job-name=tnbt-holstein
#SBATCH --partition=emergency_cpu
#SBATCH --account=root
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=06:00:00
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
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=8"
export PYTHONPATH="/hpc2hdd/home/hzhou361/autoresearch/tnbt:/hpc2hdd/home/hzhou361/autoresearch/FMO"

PY="/hpc2hdd/home/hzhou361/autoresearch/FMO/.venv/bin/python"
OUT="benchmarks/holstein_mobility/results"
mkdir -p "$OUT"

launch() {
    local tag="$1"
    shift
    srun --exact --exclusive --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=15G \
        "$PY" benchmarks/holstein_mobility/run.py "$@" --out "$OUT/${tag}.npz" \
        > "$OUT/${tag}.log" 2>&1 &
}

# === WAVE 1 (8 tasks): Quantum Regime (w0=1, lam_h=0.5, T=1 -> Jankovic Regime10 HEOM limit) ===
# Plain vs Full BT Pareto + Damping sweep g/w0 = 0.5, 0.25, 0.15, 0.08 + N=21 scaling!
launch q_w1_lh05_g025_plain_a4   --n-sites 15 --w0 1.0 --lam-h 0.5 --gamma-over-w0 0.25 --temp 1.0 --t-eq 8.0 --t-max 16.0 --dt 0.1 --degree 6 --alpha-cap 1.3 --arm-rank 4  --back-rank 8  --metric plain
launch q_w1_lh05_g025_plain_a8   --n-sites 15 --w0 1.0 --lam-h 0.5 --gamma-over-w0 0.25 --temp 1.0 --t-eq 8.0 --t-max 16.0 --dt 0.1 --degree 6 --alpha-cap 1.3 --arm-rank 8  --back-rank 12 --metric plain
launch q_w1_lh05_g025_full_a4    --n-sites 15 --w0 1.0 --lam-h 0.5 --gamma-over-w0 0.25 --temp 1.0 --t-eq 8.0 --t-max 16.0 --dt 0.1 --degree 6 --alpha-cap 1.3 --arm-rank 4  --back-rank 8  --metric full
launch q_w1_lh05_g025_full_a8    --n-sites 15 --w0 1.0 --lam-h 0.5 --gamma-over-w0 0.25 --temp 1.0 --t-eq 8.0 --t-max 16.0 --dt 0.1 --degree 6 --alpha-cap 1.3 --arm-rank 8  --back-rank 12 --metric full
launch q_w1_lh05_g025_full_a12   --n-sites 15 --w0 1.0 --lam-h 0.5 --gamma-over-w0 0.25 --temp 1.0 --t-eq 8.0 --t-max 16.0 --dt 0.1 --degree 6 --alpha-cap 1.3 --arm-rank 12 --back-rank 16 --metric full
launch q_w1_lh05_g050_full_a8    --n-sites 15 --w0 1.0 --lam-h 0.5 --gamma-over-w0 0.50 --temp 1.0 --t-eq 8.0 --t-max 16.0 --dt 0.1 --degree 6 --alpha-cap 1.3 --arm-rank 8  --back-rank 12 --metric full
launch q_w1_lh05_g012_full_a8    --n-sites 15 --w0 1.0 --lam-h 0.5 --gamma-over-w0 0.12 --temp 1.0 --t-eq 8.0 --t-max 16.0 --dt 0.1 --degree 6 --alpha-cap 1.3 --arm-rank 8  --back-rank 12 --metric full
launch q_w1_lh05_g025_N21_a8     --n-sites 21 --w0 1.0 --lam-h 0.5 --gamma-over-w0 0.25 --temp 1.0 --t-eq 8.0 --t-max 16.0 --dt 0.1 --degree 6 --alpha-cap 1.3 --arm-rank 8  --back-rank 12 --metric full
wait
echo "HOLSTEIN WAVE 1 DONE"

# === WAVE 2 (8 tasks): Strong Quantum Coupling (w0=1, lam_h=1.0 -> Jankovic Regime15 + Low-T T=0.5) ===
launch q_w1_lh10_g050_plain_a6   --n-sites 15 --w0 1.0 --lam-h 1.0 --gamma-over-w0 0.50 --temp 1.0 --t-eq 8.0 --t-max 14.0 --dt 0.1 --degree 6 --alpha-cap 1.3 --arm-rank 6  --back-rank 10 --metric plain
launch q_w1_lh10_g050_full_a6    --n-sites 15 --w0 1.0 --lam-h 1.0 --gamma-over-w0 0.50 --temp 1.0 --t-eq 8.0 --t-max 14.0 --dt 0.1 --degree 6 --alpha-cap 1.3 --arm-rank 6  --back-rank 10 --metric full
launch q_w1_lh10_g050_full_a10   --n-sites 15 --w0 1.0 --lam-h 1.0 --gamma-over-w0 0.50 --temp 1.0 --t-eq 8.0 --t-max 14.0 --dt 0.1 --degree 6 --alpha-cap 1.3 --arm-rank 10 --back-rank 14 --metric full
launch q_w1_lh10_g025_full_a8    --n-sites 15 --w0 1.0 --lam-h 1.0 --gamma-over-w0 0.25 --temp 1.0 --t-eq 8.0 --t-max 14.0 --dt 0.1 --degree 6 --alpha-cap 1.3 --arm-rank 8  --back-rank 12 --metric full
launch q_w1_lh10_g015_full_a8    --n-sites 15 --w0 1.0 --lam-h 1.0 --gamma-over-w0 0.15 --temp 1.0 --t-eq 8.0 --t-max 14.0 --dt 0.1 --degree 6 --alpha-cap 1.3 --arm-rank 8  --back-rank 12 --metric full
launch q_w1_lh10_T05_g050_a8     --n-sites 15 --w0 1.0 --lam-h 1.0 --gamma-over-w0 0.50 --temp 0.5 --t-eq 8.0 --t-max 14.0 --dt 0.1 --degree 6 --alpha-cap 1.3 --arm-rank 8  --back-rank 12 --metric full
launch q_w1_lh10_T05_g050_plain  --n-sites 15 --w0 1.0 --lam-h 1.0 --gamma-over-w0 0.50 --temp 0.5 --t-eq 8.0 --t-max 14.0 --dt 0.1 --degree 6 --alpha-cap 1.3 --arm-rank 8  --back-rank 12 --metric plain
launch q_w1_lh10_g050_N21_a8     --n-sites 21 --w0 1.0 --lam-h 1.0 --gamma-over-w0 0.50 --temp 1.0 --t-eq 8.0 --t-max 14.0 --dt 0.1 --degree 6 --alpha-cap 1.3 --arm-rank 8  --back-rank 12 --metric full
wait
echo "HOLSTEIN WAVE 2 DONE"

# === WAVE 3 (6 tasks): Mitric PRB 2026 Fig 1 Low-Frequency Damped Holstein (w0=1/3, lam_h=0.5, T=1.0) ===
launch m26_g015_full_a8          --n-sites 15 --w0 0.3333333333333333 --lam-h 0.5 --gamma-over-w0 0.15 --temp 1.0 --match-var --t-eq 8.0 --t-max 16.0 --dt 0.1 --degree 8 --alpha-cap 1.6 --arm-rank 8 --back-rank 12 --metric full
launch m26_g025_full_a8          --n-sites 15 --w0 0.3333333333333333 --lam-h 0.5 --gamma-over-w0 0.25 --temp 1.0 --match-var --t-eq 8.0 --t-max 16.0 --dt 0.1 --degree 8 --alpha-cap 1.6 --arm-rank 8 --back-rank 12 --metric full
launch m26_g050_full_a8          --n-sites 15 --w0 0.3333333333333333 --lam-h 0.5 --gamma-over-w0 0.50 --temp 1.0 --match-var --t-eq 8.0 --t-max 16.0 --dt 0.1 --degree 8 --alpha-cap 1.6 --arm-rank 8 --back-rank 12 --metric full
launch m26_g050_plain_a8         --n-sites 15 --w0 0.3333333333333333 --lam-h 0.5 --gamma-over-w0 0.50 --temp 1.0 --match-var --t-eq 8.0 --t-max 16.0 --dt 0.1 --degree 8 --alpha-cap 1.6 --arm-rank 8 --back-rank 12 --metric plain
launch m26_g080_full_a8          --n-sites 15 --w0 0.3333333333333333 --lam-h 0.5 --gamma-over-w0 0.80 --temp 1.0 --match-var --t-eq 8.0 --t-max 16.0 --dt 0.1 --degree 8 --alpha-cap 1.6 --arm-rank 8 --back-rank 12 --metric full
launch m26_g170_full_a8          --n-sites 15 --w0 0.3333333333333333 --lam-h 0.5 --gamma-over-w0 1.70 --temp 1.0 --match-var --t-eq 8.0 --t-max 16.0 --dt 0.1 --degree 8 --alpha-cap 1.6 --arm-rank 8 --back-rank 12 --metric full
wait
echo "HOLSTEIN WAVE 3 DONE"
