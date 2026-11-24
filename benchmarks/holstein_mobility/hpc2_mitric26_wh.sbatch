#!/bin/bash
#SBATCH --job-name=tnbt-mitric-wh
#SBATCH --partition=emergency_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=4
#SBATCH --mem=240G
#SBATCH --time=08:00:00
#SBATCH --output=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/holstein_mobility/results_wh/slurm_mitric_%j.out
#SBATCH --error=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/holstein_mobility/results_wh/slurm_mitric_%j.err

set -euo pipefail
cd /hpc2hdd/home/hzhou361/autoresearch/tnbt
OUT=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/holstein_mobility/results_wh
mkdir -p "$OUT"

PY=/hpc2hdd/home/hzhou361/autoresearch/FMO/.venv/bin/python
export PYTHONPATH=/hpc2hdd/home/hzhou361/autoresearch/tnbt:/hpc2hdd/home/hzhou361/autoresearch/FMO
export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=4"

run_case() {
    local tag="$1"; shift
    srun --exact --exclusive -n 1 -c 4 --mem=14G \
        "$PY" -u -m benchmarks.holstein_mobility.run "$@" --out "$OUT/${tag}.npz" \
        > "$OUT/${tag}.log" 2>&1 &
}

# 1. Exact 11-mode Mitric PRB 2026 Fig. 1 sweep (N=15, WH D=6, ZERO mode splitting, full BT)
for g in 0.05 0.15 0.25 0.50 0.80 1.70; do
    run_case "mitric11_N15_g${g}_wh_D6_A8B16_full" \
        --n-sites 15 --periodic --gamma-over-w0 "$g" --temp 1.0 \
        --bath-mode mitric11 --basis wh --alpha-cap 1e9 \
        --t-eq 12.0 --t-max 20.0 --dt 0.1 --degree 6 --arm-rank 8 --back-rank 16 --bundle-rank 12 --metric full
done

# 2. High-precision convergence checks (D=8, A=12, B=20) at g/w0 = 0.50 and 1.70
for g in 0.50 1.70; do
    run_case "mitric11_N15_g${g}_wh_D8_A12B20_full" \
        --n-sites 15 --periodic --gamma-over-w0 "$g" --temp 1.0 \
        --bath-mode mitric11 --basis wh --alpha-cap 1e9 \
        --t-eq 12.0 --t-max 20.0 --dt 0.1 --degree 8 --arm-rank 12 --back-rank 20 --bundle-rank 14 --metric full
done

# 3. Finite-size convergence check: N=21 ring at g/w0 = 0.50 and 1.70
for g in 0.50 1.70; do
    run_case "mitric11_N21_g${g}_wh_D6_A8B16_full" \
        --n-sites 21 --periodic --gamma-over-w0 "$g" --temp 1.0 \
        --bath-mode mitric11 --basis wh --alpha-cap 1e9 \
        --t-eq 12.0 --t-max 20.0 --dt 0.1 --degree 6 --arm-rank 8 --back-rank 16 --bundle-rank 12 --metric full
done

# 4. Fair BT vs plain SVD ablation at g/w0 = 0.50 and 1.70 (N=15, WH D=6, A=8, B=16)
for g in 0.50 1.70; do
    run_case "mitric11_N15_g${g}_wh_D6_A8B16_plain" \
        --n-sites 15 --periodic --gamma-over-w0 "$g" --temp 1.0 \
        --bath-mode mitric11 --basis wh --alpha-cap 1e9 \
        --t-eq 12.0 --t-max 20.0 --dt 0.1 --degree 6 --arm-rank 8 --back-rank 16 --metric plain
done

# 5. Continuum Brownian oscillator thermal-star (20 modes/site, ZERO splitting, exact KMS, match-var)
for g in 0.15 0.50 0.80 1.70; do
    run_case "thermal20_N15_g${g}_wh_D6_A8B16_full" \
        --n-sites 15 --periodic --gamma-over-w0 "$g" --temp 1.0 --match-var \
        --bath-mode thermal --basis wh --alpha-cap 1e9 \
        --t-eq 12.0 --t-max 20.0 --dt 0.1 --degree 6 --arm-rank 8 --back-rank 16 --bundle-rank 12 --metric full
done

wait
echo "ALL 16 MITRIC 2026 WH TASKS COMPLETED"
