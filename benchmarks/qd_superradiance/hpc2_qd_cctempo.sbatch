#!/bin/bash
#SBATCH --job-name=tnbt-qd-cct2
#SBATCH --partition=emergency_cpu
#SBATCH --account=root
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=180G
#SBATCH --time=06:00:00
#SBATCH --chdir=/hpc2hdd/home/hzhou361/autoresearch/tnbt
#SBATCH --output=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/qd_superradiance/results_clean/slurm_cct_%j.out
#SBATCH --error=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/qd_superradiance/results_clean/slurm_cct_%j.err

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
OUT="benchmarks/qd_superradiance/results_clean"
mkdir -p "$OUT"

run_step() {
    local tag="$1"; shift
    srun --exact --exclusive --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=22G \
        "$PY" benchmarks/qd_superradiance/run.py --max-lags 0 "$@" --save "$OUT/${tag}.npz" \
        > "$OUT/${tag}.log" 2>&1 &
}

# === WAVE 1 (8 parallel): Exact CCTEMPO Fig. 4 (gamma^-1 = 50 ps & 5 ps, N = 4..20, auto bath-memory lags!) ===
run_step g50_n4_full_b16    --n-sites 4  --gamma-inv-ps 50  --t-max-ps 50 --dt-ps 0.5  --degree 3 --arm-rank 8 --back-rank 16 --metric full --backbone-bt --dual-arm-rank 10 --dual-back-rank 16 --bundle-rank 12 --backbone-bundle-rank 16
run_step g50_n8_full_b24    --n-sites 8  --gamma-inv-ps 50  --t-max-ps 45 --dt-ps 0.5  --degree 3 --arm-rank 8 --back-rank 24 --metric full --backbone-bt --dual-arm-rank 10 --dual-back-rank 16 --bundle-rank 12 --backbone-bundle-rank 16
run_step g50_n12_full_b24   --n-sites 12 --gamma-inv-ps 50  --t-max-ps 35 --dt-ps 0.5  --degree 3 --arm-rank 8 --back-rank 24 --metric full --backbone-bt --dual-arm-rank 10 --dual-back-rank 16 --bundle-rank 12 --backbone-bundle-rank 16
run_step g50_n16_full_b32   --n-sites 16 --gamma-inv-ps 50  --t-max-ps 30 --dt-ps 0.4  --degree 3 --arm-rank 8 --back-rank 32 --metric full --backbone-bt --dual-arm-rank 10 --dual-back-rank 20 --bundle-rank 12 --backbone-bundle-rank 20
run_step g50_n20_full_b36   --n-sites 20 --gamma-inv-ps 50  --t-max-ps 26 --dt-ps 0.4  --degree 3 --arm-rank 8 --back-rank 36 --metric full --backbone-bt --dual-arm-rank 10 --dual-back-rank 20 --bundle-rank 12 --backbone-bundle-rank 20
run_step g5_n8_full_b24     --n-sites 8  --gamma-inv-ps 5   --t-max-ps 8  --dt-ps 0.1  --degree 4 --arm-rank 8 --back-rank 24 --metric full --backbone-bt --dual-arm-rank 10 --dual-back-rank 16 --bundle-rank 12 --backbone-bundle-rank 16
run_step g5_n12_full_b24    --n-sites 12 --gamma-inv-ps 5   --t-max-ps 6  --dt-ps 0.1  --degree 4 --arm-rank 8 --back-rank 24 --metric full --backbone-bt --dual-arm-rank 10 --dual-back-rank 16 --bundle-rank 12 --backbone-bundle-rank 16
run_step g5_n20_full_b36    --n-sites 20 --gamma-inv-ps 5   --t-max-ps 5  --dt-ps 0.08 --degree 4 --arm-rank 8 --back-rank 36 --metric full --backbone-bt --dual-arm-rank 10 --dual-back-rank 20 --bundle-rank 12 --backbone-bundle-rank 20
wait
echo "QD CLEAN WAVE 1 DONE"

# === WAVE 2 (8 parallel): CCTEMPO Fig. 4 main panel (gamma^-1 = 500 ps, D=3!) + g5 N=4,16 + N=20 plain vs full ===
run_step g500_n4_full_b16   --n-sites 4  --gamma-inv-ps 500 --t-max-ps 240 --dt-ps 1.5 --degree 3 --arm-rank 8 --back-rank 16 --metric full  --backbone-bt    --dual-arm-rank 10 --dual-back-rank 16 --bundle-rank 12 --backbone-bundle-rank 16
run_step g500_n8_full_b24   --n-sites 8  --gamma-inv-ps 500 --t-max-ps 220 --dt-ps 1.5 --degree 3 --arm-rank 8 --back-rank 24 --metric full  --backbone-bt    --dual-arm-rank 10 --dual-back-rank 16 --bundle-rank 12 --backbone-bundle-rank 16
run_step g500_n12_full_b24  --n-sites 12 --gamma-inv-ps 500 --t-max-ps 190 --dt-ps 1.5 --degree 3 --arm-rank 8 --back-rank 24 --metric full  --backbone-bt    --dual-arm-rank 10 --dual-back-rank 16 --bundle-rank 12 --backbone-bundle-rank 16
run_step g500_n16_full_b32  --n-sites 16 --gamma-inv-ps 500 --t-max-ps 165 --dt-ps 1.5 --degree 3 --arm-rank 8 --back-rank 32 --metric full  --backbone-bt    --dual-arm-rank 10 --dual-back-rank 20 --bundle-rank 12 --backbone-bundle-rank 20
run_step g500_n20_full_b36  --n-sites 20 --gamma-inv-ps 500 --t-max-ps 150 --dt-ps 1.0 --degree 3 --arm-rank 8 --back-rank 36 --metric full  --backbone-bt    --dual-arm-rank 10 --dual-back-rank 20 --bundle-rank 12 --backbone-bundle-rank 20
run_step g5_n4_full_b16     --n-sites 4  --gamma-inv-ps 5   --t-max-ps 10  --dt-ps 0.1 --degree 4 --arm-rank 8 --back-rank 16 --metric full  --backbone-bt    --dual-arm-rank 10 --dual-back-rank 16 --bundle-rank 12 --backbone-bundle-rank 16
run_step g5_n16_full_b32    --n-sites 16 --gamma-inv-ps 5   --t-max-ps 6   --dt-ps 0.08 --degree 4 --arm-rank 8 --back-rank 32 --metric full --backbone-bt    --dual-arm-rank 10 --dual-back-rank 20 --bundle-rank 12 --backbone-bundle-rank 20
run_step g50_n20_plain_b36  --n-sites 20 --gamma-inv-ps 50  --t-max-ps 26  --dt-ps 0.4 --degree 3 --arm-rank 8 --back-rank 36 --metric plain --no-backbone-bt
wait
echo "QD CLEAN WAVE 2 DONE"

# === WAVE 3 (8 parallel): Convergence (B, dt, D, A) + plain vs full Pareto on N=12 & N=20 ===
run_step g50_n12_plain_b12  --n-sites 12 --gamma-inv-ps 50 --t-max-ps 35 --dt-ps 0.5  --degree 3 --arm-rank 8  --back-rank 12 --metric plain --no-backbone-bt
run_step g50_n12_full_b12   --n-sites 12 --gamma-inv-ps 50 --t-max-ps 35 --dt-ps 0.5  --degree 3 --arm-rank 8  --back-rank 12 --metric full  --backbone-bt --dual-arm-rank 10 --dual-back-rank 16 --bundle-rank 12 --backbone-bundle-rank 16
run_step g50_n12_plain_b24  --n-sites 12 --gamma-inv-ps 50 --t-max-ps 35 --dt-ps 0.5  --degree 3 --arm-rank 8  --back-rank 24 --metric plain --no-backbone-bt
run_step g50_n12_full_b36   --n-sites 12 --gamma-inv-ps 50 --t-max-ps 35 --dt-ps 0.5  --degree 3 --arm-rank 8  --back-rank 36 --metric full  --backbone-bt --dual-arm-rank 10 --dual-back-rank 20 --bundle-rank 12 --backbone-bundle-rank 20
run_step g50_n12_full_dt025 --n-sites 12 --gamma-inv-ps 50 --t-max-ps 35 --dt-ps 0.25 --degree 3 --arm-rank 8  --back-rank 24 --metric full  --backbone-bt --dual-arm-rank 10 --dual-back-rank 16 --bundle-rank 12 --backbone-bundle-rank 16
run_step g50_n12_full_D4_a12 --n-sites 12 --gamma-inv-ps 50 --t-max-ps 35 --dt-ps 0.5 --degree 4 --arm-rank 12 --back-rank 24 --metric full  --backbone-bt --dual-arm-rank 12 --dual-back-rank 16 --bundle-rank 14 --backbone-bundle-rank 16
run_step g50_n20_full_b16   --n-sites 20 --gamma-inv-ps 50 --t-max-ps 26 --dt-ps 0.4  --degree 3 --arm-rank 8  --back-rank 16 --metric full  --backbone-bt --dual-arm-rank 10 --dual-back-rank 16 --bundle-rank 12 --backbone-bundle-rank 16
run_step g50_n20_plain_b16  --n-sites 20 --gamma-inv-ps 50 --t-max-ps 26 --dt-ps 0.4  --degree 3 --arm-rank 8  --back-rank 16 --metric plain --no-backbone-bt
wait
echo "QD CLEAN ALL DONE"
