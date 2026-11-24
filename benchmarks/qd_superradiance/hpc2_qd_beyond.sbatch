#!/bin/bash
#SBATCH --job-name=tnbt-qd-bey2
#SBATCH --partition=emergency_cpu
#SBATCH --account=root
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=180G
#SBATCH --time=06:00:00
#SBATCH --chdir=/hpc2hdd/home/hzhou361/autoresearch/tnbt
#SBATCH --output=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/qd_superradiance/results_clean/slurm_beyond_%j.out
#SBATCH --error=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/qd_superradiance/results_clean/slurm_beyond_%j.err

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

# === WAVE 1 (8 parallel): Beyond CCTEMPO's N=20 (128 GB) wall -> N = 24, 30, 40 with B=36,48 convergence! ===
run_step g50_n24_full_b36    --n-sites 24 --gamma-inv-ps 50  --t-max-ps 22  --dt-ps 0.35 --degree 3 --arm-rank 8 --back-rank 36 --metric full --backbone-bt --dual-arm-rank 10 --dual-back-rank 20 --bundle-rank 12 --backbone-bundle-rank 20
run_step g50_n30_full_b36    --n-sites 30 --gamma-inv-ps 50  --t-max-ps 18  --dt-ps 0.30 --degree 3 --arm-rank 8 --back-rank 36 --metric full --backbone-bt --dual-arm-rank 10 --dual-back-rank 20 --bundle-rank 12 --backbone-bundle-rank 20
run_step g50_n30_full_b48    --n-sites 30 --gamma-inv-ps 50  --t-max-ps 18  --dt-ps 0.30 --degree 3 --arm-rank 8 --back-rank 48 --metric full --backbone-bt --dual-arm-rank 10 --dual-back-rank 24 --bundle-rank 12 --backbone-bundle-rank 24
run_step g50_n40_full_b36    --n-sites 40 --gamma-inv-ps 50  --t-max-ps 15  --dt-ps 0.25 --degree 3 --arm-rank 8 --back-rank 36 --metric full --backbone-bt --dual-arm-rank 10 --dual-back-rank 20 --bundle-rank 12 --backbone-bundle-rank 20
run_step g50_n40_full_b48    --n-sites 40 --gamma-inv-ps 50  --t-max-ps 15  --dt-ps 0.25 --degree 3 --arm-rank 8 --back-rank 48 --metric full --backbone-bt --dual-arm-rank 10 --dual-back-rank 24 --bundle-rank 12 --backbone-bundle-rank 24
run_step g5_n30_full_b36     --n-sites 30 --gamma-inv-ps 5   --t-max-ps 4   --dt-ps 0.05 --degree 4 --arm-rank 8 --back-rank 36 --metric full --backbone-bt --dual-arm-rank 10 --dual-back-rank 20 --bundle-rank 12 --backbone-bundle-rank 20
run_step g5_n40_full_b36     --n-sites 40 --gamma-inv-ps 5   --t-max-ps 3.5 --dt-ps 0.05 --degree 4 --arm-rank 8 --back-rank 36 --metric full --backbone-bt --dual-arm-rank 10 --dual-back-rank 20 --bundle-rank 12 --backbone-bundle-rank 20
run_step g50_n40_noph_b48    --n-sites 40 --gamma-inv-ps 50  --t-max-ps 15  --dt-ps 0.25 --no-phonons --back-rank 48 --metric full --backbone-bt --dual-back-rank 24 --backbone-bundle-rank 24
wait
echo "QD BEYOND CLEAN WAVE 1 DONE"

# === WAVE 2 (8 parallel): Realistic inhomogeneous QD detuning (breaks all permutation symmetry!) + plain vs BT ===
run_step det005_n16_full_b24  --n-sites 16 --gamma-inv-ps 50 --t-max-ps 30 --dt-ps 0.4 --detuning-std-mev 0.05 --degree 3 --arm-rank 8 --back-rank 24 --metric full  --backbone-bt    --dual-arm-rank 10 --dual-back-rank 16 --bundle-rank 12 --backbone-bundle-rank 16
run_step det005_n16_plain_b24 --n-sites 16 --gamma-inv-ps 50 --t-max-ps 30 --dt-ps 0.4 --detuning-std-mev 0.05 --degree 3 --arm-rank 8 --back-rank 24 --metric plain --no-backbone-bt
run_step det005_n16_full_b36  --n-sites 16 --gamma-inv-ps 50 --t-max-ps 30 --dt-ps 0.4 --detuning-std-mev 0.05 --degree 3 --arm-rank 8 --back-rank 36 --metric full  --backbone-bt    --dual-arm-rank 10 --dual-back-rank 20 --bundle-rank 12 --backbone-bundle-rank 20
run_step det005_n16_full_b12  --n-sites 16 --gamma-inv-ps 50 --t-max-ps 30 --dt-ps 0.4 --detuning-std-mev 0.05 --degree 3 --arm-rank 8 --back-rank 12 --metric full  --backbone-bt    --dual-arm-rank 10 --dual-back-rank 16 --bundle-rank 12 --backbone-bundle-rank 16
run_step det005_n16_plain_b12 --n-sites 16 --gamma-inv-ps 50 --t-max-ps 30 --dt-ps 0.4 --detuning-std-mev 0.05 --degree 3 --arm-rank 8 --back-rank 12 --metric plain --no-backbone-bt
run_step det010_n16_full_b36  --n-sites 16 --gamma-inv-ps 50 --t-max-ps 30 --dt-ps 0.4 --detuning-std-mev 0.10 --degree 3 --arm-rank 8 --back-rank 36 --metric full  --backbone-bt    --dual-arm-rank 10 --dual-back-rank 20 --bundle-rank 12 --backbone-bundle-rank 20
run_step det005_n30_full_b36  --n-sites 30 --gamma-inv-ps 50 --t-max-ps 18 --dt-ps 0.3 --detuning-std-mev 0.05 --degree 3 --arm-rank 8 --back-rank 36 --metric full  --backbone-bt    --dual-arm-rank 10 --dual-back-rank 20 --bundle-rank 12 --backbone-bundle-rank 20
run_step g50_n40_plain_b36    --n-sites 40 --gamma-inv-ps 50 --t-max-ps 15 --dt-ps 0.25 --degree 3 --arm-rank 8 --back-rank 36 --metric plain --no-backbone-bt
wait
echo "QD BEYOND CLEAN ALL DONE"
