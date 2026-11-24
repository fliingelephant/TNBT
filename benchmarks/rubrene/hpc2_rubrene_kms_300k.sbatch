#!/bin/bash
#SBATCH --job-name=tnbt-rub-kms
#SBATCH --partition=emergency_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=benchmarks/rubrene/results_kms_300k/slurm_%j.out
#SBATCH --error=benchmarks/rubrene/results_kms_300k/slurm_%j.err

set -euo pipefail
cd /hpc2hdd/home/hzhou361/autoresearch/tnbt
mkdir -p benchmarks/rubrene/results_kms_300k

PY=/hpc2hdd/home/hzhou361/autoresearch/FMO/.venv/bin/python
export PYTHONPATH=/hpc2hdd/home/hzhou361/autoresearch/tnbt:/hpc2hdd/home/hzhou361/autoresearch/FMO
export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=8 inter_op_parallelism_threads=1"

OUT=benchmarks/rubrene/results_kms_300k

# 1. K=4 + P=1 Pade (5 modes total, Teff=299K, FGR=52.6, lam=589, A12B16)
srun --exact --exclusive -n 1 -c 8 --mem=16G \
  $PY -u benchmarks/rubrene/run_rubrene_kms.py \
  --temp 300 --chain-length 200 --t-max 450 --dt-out 2 --step-fs 2 \
  --k-modes 4 --p-pade 1 --eta 3e-4 --degree 6 \
  --arm-rank 12 --back-rank 16 --bundle-rank 16 --dual-arm-rank 8 --dual-back-rank 8 --max-lags 60 \
  --out $OUT/kms_k4_p1_e3e4_A12B16.npz > $OUT/kms_k4_p1_e3e4_A12B16.log 2>&1 &

# 2. K=5 + P=0 (5 pure Brownian modes, direct 1-to-1 ablation vs cptp5_band_e3e4=61.50!, A12B16)
srun --exact --exclusive -n 1 -c 8 --mem=16G \
  $PY -u benchmarks/rubrene/run_rubrene_kms.py \
  --temp 300 --chain-length 200 --t-max 450 --dt-out 2 --step-fs 2 \
  --k-modes 5 --p-pade 0 --eta 3e-4 --degree 6 \
  --arm-rank 12 --back-rank 16 --bundle-rank 16 --dual-arm-rank 8 --dual-back-rank 8 --max-lags 60 \
  --out $OUT/kms_k5_p0_e3e4_A12B16.npz > $OUT/kms_k5_p0_e3e4_A12B16.log 2>&1 &

# 3. K=5 + P=1 Pade (6 modes total, Teff=299K, A12B16)
srun --exact --exclusive -n 1 -c 8 --mem=16G \
  $PY -u benchmarks/rubrene/run_rubrene_kms.py \
  --temp 300 --chain-length 200 --t-max 450 --dt-out 2 --step-fs 2 \
  --k-modes 5 --p-pade 1 --eta 3e-4 --degree 6 \
  --arm-rank 12 --back-rank 16 --bundle-rank 16 --dual-arm-rank 8 --dual-back-rank 8 --max-lags 60 \
  --out $OUT/kms_k5_p1_e3e4_A12B16.npz > $OUT/kms_k5_p1_e3e4_A12B16.log 2>&1 &

# 4. K=5 + P=2 Pade (7 modes total, exact 300.0K everywhere!, A12B16)
srun --exact --exclusive -n 1 -c 8 --mem=16G \
  $PY -u benchmarks/rubrene/run_rubrene_kms.py \
  --temp 300 --chain-length 200 --t-max 450 --dt-out 2 --step-fs 2 \
  --k-modes 5 --p-pade 2 --eta 3e-4 --degree 6 \
  --arm-rank 12 --back-rank 16 --bundle-rank 16 --dual-arm-rank 8 --dual-back-rank 8 --max-lags 60 \
  --out $OUT/kms_k5_p2_e3e4_A12B16.npz > $OUT/kms_k5_p2_e3e4_A12B16.log 2>&1 &

# 5. K=5 + P=1 Pade rank convergence check (A16B16)
srun --exact --exclusive -n 1 -c 8 --mem=16G \
  $PY -u benchmarks/rubrene/run_rubrene_kms.py \
  --temp 300 --chain-length 200 --t-max 450 --dt-out 2 --step-fs 2 \
  --k-modes 5 --p-pade 1 --eta 3e-4 --degree 6 \
  --arm-rank 16 --back-rank 16 --bundle-rank 16 --dual-arm-rank 8 --dual-back-rank 8 --max-lags 60 \
  --out $OUT/kms_k5_p1_e3e4_A16B16.npz > $OUT/kms_k5_p1_e3e4_A16B16.log 2>&1 &

# 6. K=5 + P=0 lightly damped (eta=3e-5, checks slow-mode damping dependence)
srun --exact --exclusive -n 1 -c 8 --mem=16G \
  $PY -u benchmarks/rubrene/run_rubrene_kms.py \
  --temp 300 --chain-length 200 --t-max 450 --dt-out 2 --step-fs 2 \
  --k-modes 5 --p-pade 0 --eta 3e-5 --degree 6 \
  --arm-rank 12 --back-rank 16 --bundle-rank 16 --dual-arm-rank 8 --dual-back-rank 8 --max-lags 60 \
  --out $OUT/kms_k5_p0_e3e5_A12B16.npz > $OUT/kms_k5_p0_e3e5_A12B16.log 2>&1 &

# 7. CPTP m=6 lightly damped (eta=3e-5, tau0=322fs, tau_high=1400fs, FGR=52.87)
srun --exact --exclusive -n 1 -c 8 --mem=16G \
  $PY -u benchmarks/rubrene/run_rubrene.py \
  --temp 300 --chain-length 200 --t-max 450 --dt-out 2 --step-fs 2 \
  --m-modes 6 --eta 3e-5 --weight band --no-dual-guide --degree 6 \
  --arm-rank 12 --back-rank 16 --bundle-rank 16 --dual-arm-rank 8 --dual-back-rank 8 --max-lags 60 \
  --out $OUT/cptp6_band_e3e5_A12B16.npz > $OUT/cptp6_band_e3e5_A12B16.log 2>&1 &

# 8. ULTIMATE CONTROL: exact same 5 modes as cptp5_band_e3e4 with rate=0 (zero damping -> exact 300K KMS!)
srun --exact --exclusive -n 1 -c 8 --mem=16G \
  $PY -u benchmarks/rubrene/run_rubrene.py \
  --temp 300 --chain-length 200 --t-max 450 --dt-out 2 --step-fs 2 \
  --m-modes 5 --eta 3e-4 --weight band --zero-rate --no-dual-guide --degree 6 \
  --arm-rank 12 --back-rank 16 --bundle-rank 16 --dual-arm-rank 8 --dual-back-rank 8 --max-lags 60 \
  --out $OUT/cptp5_undamped_A12B16.npz > $OUT/cptp5_undamped_A12B16.log 2>&1 &

wait
echo "ALL 8 KMS/CONTROL RUBRENE 300K RUNS COMPLETED"
