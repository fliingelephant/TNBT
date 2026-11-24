#!/bin/bash
#SBATCH -J tnbt-c41-fix2
#SBATCH -p emergency_cpu
#SBATCH -N 1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -o /hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/psii_ct/results_core41/slurm_fix2_%j.out
#SBATCH -e /hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/psii_ct/results_core41/slurm_fix2_%j.err

set -euo pipefail
cd /hpc2hdd/home/hzhou361/autoresearch/tnbt
PY=/hpc2hdd/home/hzhou361/autoresearch/FMO/.venv/bin/python

export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=8"
export PYTHONPATH=/hpc2hdd/home/hzhou361/autoresearch/tnbt:/hpc2hdd/home/hzhou361/autoresearch/FMO

echo "=== Clean reruns of core41_v48_cp43_full (no-dual-guide) and core41_v48_rc_chld1 (D=8, no-dual-guide) ==="
srun --exact --exclusive -n 1 -c 8 --mem=15G \
  "$PY" -m benchmarks.psii_ct.run --system core41 --temp-k 300 --t-max 4000 --dt-out 4 --max-lags 50 \
  --vib-48 --init cp43_508 --metric full --arm-rank 8 --back-rank 12 --degree 6 \
  --save benchmarks/psii_ct/results_core41/core41_v48_cp43_full.npz \
  > benchmarks/psii_ct/results_core41/core41_v48_cp43_full_clean.log 2>&1 &

srun --exact --exclusive -n 1 -c 8 --mem=15G \
  "$PY" -m benchmarks.psii_ct.run --system core41 --temp-k 300 --t-max 4000 --dt-out 4 --max-lags 50 \
  --vib-48 --init rc_chld1 --metric full --arm-rank 8 --back-rank 12 --degree 8 \
  --save benchmarks/psii_ct/results_core41/core41_v48_rc_chld1_D8.npz \
  > benchmarks/psii_ct/results_core41/core41_v48_rc_chld1_D8.log 2>&1 &
wait

echo "CORE41 FIX2 COMPLETE"
