#!/bin/bash
#SBATCH -J tnbt-psii-p16
#SBATCH -p emergency_cpu
#SBATCH -N 1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH -t 05:00:00
#SBATCH -o /hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/psii_ct/results_core41/slurm_patch_%j.out
#SBATCH -e /hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/psii_ct/results_core41/slurm_patch_%j.err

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

echo "=== Patch Wave 1: rc12_300k_dis_s01 + fixed core41_b777_rc_full (clean single-pass BT, no dual-guide) ==="
srun --exact --exclusive -n 1 -c 8 --mem=15G \
  "$PY" -m benchmarks.psii_ct.run --system rc12 --t-max 3000 --dt-out 4 \
  --temp-k 300 --bath drude48 --init uniform_rc --disorder-seed 1 \
  --metric full --arm-rank 8 --back-rank 12 \
  --save benchmarks/psii_ct/results_rc12/rc12_300k_dis_s01.npz \
  > benchmarks/psii_ct/results_rc12/rc12_300k_dis_s01.log 2>&1 &

srun --exact --exclusive -n 1 -c 8 --mem=15G \
  "$PY" -m benchmarks.psii_ct.run --system core41 --temp-k 300 --t-max 4000 --dt-out 4 --max-lags 50 \
  --no-vib-48 --init rc_pd1 --metric full --arm-rank 8 --back-rank 12 \
  --save benchmarks/psii_ct/results_core41/core41_b777_rc_full.npz \
  > benchmarks/psii_ct/results_core41/core41_b777_rc_full.log 2>&1 &
wait

echo "=== Patch Wave 2: fixed core41_b777_cp43_full + core41_b777_cp47_full ==="
srun --exact --exclusive -n 1 -c 8 --mem=15G \
  "$PY" -m benchmarks.psii_ct.run --system core41 --temp-k 300 --t-max 4000 --dt-out 4 --max-lags 50 \
  --no-vib-48 --init cp43_508 --metric full --arm-rank 8 --back-rank 12 \
  --save benchmarks/psii_ct/results_core41/core41_b777_cp43_full.npz \
  > benchmarks/psii_ct/results_core41/core41_b777_cp43_full.log 2>&1 &

srun --exact --exclusive -n 1 -c 8 --mem=15G \
  "$PY" -m benchmarks.psii_ct.run --system core41 --temp-k 300 --t-max 4000 --dt-out 4 --max-lags 50 \
  --no-vib-48 --init cp47_603 --metric full --arm-rank 8 --back-rank 12 \
  --save benchmarks/psii_ct/results_core41/core41_b777_cp47_full.npz \
  > benchmarks/psii_ct/results_core41/core41_b777_cp47_full.log 2>&1 &
wait

echo "PSII CT PATCH16 COMPLETE"
