#!/bin/bash
#SBATCH -J tnbt-c41-wh
#SBATCH -p emergency_cpu
#SBATCH -N 1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH -t 10:00:00
#SBATCH -o /hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/psii_ct/results_core41/slurm_wh_%j.out
#SBATCH -e /hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/psii_ct/results_core41/slurm_wh_%j.err

set -euo pipefail
cd /hpc2hdd/home/hzhou361/autoresearch/tnbt
PY=/hpc2hdd/home/hzhou361/autoresearch/FMO/.venv/bin/python
OUT=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/psii_ct/results_core41

export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=16
export MKL_NUM_THREADS=16
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=16"
export PYTHONPATH=/hpc2hdd/home/hzhou361/autoresearch/tnbt:/hpc2hdd/home/hzhou361/autoresearch/FMO

echo "=== Core41 v48 rc_chld1 (12,16) D=6 & D=8 with unified thermal Hilbert-Schmidt Wigner-Hermite (WH) basis ==="
srun --exact --exclusive -n 1 -c 16 --mem=30G \
  "$PY" -m benchmarks.psii_ct.run --system core41 --temp-k 300 --t-max 4000 --dt-out 4 --max-lags 50 \
  --vib-48 --init rc_chld1 --metric full --basis wh --arm-rank 12 --back-rank 16 --degree 6 \
  --save "$OUT/core41_v48_rc_chld1_a12_wh_D6.npz" \
  > "$OUT/core41_v48_rc_chld1_a12_wh_D6.log" 2>&1 &

srun --exact --exclusive -n 1 -c 16 --mem=30G \
  "$PY" -m benchmarks.psii_ct.run --system core41 --temp-k 300 --t-max 4000 --dt-out 4 --max-lags 50 \
  --vib-48 --init rc_chld1 --metric full --basis wh --arm-rank 12 --back-rank 16 --degree 8 \
  --save "$OUT/core41_v48_rc_chld1_a12_wh_D8.npz" \
  > "$OUT/core41_v48_rc_chld1_a12_wh_D8.log" 2>&1 &
wait

echo "CORE41 RC_CHLD1 WH DONE"
