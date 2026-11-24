#!/bin/bash
#SBATCH -J tnbt-c41-ch12
#SBATCH -p emergency_cpu
#SBATCH -N 1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=8
#SBATCH --mem=36G
#SBATCH -t 06:00:00
#SBATCH -o /hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/psii_ct/results_core41/slurm_ch12_%j.out
#SBATCH -e /hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/psii_ct/results_core41/slurm_ch12_%j.err

set -euo pipefail
cd /hpc2hdd/home/hzhou361/autoresearch/tnbt
PY=/hpc2hdd/home/hzhou361/autoresearch/FMO/.venv/bin/python
OUT=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/psii_ct/results_core41

export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=8"
export PYTHONPATH=/hpc2hdd/home/hzhou361/autoresearch/tnbt:/hpc2hdd/home/hzhou361/autoresearch/FMO

echo "=== Clean core41_v48_rc_chld1 at higher rank (12,16) D=6 & D=8 (single-pass BT, no dual-guide) ==="
srun --exact --exclusive -n 1 -c 8 --mem=17G \
  "$PY" -m benchmarks.psii_ct.run --system core41 --temp-k 300 --t-max 4000 --dt-out 4 --max-lags 50 \
  --vib-48 --init rc_chld1 --metric full --arm-rank 12 --back-rank 16 --degree 6 \
  --save "$OUT/core41_v48_rc_chld1_a12.npz" \
  > "$OUT/core41_v48_rc_chld1_a12.log" 2>&1 &

srun --exact --exclusive -n 1 -c 8 --mem=17G \
  "$PY" -m benchmarks.psii_ct.run --system core41 --temp-k 300 --t-max 4000 --dt-out 4 --max-lags 50 \
  --vib-48 --init rc_chld1 --metric full --arm-rank 12 --back-rank 16 --degree 8 \
  --save "$OUT/core41_v48_rc_chld1_a12_D8.npz" \
  > "$OUT/core41_v48_rc_chld1_a12_D8.log" 2>&1 &
wait

echo "CORE41 RC_CHLD1 A12 DONE"
