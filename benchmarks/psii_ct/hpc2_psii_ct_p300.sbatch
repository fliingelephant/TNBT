#!/bin/bash
#SBATCH -J tnbt-rc12-p300
#SBATCH -p emergency_cpu
#SBATCH -N 1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH -t 03:00:00
#SBATCH -o /hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/psii_ct/results_rc12/slurm_p300_%j.out
#SBATCH -e /hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/psii_ct/results_rc12/slurm_p300_%j.err

set -euo pipefail
cd /hpc2hdd/home/hzhou361/autoresearch/tnbt
PY=/hpc2hdd/home/hzhou361/autoresearch/FMO/.venv/bin/python
OUT=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/psii_ct/results_rc12

export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=8"
export PYTHONPATH=/hpc2hdd/home/hzhou361/autoresearch/tnbt:/hpc2hdd/home/hzhou361/autoresearch/FMO

echo "=== Clean single-pass BT (no dual-guide) for rc12_300k_ohmic48_prot_ct (D=6 & D=8) ==="
srun --exact --exclusive -n 1 -c 8 --mem=15G \
  "$PY" -m benchmarks.psii_ct.run --system rc12 --t-max 3000 --dt-out 4 \
  --temp-k 300 --bath ohmic48_prot_ct --init uniform_rc \
  --metric full --arm-rank 8 --back-rank 12 --degree 6 \
  --save "$OUT/rc12_300k_ohmic48_prot_ct.npz" \
  > "$OUT/rc12_300k_ohmic48_prot_ct_clean.log" 2>&1 &

srun --exact --exclusive -n 1 -c 8 --mem=15G \
  "$PY" -m benchmarks.psii_ct.run --system rc12 --t-max 3000 --dt-out 4 \
  --temp-k 300 --bath ohmic48_prot_ct --init uniform_rc \
  --metric full --arm-rank 8 --back-rank 12 --degree 8 \
  --save "$OUT/rc12_300k_ohmic48_prot_ct_D8.npz" \
  > "$OUT/rc12_300k_ohmic48_prot_ct_D8.log" 2>&1 &
wait

echo "RC12 300K PROT_CT CLEAN DONE"
