#!/bin/bash
#SBATCH -J tnbt-rc12-prot
#SBATCH -p emergency_cpu
#SBATCH -N 1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o /hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/psii_ct/results_rc12/slurm_prot_%j.out
#SBATCH -e /hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/psii_ct/results_rc12/slurm_prot_%j.err

set -euo pipefail
cd /hpc2hdd/home/hzhou361/autoresearch/tnbt
PY=/hpc2hdd/home/hzhou361/autoresearch/FMO/.venv/bin/python
OUT=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/psii_ct/results_rc12
mkdir -p "$OUT"

export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=1
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=8"
export PYTHONPATH=/hpc2hdd/home/hzhou361/autoresearch/tnbt:/hpc2hdd/home/hzhou361/autoresearch/FMO

run_case() {
  local name=$1; shift
  if [ -f "$OUT/${name}.json" ]; then
    echo "SKIP $name (done)"
    return 0
  fi
  srun --exact --exclusive -n 1 -c 8 --mem=15G \
    "$PY" -m benchmarks.psii_ct.run --system rc12 --t-max 3000 --dt-out 4 --save "$OUT/${name}.npz" "$@" \
    > "$OUT/${name}.log" 2>&1 &
}

echo "=== PSII-RC12 Protein-Only CT Reorganization Control (48 vib locked at 1.0x on all 12 sites) ==="
run_case rc12_300k_ohmic48_prot_ct --temp-k 300 --bath ohmic48_prot_ct --init uniform_rc --metric full --arm-rank 8 --back-rank 12 --dual-guide
run_case rc12_300k_ohmic0_prot_ct  --temp-k 300 --bath ohmic0_prot_ct  --init uniform_rc --metric full --arm-rank 8 --back-rank 12 --dual-guide
run_case rc12_20k_ohmic48_prot_ct  --temp-k 20  --bath ohmic48_prot_ct --init uniform_rc --metric full --arm-rank 8 --back-rank 12 --dual-guide
run_case rc12_20k_ohmic0_prot_ct   --temp-k 20  --bath ohmic0_prot_ct  --init uniform_rc --metric full --arm-rank 8 --back-rank 12 --dual-guide
wait

echo "PSII-RC12 PROTEIN-ONLY CT CONTROL DONE"
