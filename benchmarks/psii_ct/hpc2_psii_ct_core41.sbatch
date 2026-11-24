#!/bin/bash
#SBATCH -J tnbt-psii-c41
#SBATCH -p emergency_cpu
#SBATCH -N 1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH -t 06:00:00
#SBATCH -o /hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/psii_ct/results_core41/slurm_%j.out
#SBATCH -e /hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/psii_ct/results_core41/slurm_%j.err

set -euo pipefail
cd /hpc2hdd/home/hzhou361/autoresearch/tnbt
PY=/hpc2hdd/home/hzhou361/autoresearch/FMO/.venv/bin/python
OUT=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/psii_ct/results_core41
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
    "$PY" -m benchmarks.psii_ct.run --system core41 --temp-k 300 --t-max 4000 --dt-out 4 --max-lags 50 --save "$OUT/${name}.npz" "$@" \
    > "$OUT/${name}.log" 2>&1 &
}

echo "=== Wave 1: 41-State Plant PSII Core (CP43+RC+CP47 + 4 Explicit CT States) ==="
run_case core41_v48_cp43_full  --vib-48    --init cp43_508  --metric full --arm-rank 8 --back-rank 12 --dual-guide
run_case core41_v48_cp47_full  --vib-48    --init cp47_603  --metric full --arm-rank 8 --back-rank 12 --dual-guide
run_case core41_v48_trap_full  --vib-48    --init cp47_trap --metric full --arm-rank 8 --back-rank 12 --dual-guide
run_case core41_v48_rc_full    --vib-48    --init rc_pd1    --metric full --arm-rank 8 --back-rank 12 --dual-guide
run_case core41_b777_cp43_full --no-vib-48 --init cp43_508  --metric full --arm-rank 8 --back-rank 12 --dual-guide
run_case core41_b777_cp47_full --no-vib-48 --init cp47_603  --metric full --arm-rank 8 --back-rank 12 --dual-guide
run_case core41_b777_rc_full   --no-vib-48 --init rc_pd1    --metric full --arm-rank 8 --back-rank 12 --dual-guide
run_case core41_v48_cp43_plain --vib-48    --init cp43_508  --metric plain --no-backbone-bt --arm-rank 8 --back-rank 12
wait

echo "=== Wave 2: 41-State Convergence, BT Ablation, Undamped & Selective RC-ChlD1 ==="
run_case core41_v48_cp43_local   --vib-48    --init cp43_508  --metric local --no-backbone-bt --arm-rank 8 --back-rank 12
run_case core41_v48_cp43_noback  --vib-48    --init cp43_508  --metric full --no-backbone-bt --arm-rank 8 --back-rank 12 --dual-guide
run_case core41_v48_cp43_a12     --vib-48    --init cp43_508  --metric full --arm-rank 12 --back-rank 16 --dual-guide
run_case core41_v48_cp43_D8      --vib-48    --init cp43_508  --metric full --arm-rank 8 --back-rank 12 --degree 8 --dual-guide
run_case core41_v48g0_cp43_full  --vib-48 --vib-gamma 0.0 --init cp43_508 --metric full --arm-rank 8 --back-rank 12 --dual-guide
run_case core41_b777_trap_full   --no-vib-48 --init cp47_trap --metric full --arm-rank 8 --back-rank 12 --dual-guide
run_case core41_b777_rc_chld1    --no-vib-48 --init rc_chld1  --metric full --arm-rank 8 --back-rank 12 --dual-guide
run_case core41_v48_rc_chld1     --vib-48    --init rc_chld1  --metric full --arm-rank 8 --back-rank 12 --dual-guide
wait

echo "ALL PSII-CORE41 EXPLICIT-CT WAVES COMPLETE"
