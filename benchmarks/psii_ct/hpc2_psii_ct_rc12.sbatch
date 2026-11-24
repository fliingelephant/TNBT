#!/bin/bash
#SBATCH -J tnbt-psii-rc12
#SBATCH -p emergency_cpu
#SBATCH -N 1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH -t 04:00:00
#SBATCH -o /hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/psii_ct/results_rc12/slurm_%j.out
#SBATCH -e /hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/psii_ct/results_rc12/slurm_%j.err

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

echo "=== Wave 1: 12-State PSII-RC + 4 CT Physics (300K, 80K, 20K, 48vib vs 0vib, selective pathways) ==="
run_case rc12_300k_drude48_unif  --temp-k 300 --bath drude48 --init uniform_rc --metric full --arm-rank 8 --back-rank 12 --dual-guide
run_case rc12_300k_drude48_g0    --temp-k 300 --bath drude48 --vib-gamma 0.0 --init uniform_rc --metric full --arm-rank 8 --back-rank 12 --dual-guide
run_case rc12_300k_drude0_unif   --temp-k 300 --bath drude0  --init uniform_rc --metric full --arm-rank 8 --back-rank 12 --dual-guide
run_case rc12_300k_drude48_chld1 --temp-k 300 --bath drude48 --init chld1 --metric full --arm-rank 8 --back-rank 12 --dual-guide
run_case rc12_300k_drude48_pd    --temp-k 300 --bath drude48 --init pd_pair --metric full --arm-rank 8 --back-rank 12 --dual-guide
run_case rc12_80k_drude48_unif   --temp-k 80  --bath drude48 --init uniform_rc --metric full --arm-rank 8 --back-rank 12 --dual-guide
run_case rc12_20k_drude48_unif   --temp-k 20  --bath drude48 --init uniform_rc --metric full --arm-rank 8 --back-rank 12 --dual-guide
run_case rc12_20k_ohmic_v340     --temp-k 20  --bath sciadv_ohmic_v340 --init uniform_rc --metric full --arm-rank 8 --back-rank 12 --dual-guide
wait

echo "=== Wave 2: 4-Tier BT Pareto + Exact Convergence (dt=2, D=8, (12,16), (16,24)) + 20K Control ==="
run_case rc12_300k_plain_a8      --temp-k 300 --bath drude48 --init uniform_rc --metric plain --no-backbone-bt --arm-rank 8 --back-rank 12
run_case rc12_300k_local_a8      --temp-k 300 --bath drude48 --init uniform_rc --metric local --no-backbone-bt --arm-rank 8 --back-rank 12
run_case rc12_300k_noback_a8     --temp-k 300 --bath drude48 --init uniform_rc --metric full  --no-backbone-bt --arm-rank 8 --back-rank 12 --dual-guide
run_case rc12_300k_full_a12      --temp-k 300 --bath drude48 --init uniform_rc --metric full --arm-rank 12 --back-rank 16 --dual-guide
run_case rc12_300k_full_a16      --temp-k 300 --bath drude48 --init uniform_rc --metric full --arm-rank 16 --back-rank 24 --dual-guide
run_case rc12_300k_dt2           --temp-k 300 --bath drude48 --init uniform_rc --metric full --arm-rank 8 --back-rank 12 --step-fs 2.0 --dual-guide
run_case rc12_300k_D8            --temp-k 300 --bath drude48 --init uniform_rc --metric full --arm-rank 8 --back-rank 12 --degree 8 --dual-guide
run_case rc12_20k_drude0_unif    --temp-k 20  --bath drude0  --init uniform_rc --metric full --arm-rank 8 --back-rank 12 --dual-guide
wait

echo "=== Wave 3: Static Conformational Heterogeneity Ensemble (seeds 0..7, Sci. Adv. 2024 exact sigma) ==="
for s in 0 1 2 3 4 5 6 7; do
  run_case "rc12_300k_dis_s$(printf '%02d' $s)" --temp-k 300 --bath drude48 --init uniform_rc --disorder-seed $s --metric full --arm-rank 8 --back-rank 12 --dual-guide
done
wait

echo "=== Wave 4: Static Conformational Heterogeneity Ensemble (seeds 8..15) ==="
for s in 8 9 10 11 12 13 14 15; do
  run_case "rc12_300k_dis_s$(printf '%02d' $s)" --temp-k 300 --bath drude48 --init uniform_rc --disorder-seed $s --metric full --arm-rank 8 --back-rank 12 --dual-guide
done
wait

echo "ALL PSII-RC12 EXPLICIT-CT WAVES COMPLETE"
