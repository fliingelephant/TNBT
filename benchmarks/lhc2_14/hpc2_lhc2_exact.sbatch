#!/bin/bash
#SBATCH --job-name=tnbt-lhc2-exact
#SBATCH --partition=emergency_cpu
#SBATCH --account=root
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --chdir=/hpc2hdd/home/hzhou361/autoresearch/tnbt
#SBATCH --output=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/lhc2_14/results_exact/slurm_%j.out
#SBATCH --error=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/lhc2_14/results_exact/slurm_%j.err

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
OUT="benchmarks/lhc2_14/results_exact"
mkdir -p "$OUT"

run_step() {
    local tag="$1"; shift
    srun --exact --exclusive --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=11G \
        "$PY" benchmarks/lhc2_14/run.py --intra-gamma 0.0 --dual-guide "$@" --save "$OUT/${tag}.npz" \
        > "$OUT/${tag}.log" 2>&1 &
}

# === WAVE 1: Exact Runeson 2025 undamped (intra_gamma=0) 4-tier Pareto on canonical LHCII ===
run_step plain_a8_b12       --metric plain --no-backbone-bt --arm-rank 8  --back-rank 12 --step-fs 4.0 --t-max 2000
run_step local_a8_b12       --metric local --no-backbone-bt --arm-rank 8  --back-rank 12 --step-fs 4.0 --t-max 2000
run_step full_noback_a8_b12 --metric full  --no-backbone-bt --arm-rank 8  --back-rank 12 --step-fs 4.0 --t-max 2000
run_step full_a8_b12        --metric full  --backbone-bt    --arm-rank 8  --back-rank 12 --step-fs 4.0 --t-max 2000
run_step plain_a12_b16      --metric plain --no-backbone-bt --arm-rank 12 --back-rank 16 --step-fs 4.0 --t-max 2000
run_step local_a12_b16      --metric local --no-backbone-bt --arm-rank 12 --back-rank 16 --step-fs 4.0 --t-max 2000
run_step full_a12_b16       --metric full  --backbone-bt    --arm-rank 12 --back-rank 16 --step-fs 4.0 --t-max 2000
run_step full_a16_b24       --metric full  --backbone-bt    --arm-rank 16 --back-rank 24 --step-fs 4.0 --t-max 2000
wait
echo "LHC2 EXACT WAVE 1 DONE"

# === WAVE 2..4: Exact Runeson 2025 static disorder (sigma=120 cm^-1, 24 seeds, intra_gamma=0) ===
for base in 0 8 16; do
    for k in 0 1 2 3 4 5 6 7; do
        s=$((base + k))
        run_step "$(printf 'dis_s%02d_a8_b12' $s)" --metric full --backbone-bt --arm-rank 8 --back-rank 12 --step-fs 4.0 --t-max 2000 --disorder-seed "$s"
    done
    wait
    echo "LHC2 EXACT DISORDER BATCH $base..$((base+7)) DONE"
done
echo "LHC2 EXACT ALL DONE"
