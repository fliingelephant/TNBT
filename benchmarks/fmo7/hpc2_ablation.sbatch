#!/bin/bash
#SBATCH --job-name=tnbt-fmo7-abl
#SBATCH --partition=emergency_cpu
#SBATCH --account=root
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --chdir=/hpc2hdd/home/hzhou361/autoresearch/tnbt
#SBATCH --output=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/fmo7/results/slurm_%j.out
#SBATCH --error=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/fmo7/results/slurm_%j.err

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
OUT="benchmarks/fmo7/results"
mkdir -p "$OUT"

run_suite() {
    local suite="$1"
    srun --exact --exclusive --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=11G \
        "$PY" benchmarks/fmo7/ablation.py --suite "$suite" --out-dir "$OUT" \
        > "$OUT/${suite}.log" 2>&1 &
}

# Wave 1: 4 concurrent suites
run_suite pareto77
run_suite pareto300
run_suite pareto_exc6
run_suite anchor300
wait

# Wave 2: fast remaining suites
run_suite dt_conv
run_suite sensitivity
wait

echo "FMO7 ABLATION COMPLETE"
