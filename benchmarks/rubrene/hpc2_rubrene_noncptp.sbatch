#!/bin/bash
#SBATCH --job-name=tnbt-rubnc300
#SBATCH --partition=emergency_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=benchmarks/rubrene/results_nc/slurm_%j.out
#SBATCH --error=benchmarks/rubrene/results_nc/slurm_%j.err

set -euo pipefail
cd /hpc2hdd/home/hzhou361/autoresearch/tnbt
mkdir -p benchmarks/rubrene/results_nc

PY=/hpc2hdd/home/hzhou361/autoresearch/FMO/.venv/bin/python
export PYTHONPATH=/hpc2hdd/home/hzhou361/autoresearch/tnbt:/hpc2hdd/home/hzhou361/autoresearch/FMO
export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=8"

run_one() {
    local tag="$1"
    shift
    srun --exact --exclusive -n 1 -c 8 --mem=15G \
        $PY -u benchmarks/rubrene/run_rubrene_noncptp.py \
        --temp 300 --chain-length 200 --t-max 450 --dt-out 2.0 \
        "$@" --out "benchmarks/rubrene/results_nc/${tag}.npz" \
        > "benchmarks/rubrene/results_nc/${tag}.log" 2>&1 &
}

run_one nc300_m3_e5e4        --m-modes 3 --eta 5e-4 --step-fs 2.0 --degree 6 --arm-rank 6 --back-rank 12 --metric full
run_one nc300_m3_e1e4        --m-modes 3 --eta 1e-4 --step-fs 2.0 --degree 6 --arm-rank 6 --back-rank 12 --metric full
run_one nc300_m4_e5e4        --m-modes 4 --eta 5e-4 --step-fs 2.0 --degree 6 --arm-rank 6 --back-rank 12 --metric full
run_one nc300_m4_e1e4        --m-modes 4 --eta 1e-4 --step-fs 2.0 --degree 6 --arm-rank 6 --back-rank 12 --metric full
run_one nc300_m3_e5e4_A8B16  --m-modes 3 --eta 5e-4 --step-fs 2.0 --degree 6 --arm-rank 8 --back-rank 16 --metric full
run_one nc300_m3_e5e4_dt1    --m-modes 3 --eta 5e-4 --step-fs 1.0 --degree 6 --arm-rank 6 --back-rank 12 --metric full
run_one nc300_m3_e5e4_D8     --m-modes 3 --eta 5e-4 --step-fs 2.0 --degree 8 --arm-rank 6 --back-rank 12 --metric full
run_one nc300_m3_e5e4_plain  --m-modes 3 --eta 5e-4 --step-fs 2.0 --degree 6 --arm-rank 6 --back-rank 12 --metric plain --no-dual-guide

wait
echo "ALL 8 NON-CPTP RUBRENE 300K RUNS FINISHED"
