#!/bin/bash
#SBATCH --job-name=tnbt-rub-bt
#SBATCH --partition=emergency_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=benchmarks/rubrene/results_bt/slurm_%j.out
#SBATCH --error=benchmarks/rubrene/results_bt/slurm_%j.err

set -euo pipefail
cd /hpc2hdd/home/hzhou361/autoresearch/tnbt
mkdir -p benchmarks/rubrene/results_bt

PY=/hpc2hdd/home/hzhou361/autoresearch/FMO/.venv/bin/python
export PYTHONPATH=/hpc2hdd/home/hzhou361/autoresearch/tnbt:/hpc2hdd/home/hzhou361/autoresearch/FMO
export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=8"

run_cptp() {
    local tag="$1"
    shift
    srun --exact --exclusive -n 1 -c 8 --mem=15G \
        $PY -u benchmarks/rubrene/run_rubrene.py \
        --temp 300 --chain-length 200 --t-max 450 --dt-out 2.0 --step-fs 2.0 \
        --degree 6 --max-lags 40 --no-dual-guide --metric full \
        "$@" --out "benchmarks/rubrene/results_bt/${tag}.npz" \
        > "benchmarks/rubrene/results_bt/${tag}.log" 2>&1 &
}

run_nc() {
    local tag="$1"
    shift
    srun --exact --exclusive -n 1 -c 8 --mem=15G \
        $PY -u benchmarks/rubrene/run_rubrene_noncptp.py \
        --temp 300 --chain-length 200 --t-max 450 --dt-out 2.0 --step-fs 2.0 \
        --degree 6 --max-lags 40 --no-dual-guide --metric full \
        "$@" --out "benchmarks/rubrene/results_bt/${tag}.npz" \
        > "benchmarks/rubrene/results_bt/${tag}.log" 2>&1 &
}

run_cptp cptp_m4_e1e4_A6B12  --m-modes 4 --eta 1e-4 --arm-rank 6 --back-rank 12 --bundle-rank 10
run_cptp cptp_m4_e1e4_A8B16  --m-modes 4 --eta 1e-4 --arm-rank 8 --back-rank 16 --bundle-rank 10
run_cptp cptp_m4_e1e5_A6B12  --m-modes 4 --eta 1e-5 --arm-rank 6 --back-rank 12 --bundle-rank 10
run_cptp cptp_m5_e1e5_A6B12  --m-modes 5 --eta 1e-5 --arm-rank 6 --back-rank 12 --bundle-rank 10
run_nc   nc_m3_e5e4_A6B12    --m-modes 3 --eta 5e-4 --arm-rank 6 --back-rank 12 --bundle-rank 10
run_nc   nc_m3_e5e4_A8B16    --m-modes 3 --eta 5e-4 --arm-rank 8 --back-rank 16 --bundle-rank 10
run_nc   nc_m3_e1e4_A6B12    --m-modes 3 --eta 1e-4 --arm-rank 6 --back-rank 12 --bundle-rank 10
run_nc   nc_m4_e1e4_A6B12    --m-modes 4 --eta 1e-4 --arm-rank 6 --back-rank 12 --bundle-rank 10

wait
echo "ALL 8 RUBRENE FULL-BT RUNS FINISHED"
