#!/bin/bash
#SBATCH --job-name=tnbt-rub-ab
#SBATCH --partition=a128m512ue
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=benchmarks/rubrene/results_ab/slurm_%j.out
#SBATCH --error=benchmarks/rubrene/results_ab/slurm_%j.err

set -euo pipefail
cd /hpc2hdd/home/hzhou361/autoresearch/tnbt
mkdir -p benchmarks/rubrene/results_ab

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
        --temp 300 --chain-length 61 --t-max 120 --dt-out 2.0 --step-fs 2.0 \
        --weight band --m-modes 5 --eta 1e-5 \
        --degree 6 --max-lags 40 --no-dual-guide --metric full \
        "$@" --out "benchmarks/rubrene/results_ab/${tag}.npz" \
        > "benchmarks/rubrene/results_ab/${tag}.log" 2>&1 &
}

run_nc() {
    local tag="$1"
    shift
    srun --exact --exclusive -n 1 -c 8 --mem=15G \
        $PY -u benchmarks/rubrene/run_rubrene_noncptp.py \
        --temp 300 --chain-length 61 --t-max 120 --dt-out 2.0 --step-fs 2.0 \
        --weight band --m-modes 4 --eta 1e-4 \
        --degree 6 --max-lags 40 --no-dual-guide --metric full \
        "$@" --out "benchmarks/rubrene/results_ab/${tag}.npz" \
        > "benchmarks/rubrene/results_ab/${tag}.log" 2>&1 &
}

# Decouple A vs B on L=61, t=0..120fs (zero edge reflection up to 120fs)
run_cptp c5_A6_B16   --arm-rank 6  --back-rank 16 --bundle-rank 12
run_cptp c5_A12_B16  --arm-rank 12 --back-rank 16 --bundle-rank 16
run_cptp c5_A6_B32   --arm-rank 6  --back-rank 32 --bundle-rank 16
run_cptp c5_A8_B24   --arm-rank 8  --back-rank 24 --bundle-rank 16
run_cptp c5_A8_B32   --arm-rank 8  --back-rank 32 --bundle-rank 16
run_cptp c5_A8_B48   --arm-rank 8  --back-rank 48 --bundle-rank 16
run_nc   nc4_A8_B32  --arm-rank 8  --back-rank 32 --bundle-rank 16
run_nc   nc4_A8_B48  --arm-rank 8  --back-rank 48 --bundle-rank 16

wait
echo "ALL 8 AB-DECOUPLE RUNS FINISHED"
