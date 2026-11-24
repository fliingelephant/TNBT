#!/bin/bash
#SBATCH --job-name=tnbt-rub-conv
#SBATCH --partition=a128m512ue
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=benchmarks/rubrene/results_conv/slurm_%j.out
#SBATCH --error=benchmarks/rubrene/results_conv/slurm_%j.err

set -euo pipefail
cd /hpc2hdd/home/hzhou361/autoresearch/tnbt
mkdir -p benchmarks/rubrene/results_conv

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
        --temp 300 --chain-length 101 --t-max 200 --dt-out 2.0 \
        --degree 6 --max-lags 60 --metric full \
        "$@" --out "benchmarks/rubrene/results_conv/${tag}.npz" \
        > "benchmarks/rubrene/results_conv/${tag}.log" 2>&1 &
}

run_nc() {
    local tag="$1"
    shift
    srun --exact --exclusive -n 1 -c 8 --mem=15G \
        $PY -u benchmarks/rubrene/run_rubrene_noncptp.py \
        --temp 300 --chain-length 101 --t-max 200 --dt-out 2.0 \
        --degree 6 --max-lags 60 --metric full \
        "$@" --out "benchmarks/rubrene/results_conv/${tag}.npz" \
        > "benchmarks/rubrene/results_conv/${tag}.log" 2>&1 &
}

# Post-TDVP-fix convergence + band-weight vs local-weight + CPTP vs Non-CPTP (W_Q ON!)
run_cptp cptp5_loc_A8B16   --weight local --step-fs 2.0 --m-modes 5 --eta 1e-5 --arm-rank 8  --back-rank 16 --bundle-rank 16 --no-dual-guide
run_cptp cptp5_loc_A12B32  --weight local --step-fs 2.0 --m-modes 5 --eta 1e-5 --arm-rank 12 --back-rank 32 --bundle-rank 16 --no-dual-guide
run_cptp cptp4_band_A8B16  --weight band  --step-fs 2.0 --m-modes 4 --eta 1e-4 --arm-rank 8  --back-rank 16 --bundle-rank 16 --no-dual-guide
run_cptp cptp4_band_A12B32 --weight band  --step-fs 2.0 --m-modes 4 --eta 1e-4 --arm-rank 12 --back-rank 32 --bundle-rank 16 --no-dual-guide
run_cptp cptp5_band_A8B16  --weight band  --step-fs 2.0 --m-modes 5 --eta 1e-5 --arm-rank 8  --back-rank 16 --bundle-rank 16 --no-dual-guide
run_cptp cptp5_band_A12B32 --weight band  --step-fs 2.0 --m-modes 5 --eta 1e-5 --arm-rank 12 --back-rank 32 --bundle-rank 16 --no-dual-guide
run_nc   nc3_band_A8B16    --weight band  --step-fs 2.0 --m-modes 3 --eta 5e-4 --arm-rank 8  --back-rank 16 --bundle-rank 16 --no-dual-guide
run_nc   nc4_band_A12B32   --weight band  --step-fs 2.0 --m-modes 4 --eta 1e-4 --arm-rank 12 --back-rank 32 --bundle-rank 16 --no-dual-guide

wait
echo "ALL 8 CONVERGENCE RUNS FINISHED"
