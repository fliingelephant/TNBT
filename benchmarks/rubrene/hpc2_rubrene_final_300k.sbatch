#!/bin/bash
#SBATCH --job-name=tnbt-rub-300k
#SBATCH --partition=a128m512ue
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=benchmarks/rubrene/results_final_300k/slurm_%j.out
#SBATCH --error=benchmarks/rubrene/results_final_300k/slurm_%j.err

set -euo pipefail
cd /hpc2hdd/home/hzhou361/autoresearch/tnbt
mkdir -p benchmarks/rubrene/results_final_300k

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
        --degree 6 --max-lags 60 --dual-arm-rank 8 --dual-back-rank 8 \
        --bundle-rank 16 --no-dual-guide --metric full \
        "$@" --out "benchmarks/rubrene/results_final_300k/${tag}.npz" \
        > "benchmarks/rubrene/results_final_300k/${tag}.log" 2>&1 &
}

run_nc() {
    local tag="$1"
    shift
    srun --exact --exclusive -n 1 -c 8 --mem=15G \
        $PY -u benchmarks/rubrene/run_rubrene_noncptp.py \
        --temp 300 --chain-length 200 --t-max 450 --dt-out 2.0 --step-fs 2.0 \
        --degree 6 --max-lags 60 --dual-arm-rank 8 --dual-back-rank 8 \
        --bundle-rank 16 --no-dual-guide --metric full \
        "$@" --out "benchmarks/rubrene/results_final_300k/${tag}.npz" \
        > "benchmarks/rubrene/results_final_300k/${tag}.log" 2>&1 &
}

# 1:1 Verbatim L=200, T=300K, 450fs Rubrene convergence matrix (post-TDVP-fix, W_Q ON, int64-fast)
run_nc   nc4_band_e2e5_A12B16  --weight band  --m-modes 4 --eta 2e-5 --arm-rank 12 --back-rank 16
run_nc   nc4_band_e1e4_A12B16  --weight band  --m-modes 4 --eta 1e-4 --arm-rank 12 --back-rank 16
run_nc   nc4_band_e1e4_A16B16  --weight band  --m-modes 4 --eta 1e-4 --arm-rank 16 --back-rank 16
run_nc   nc4_band_e1e4_A12B24  --weight band  --m-modes 4 --eta 1e-4 --arm-rank 12 --back-rank 24
run_cptp cptp5_band_e3e4_A12B16 --weight band --m-modes 5 --eta 3e-4 --arm-rank 12 --back-rank 16
run_cptp cptp5_band_e3e4_A16B16 --weight band --m-modes 5 --eta 3e-4 --arm-rank 16 --back-rank 16
run_cptp cptp5_loc_e1e5_A12B16  --weight local --m-modes 5 --eta 1e-5 --arm-rank 12 --back-rank 16
run_cptp cptp5_band_e3e4_A12B24 --weight band --m-modes 5 --eta 3e-4 --arm-rank 12 --back-rank 24

wait
echo "ALL 8 FINAL 300K L=200 RUNS FINISHED"
