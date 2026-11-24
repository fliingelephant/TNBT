#!/bin/bash
#SBATCH --job-name=tnbt-qd-mech
#SBATCH --partition=emergency_cpu
#SBATCH --account=root
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=02:00:00
#SBATCH --chdir=/hpc2hdd/home/hzhou361/autoresearch/tnbt
#SBATCH --output=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/qd_superradiance/results_clean/slurm_mech_%j.out
#SBATCH --error=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/qd_superradiance/results_clean/slurm_mech_%j.err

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
OUT="benchmarks/qd_superradiance/results_clean"
mkdir -p "$OUT"

run_step() {
    local tag="$1"; shift
    srun --exact --exclusive --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=18G \
        "$PY" benchmarks/qd_superradiance/run.py --max-lags 0 "$@" --save "$OUT/${tag}.npz" \
        > "$OUT/${tag}.log" 2>&1 &
}

# === WAVE 1: Mechanism Phase Diagram (4K phonons vs NO phonons across realistic detuning 0.05..0.40 meV, N=16 & N=30) ===
run_step det005_n16_noph_b36   --n-sites 16 --gamma-inv-ps 50 --t-max-ps 30 --dt-ps 0.4 --detuning-std-mev 0.05 --no-phonons --back-rank 36 --metric full --backbone-bt --dual-back-rank 20 --backbone-bundle-rank 20
run_step det010_n16_noph_b36   --n-sites 16 --gamma-inv-ps 50 --t-max-ps 30 --dt-ps 0.4 --detuning-std-mev 0.10 --no-phonons --back-rank 36 --metric full --backbone-bt --dual-back-rank 20 --backbone-bundle-rank 20
run_step det020_n16_noph_b36   --n-sites 16 --gamma-inv-ps 50 --t-max-ps 30 --dt-ps 0.4 --detuning-std-mev 0.20 --no-phonons --back-rank 36 --metric full --backbone-bt --dual-back-rank 20 --backbone-bundle-rank 20
run_step det040_n16_noph_b36   --n-sites 16 --gamma-inv-ps 50 --t-max-ps 30 --dt-ps 0.4 --detuning-std-mev 0.40 --no-phonons --back-rank 36 --metric full --backbone-bt --dual-back-rank 20 --backbone-bundle-rank 20
run_step det020_n16_full_b36   --n-sites 16 --gamma-inv-ps 50 --t-max-ps 30 --dt-ps 0.4 --detuning-std-mev 0.20 --degree 3 --arm-rank 8 --back-rank 36 --metric full --backbone-bt --dual-arm-rank 10 --dual-back-rank 20 --bundle-rank 12 --backbone-bundle-rank 20
run_step det040_n16_full_b36   --n-sites 16 --gamma-inv-ps 50 --t-max-ps 30 --dt-ps 0.4 --detuning-std-mev 0.40 --degree 3 --arm-rank 8 --back-rank 36 --metric full --backbone-bt --dual-arm-rank 10 --dual-back-rank 20 --bundle-rank 12 --backbone-bundle-rank 20
run_step det005_n30_noph_b36   --n-sites 30 --gamma-inv-ps 50 --t-max-ps 18 --dt-ps 0.3 --detuning-std-mev 0.05 --no-phonons --back-rank 36 --metric full --backbone-bt --dual-back-rank 20 --backbone-bundle-rank 20
run_step det010_n30_full_b36   --n-sites 30 --gamma-inv-ps 50 --t-max-ps 18 --dt-ps 0.3 --detuning-std-mev 0.10 --degree 3 --arm-rank 8 --back-rank 36 --metric full --backbone-bt --dual-arm-rank 10 --dual-back-rank 20 --bundle-rank 12 --backbone-bundle-rank 20
wait
echo "QD MECHANISM WAVE 1 DONE"

# === WAVE 2: Complete N=30 detuning + dipole-dipole J_coll + N=40 detuning ===
run_step det010_n30_noph_b36   --n-sites 30 --gamma-inv-ps 50 --t-max-ps 18 --dt-ps 0.3  --detuning-std-mev 0.10 --no-phonons --back-rank 36 --metric full --backbone-bt --dual-back-rank 20 --backbone-bundle-rank 20
run_step det020_n30_noph_b36   --n-sites 30 --gamma-inv-ps 50 --t-max-ps 18 --dt-ps 0.3  --detuning-std-mev 0.20 --no-phonons --back-rank 36 --metric full --backbone-bt --dual-back-rank 20 --backbone-bundle-rank 20
run_step det020_n30_full_b36   --n-sites 30 --gamma-inv-ps 50 --t-max-ps 18 --dt-ps 0.3  --detuning-std-mev 0.20 --degree 3 --arm-rank 8 --back-rank 36 --metric full --backbone-bt --dual-arm-rank 10 --dual-back-rank 20 --bundle-rank 12 --backbone-bundle-rank 20
run_step det005_n40_full_b48   --n-sites 40 --gamma-inv-ps 50 --t-max-ps 15 --dt-ps 0.25 --detuning-std-mev 0.05 --degree 3 --arm-rank 8 --back-rank 48 --metric full --backbone-bt --dual-arm-rank 10 --dual-back-rank 24 --bundle-rank 12 --backbone-bundle-rank 24
run_step det005_n40_noph_b48   --n-sites 40 --gamma-inv-ps 50 --t-max-ps 15 --dt-ps 0.25 --detuning-std-mev 0.05 --no-phonons --back-rank 48 --metric full --backbone-bt --dual-back-rank 24 --backbone-bundle-rank 24
run_step det020_n16_T20K_b36   --n-sites 16 --gamma-inv-ps 50 --t-max-ps 30 --dt-ps 0.4  --detuning-std-mev 0.20 --temp-k 20.0 --degree 3 --arm-rank 8 --back-rank 36 --metric full --backbone-bt --dual-arm-rank 10 --dual-back-rank 20 --bundle-rank 12 --backbone-bundle-rank 20
run_step g50_n16_T20K_b36      --n-sites 16 --gamma-inv-ps 50 --t-max-ps 30 --dt-ps 0.4  --temp-k 20.0 --degree 3 --arm-rank 8 --back-rank 36 --metric full --backbone-bt --dual-arm-rank 10 --dual-back-rank 20 --bundle-rank 12 --backbone-bundle-rank 20
run_step det010_n16_T20K_b36   --n-sites 16 --gamma-inv-ps 50 --t-max-ps 30 --dt-ps 0.4  --detuning-std-mev 0.10 --temp-k 20.0 --degree 3 --arm-rank 8 --back-rank 36 --metric full --backbone-bt --dual-arm-rank 10 --dual-back-rank 20 --bundle-rank 12 --backbone-bundle-rank 20
wait
echo "QD MECHANISM ALL DONE"
