#!/bin/bash
#SBATCH --job-name=tnbt-ising
#SBATCH --partition=emergency_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=4
#SBATCH --mem=240G
#SBATCH --time=08:00:00
#SBATCH --output=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/dissipative_spin/results/slurm_ising_%j.out
#SBATCH --error=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/dissipative_spin/results/slurm_ising_%j.err

set -euo pipefail
cd /hpc2hdd/home/hzhou361/autoresearch/tnbt
mkdir -p benchmarks/dissipative_spin/results

PY=/hpc2hdd/home/hzhou361/autoresearch/FMO/.venv/bin/python
export PYTHONPATH=/hpc2hdd/home/hzhou361/autoresearch/tnbt
export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=4"

run_step() {
    local tag="$1"; shift
    srun --exact --exclusive -n 1 -c 4 --mem=14G \
        $PY -u benchmarks/dissipative_spin/bench_ising_mb.py "$@" \
        > "benchmarks/dissipative_spin/results/log_${tag}.out" 2>&1 &
}

# 2 fair 5-way many-body ablations (N=8 and N=16)
run_step abl_N8   --mode ablation --n-sites 8  --alpha 0.40 --j-zz 0.50 --s 1.0 --m 6 --t-max 8.0 --dt 0.1
run_step abl_N16  --mode ablation --n-sites 16 --alpha 0.40 --j-zz 0.50 --s 1.0 --m 6 --t-max 8.0 --dt 0.1

# 6 vertical dissipation-induced QPT quenches at bare-paramagnetic J/Delta = 0.5 (N=16, Ohmic s=1)
for a in 0.00 0.15 0.30 0.45 0.60 0.80; do
    run_step "q_N16_J050_a${a}" --mode quench --n-sites 16 --alpha "$a" --j-zz 0.50 --s 1.0 --m 6 --t-max 12.0 --dt 0.1 --arm-rank 8 --back-rank 16
done

# 4 horizontal J-sweep quenches at fixed alpha = 0.40 (N=16, Ohmic s=1)
for j in 0.00 0.15 0.30 0.60; do
    run_step "q_N16_a040_J${j}" --mode quench --n-sites 16 --alpha 0.40 --j-zz "$j" --s 1.0 --m 6 --t-max 12.0 --dt 0.1 --arm-rank 8 --back-rank 16
done

# 2 large-scale N=24 Ohmic chains (alpha=0 vs alpha=0.40 at J=0.5)
run_step q_N24_a000 --mode quench --n-sites 24 --alpha 0.00 --j-zz 0.50 --s 1.0 --m 6 --t-max 12.0 --dt 0.1 --arm-rank 8 --back-rank 16
run_step q_N24_a040 --mode quench --n-sites 24 --alpha 0.40 --j-zz 0.50 --s 1.0 --m 6 --t-max 12.0 --dt 0.1 --arm-rank 8 --back-rank 16

# 2 Sub-Ohmic (s=0.5) many-body N=16 dissipative Ising chains
run_step q_N16_sub_a010 --mode quench --n-sites 16 --alpha 0.10 --j-zz 0.50 --s 0.5 --m 6 --t-max 12.0 --dt 0.1 --arm-rank 8 --back-rank 16
run_step q_N16_sub_a025 --mode quench --n-sites 16 --alpha 0.25 --j-zz 0.50 --s 0.5 --m 6 --t-max 12.0 --dt 0.1 --arm-rank 8 --back-rank 16

wait
echo "ALL 16 MANY-BODY ISING TASKS COMPLETED"
