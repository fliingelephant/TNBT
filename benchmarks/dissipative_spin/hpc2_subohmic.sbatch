#!/bin/bash
#SBATCH --job-name=tnbt-subohm
#SBATCH --partition=emergency_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=4
#SBATCH --mem=240G
#SBATCH --time=06:00:00
#SBATCH --output=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/dissipative_spin/results/slurm_subohm_%j.out
#SBATCH --error=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/dissipative_spin/results/slurm_subohm_%j.err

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
        $PY -u benchmarks/dissipative_spin/bench_subohmic_1site.py "$@" \
        > "benchmarks/dissipative_spin/results/log_${tag}.out" 2>&1 &
}

# 7 ablation tasks (alpha in {0.08, 0.107, 0.15} x m in {6, 8} + m=10 at critical 0.107)
run_step abl_a008_m6  --mode ablation --alpha 0.080 --m 6 --t-max 100.0 --dt 0.5
run_step abl_a008_m8  --mode ablation --alpha 0.080 --m 8 --t-max 100.0 --dt 0.5
run_step abl_a107_m6  --mode ablation --alpha 0.107 --m 6 --t-max 100.0 --dt 0.5
run_step abl_a107_m8  --mode ablation --alpha 0.107 --m 8 --t-max 100.0 --dt 0.5
run_step abl_a107_m10 --mode ablation --alpha 0.107 --m 10 --t-max 100.0 --dt 0.5
run_step abl_a150_m6  --mode ablation --alpha 0.150 --m 6 --t-max 100.0 --dt 0.5
run_step abl_a150_m8  --mode ablation --alpha 0.150 --m 8 --t-max 100.0 --dt 0.5

# 9 QPT sweep tasks across exact Winter PRL 2009 critical coupling alpha_c ~= 0.1065
for a in 0.040 0.060 0.080 0.095 0.107 0.120 0.140 0.170 0.220; do
    run_step "qpt_a${a}" --mode qpt --alpha "$a" --m 8 --t-max 100.0 --dt 0.5
done

wait
echo "ALL 16 SUB-OHMIC TASKS COMPLETED"
