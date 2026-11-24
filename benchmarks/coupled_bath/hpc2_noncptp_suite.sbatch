#!/bin/bash
#SBATCH --job-name=tnbt-noncptp
#SBATCH --partition=emergency_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --cpus-per-task=4
#SBATCH --mem=180G
#SBATCH --time=03:00:00
#SBATCH --output=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/coupled_bath/results/slurm_noncptp_%j.out
#SBATCH --error=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/coupled_bath/results/slurm_noncptp_%j.err

set -euo pipefail
cd /hpc2hdd/home/hzhou361/autoresearch/tnbt
mkdir -p benchmarks/coupled_bath/results benchmarks/holstein_mobility/results_heom

PY=/hpc2hdd/home/hzhou361/autoresearch/FMO/.venv/bin/python
export PYTHONPATH=/hpc2hdd/home/hzhou361/autoresearch/tnbt
export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=4"

run_step() {
    local log="$1"; shift
    srun --exact --exclusive -n 1 -c 4 --mem=14G "$@" > "$log" 2>&1 &
}

# 1. Head-to-Head Classical Non-CPTP vs CPTP Pareto (Chan Fig. 2 + Sub-Ohmic s=0.5 vs True Exact Ket T-TEDOPA)
run_step benchmarks/coupled_bath/results/log_noncptp_vs_cptp.out \
    $PY -u benchmarks/coupled_bath/bench_noncptp_vs_cptp.py

# 2-7. Verbatim Mitric PRB 2026 N=15 ALL 6 g/w0 values with Exact Paired Brownian-Bargmann-HEOM + Full Primal-Dual TNBT!
for g in 0.05 0.15 0.25 0.50 0.80 1.70; do
    run_step "benchmarks/holstein_mobility/results_heom/log_N15_D6_g${g}.out" \
        $PY -u benchmarks/holstein_mobility/bench_mitric_brownian_heom.py \
        --n-sites 15 --gamma-over-w0 "$g" --n-mats 2 --degree 6 \
        --t-init 0.25 --t-eq 40.0 --t-max 20.0 --dt 0.10 --arm-rank 8 --back-rank 16 --metric full \
        --out "benchmarks/holstein_mobility/results_heom/mitric_heom_N15_D6_A8B16_g${g}.npz"
done

# 8-9. Mitric N=15 Convergence Checks (D=8, A=12, B=20 at g/w0 = 0.50, 1.70)
for g in 0.50 1.70; do
    run_step "benchmarks/holstein_mobility/results_heom/log_N15_D8_g${g}.out" \
        $PY -u benchmarks/holstein_mobility/bench_mitric_brownian_heom.py \
        --n-sites 15 --gamma-over-w0 "$g" --n-mats 2 --degree 8 \
        --t-init 0.25 --t-eq 40.0 --t-max 20.0 --dt 0.10 --arm-rank 12 --back-rank 20 --metric full \
        --out "benchmarks/holstein_mobility/results_heom/mitric_heom_N15_D8_A12B20_g${g}.npz"
done

# 10. Mitric N=15 Independent Fixed-Point Cross-Check from Bare Gibbs (T_init=1.0, t_eq=60.0) at g/w0=0.50!
run_step benchmarks/holstein_mobility/results_heom/log_N15_D6_Tinit1_g0.50.out \
    $PY -u benchmarks/holstein_mobility/bench_mitric_brownian_heom.py \
    --n-sites 15 --gamma-over-w0 0.50 --n-mats 2 --degree 6 \
    --t-init 1.0 --t-eq 60.0 --t-max 20.0 --dt 0.10 --arm-rank 8 --back-rank 16 --metric full \
    --out benchmarks/holstein_mobility/results_heom/mitric_heom_N15_D6_Tinit1_g0.50.npz

# 11. Mitric N=21 Finite-Size Scaling Check (g/w0 = 0.50)
run_step benchmarks/holstein_mobility/results_heom/log_N21_D6_g0.50.out \
    $PY -u benchmarks/holstein_mobility/bench_mitric_brownian_heom.py \
    --n-sites 21 --gamma-over-w0 0.50 --n-mats 2 --degree 6 \
    --t-init 0.25 --t-eq 40.0 --t-max 20.0 --dt 0.10 --arm-rank 8 --back-rank 16 --metric full \
    --out benchmarks/holstein_mobility/results_heom/mitric_heom_N21_D6_A8B16_g0.50.npz

# 12. Mitric N=15 g/w0=0.50 Plain SVD vs Full Primal-Dual BT ablation!
run_step benchmarks/holstein_mobility/results_heom/log_N15_D6_plain_g0.50.out \
    $PY -u benchmarks/holstein_mobility/bench_mitric_brownian_heom.py \
    --n-sites 15 --gamma-over-w0 0.50 --n-mats 2 --degree 6 \
    --t-init 0.25 --t-eq 40.0 --t-max 20.0 --dt 0.10 --arm-rank 8 --back-rank 16 --metric plain \
    --out benchmarks/holstein_mobility/results_heom/mitric_heom_N15_D6_A8B16_plain_g0.50.npz

wait
echo "ALL 12 NON-CPTP PAIRED BROWNIAN-HEOM TASKS COMPLETED"
