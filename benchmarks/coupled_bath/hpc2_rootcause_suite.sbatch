#!/bin/bash
#SBATCH --job-name=tnbt-rootfix
#SBATCH --partition=emergency_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=4
#SBATCH --mem=240G
#SBATCH --time=06:00:00
#SBATCH --output=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/coupled_bath/results/slurm_rootfix_%j.out
#SBATCH --error=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/coupled_bath/results/slurm_rootfix_%j.err

set -euo pipefail
cd /hpc2hdd/home/hzhou361/autoresearch/tnbt
mkdir -p benchmarks/coupled_bath/results benchmarks/dissipative_spin/results benchmarks/holstein_mobility/results_unified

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

# 1. Full pytest regression + new root-cause unit tests (42 tests)
run_step benchmarks/coupled_bath/results/log_pytest.out \
    $PY -m pytest -q tests/

# 2-3. Drift 2 (Dressed-Pilot W(w)) & Drift 3 (Compressibility Tr(P_mode)) Controlled Ablation on Sub-Ohmic alpha_c=0.107
run_step benchmarks/dissipative_spin/results/log_drift23_m6.out \
    $PY -u benchmarks/dissipative_spin/bench_drift23_ablation.py --alpha 0.107 --m 6 --out benchmarks/dissipative_spin/results/drift23_a107_m6.json
run_step benchmarks/dissipative_spin/results/log_drift23_m8.out \
    $PY -u benchmarks/dissipative_spin/bench_drift23_ablation.py --alpha 0.107 --m 8 --out benchmarks/dissipative_spin/results/drift23_a107_m8.json

# 4-6. Unified Finite-T Coupled WH (m=4, O(1/w^4)) on Mitric PRB 2026 N=4 (exact PIMC <H_e> = -1.2459)
for g in 0.15 0.50 1.70; do
    run_step "benchmarks/holstein_mobility/results_unified/log_N4_m4_g${g}.out" \
        $PY -u benchmarks/holstein_mobility/bench_coupled_mitric.py \
        --n-sites 4 --gamma-over-w0 "$g" --m 4 --rolloff 4 --max-deg 8 --comp-weight 1e-4 \
        --t-eq 14.0 --t-max 16.0 --dt 0.10 --arm-rank 8 --back-rank 16 --krylov-dim 14 \
        --out "benchmarks/holstein_mobility/results_unified/mitric_unified_N4_m4_g${g}.npz"
done

# 7-9. Unified Finite-T Coupled WH (m=6, O(1/w^6)) on Mitric PRB 2026 N=4 (convergence + higher roll-off check)
for g in 0.15 0.50 1.70; do
    run_step "benchmarks/holstein_mobility/results_unified/log_N4_m6_g${g}.out" \
        $PY -u benchmarks/holstein_mobility/bench_coupled_mitric.py \
        --n-sites 4 --gamma-over-w0 "$g" --m 6 --rolloff 6 --max-deg 6 --comp-weight 1e-4 \
        --t-eq 14.0 --t-max 16.0 --dt 0.10 --arm-rank 8 --back-rank 16 --krylov-dim 14 \
        --out "benchmarks/holstein_mobility/results_unified/mitric_unified_N4_m6_g${g}.npz"
done

# 10-12. Unified Finite-T Coupled WH (m=4, O(1/w^4)) on VERBATIM Mitric PRB 2026 N=15 (exact PIMC <H_e> = -1.195, Fig. 1!)
for g in 0.15 0.50 1.70; do
    run_step "benchmarks/holstein_mobility/results_unified/log_N15_m4_g${g}.out" \
        $PY -u benchmarks/holstein_mobility/bench_coupled_mitric.py \
        --n-sites 15 --gamma-over-w0 "$g" --m 4 --rolloff 4 --max-deg 8 --comp-weight 1e-4 \
        --t-eq 12.0 --t-max 20.0 --dt 0.10 --arm-rank 8 --back-rank 16 --krylov-dim 14 \
        --out "benchmarks/holstein_mobility/results_unified/mitric_unified_N15_m4_g${g}.npz"
done

# 13-14. Mitric N=15 Unified WH higher-accuracy cross-check (g=0.50, 1.70 with comp_weight=1e-3 -> even lower occupation!)
for g in 0.50 1.70; do
    run_step "benchmarks/holstein_mobility/results_unified/log_N15_m4_cw1e3_g${g}.out" \
        $PY -u benchmarks/holstein_mobility/bench_coupled_mitric.py \
        --n-sites 15 --gamma-over-w0 "$g" --m 4 --rolloff 4 --max-deg 8 --comp-weight 1e-3 \
        --t-eq 12.0 --t-max 20.0 --dt 0.10 --arm-rank 8 --back-rank 16 --krylov-dim 14 \
        --out "benchmarks/holstein_mobility/results_unified/mitric_unified_N15_m4_cw1e3_g${g}.npz"
done

# 15. Re-run Chan Fig. 2 Fair 12-Way Benchmark with Internal Primal-Dual BT + Fixed Householder cut_covector + ordqz KYP!
run_step benchmarks/coupled_bath/results/log_chan_fig2_v2.out \
    $PY -u benchmarks/coupled_bath/bench_chan_fig2.py

# 16. Non-Gaussian Finite-D_E vs Optimal Gaussian Coupled Bath on Chan Fig. 2
run_step benchmarks/coupled_bath/results/log_nongaussian_chan.out \
    $PY -u benchmarks/coupled_bath/bench_nongaussian_vs_gaussian.py

wait
echo "ALL 16 ROOT-CAUSE SUITE TASKS COMPLETED"
