#!/bin/bash
#SBATCH --job-name=tnbt-pd-fair
#SBATCH --partition=emergency_cpu
#SBATCH --account=root
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --chdir=/hpc2hdd/home/hzhou361/autoresearch/tnbt
#SBATCH --output=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/fmo7_2des/results/slurm_%j.out
#SBATCH --error=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/fmo7_2des/results/slurm_%j.err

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
OUT_FMO="benchmarks/fmo7_2des/results"
OUT_HOL="benchmarks/holstein_mobility/results"
mkdir -p "$OUT_FMO" "$OUT_HOL"

launch_fmo() {
    local tag="$1"
    shift
    srun --exact --exclusive --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=15G \
        "$PY" benchmarks/fmo7_2des/run.py "$@" --out "$OUT_FMO/${tag}.npz" \
        > "$OUT_FMO/${tag}.log" 2>&1 &
}

launch_hol() {
    local tag="$1"
    shift
    srun --exact --exclusive --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=15G \
        "$PY" benchmarks/holstein_mobility/run.py "$@" --out "$OUT_HOL/${tag}.npz" \
        > "$OUT_HOL/${tag}.log" 2>&1 &
}

# === WAVE 1 (8 tasks): Symmetric Primal-Dual BT (P <-> Q) across FMO7 Layers 1c, 2, 3 ===
launch_fmo l2_pd_a4          --mode l2_dimer_77k  --solver tnbt --metric full --dual-bt 1 --arm-rank 4  --back-rank 6  --dt 4.0 --sample-stride 2 --pol-idx 0
launch_fmo l2_pd_a6          --mode l2_dimer_77k  --solver tnbt --metric full --dual-bt 1 --arm-rank 6  --back-rank 8  --dt 4.0 --sample-stride 2 --pol-idx 0
launch_fmo l2_pd_a8          --mode l2_dimer_77k  --solver tnbt --metric full --dual-bt 1 --arm-rank 8  --back-rank 10 --dt 4.0 --sample-stride 2 --pol-idx 0
launch_fmo l2_pd_a12         --mode l2_dimer_77k  --solver tnbt --metric full --dual-bt 1 --arm-rank 12 --back-rank 12 --dt 4.0 --sample-stride 2 --pol-idx 0
launch_fmo l1c_tnbt_pd_a4_p0 --mode l1_fmo7_debye --solver tnbt --metric full --dual-bt 1 --arm-rank 4  --back-rank 6  --dt 5.0 --sample-stride 2 --pol-idx 0
launch_fmo l1c_tnbt_pd_a6_p0 --mode l1_fmo7_debye --solver tnbt --metric full --dual-bt 1 --arm-rank 6  --back-rank 8  --dt 5.0 --sample-stride 2 --pol-idx 0
launch_fmo l1c_tnbt_pd_a8_p0 --mode l1_fmo7_debye --solver tnbt --metric full --dual-bt 1 --arm-rank 8  --back-rank 8  --dt 5.0 --sample-stride 2 --pol-idx 0
launch_fmo l3_pilot_pd_a8    --mode l3_fmo7_77k   --solver tnbt --metric full --dual-bt 1 --arm-rank 8  --back-rank 8  --dt 4.0 --sample-stride 2 --pol-idx 0
wait
echo "PRIMAL-DUAL WAVE 1 DONE"

# === WAVE 2 (8 tasks): Fair Single-Mode Whitened ('local') Holstein Baselines + Tight Rank Ref ===
launch_hol q_w1_lh05_g025_local_a4  --n-sites 15 --w0 1.0 --lam-h 0.5 --gamma-over-w0 0.25 --temp 1.0 --t-eq 8.0 --t-max 16.0 --dt 0.1 --degree 6 --alpha-cap 1.3 --arm-rank 4  --back-rank 8  --metric local
launch_hol q_w1_lh05_g025_local_a8  --n-sites 15 --w0 1.0 --lam-h 0.5 --gamma-over-w0 0.25 --temp 1.0 --t-eq 8.0 --t-max 16.0 --dt 0.1 --degree 6 --alpha-cap 1.3 --arm-rank 8  --back-rank 12 --metric local
launch_hol q_w1_lh05_g025_local_a12 --n-sites 15 --w0 1.0 --lam-h 0.5 --gamma-over-w0 0.25 --temp 1.0 --t-eq 8.0 --t-max 16.0 --dt 0.1 --degree 6 --alpha-cap 1.3 --arm-rank 12 --back-rank 16 --metric local
launch_hol q_w1_lh05_g025_full_a16  --n-sites 15 --w0 1.0 --lam-h 0.5 --gamma-over-w0 0.25 --temp 1.0 --t-eq 8.0 --t-max 16.0 --dt 0.1 --degree 6 --alpha-cap 1.3 --arm-rank 16 --back-rank 16 --metric full
launch_hol q_w1_lh10_g050_local_a6  --n-sites 15 --w0 1.0 --lam-h 1.0 --gamma-over-w0 0.50 --temp 1.0 --t-eq 8.0 --t-max 14.0 --dt 0.1 --degree 6 --alpha-cap 1.3 --arm-rank 6  --back-rank 10 --metric local
launch_hol q_w1_lh10_g050_local_a10 --n-sites 15 --w0 1.0 --lam-h 1.0 --gamma-over-w0 0.50 --temp 1.0 --t-eq 8.0 --t-max 14.0 --dt 0.1 --degree 6 --alpha-cap 1.3 --arm-rank 10 --back-rank 14 --metric local
launch_hol q_w1_lh10_T05_g050_local --n-sites 15 --w0 1.0 --lam-h 1.0 --gamma-over-w0 0.50 --temp 0.5 --t-eq 8.0 --t-max 14.0 --dt 0.1 --degree 6 --alpha-cap 1.3 --arm-rank 8  --back-rank 12 --metric local
launch_hol m26_g050_local_a8        --n-sites 15 --w0 0.3333333333333333 --lam-h 0.5 --gamma-over-w0 0.50 --temp 1.0 --match-var --t-eq 8.0 --t-max 16.0 --dt 0.1 --degree 8 --alpha-cap 1.6 --arm-rank 8 --back-rank 12 --metric local
wait
echo "FAIR HOLSTEIN WAVE 2 DONE"
