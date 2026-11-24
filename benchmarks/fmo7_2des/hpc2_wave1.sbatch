#!/bin/bash
#SBATCH --job-name=tnbt-2des-w1
#SBATCH --partition=emergency_cpu
#SBATCH --account=root
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=4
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
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=4"
export PYTHONPATH="/hpc2hdd/home/hzhou361/autoresearch/tnbt:/hpc2hdd/home/hzhou361/autoresearch/FMO"

PY="/hpc2hdd/home/hzhou361/autoresearch/FMO/.venv/bin/python"
OUT="benchmarks/fmo7_2des/results"
mkdir -p "$OUT"

launch() {
    local tag="$1"
    shift
    srun --exact --exclusive --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=7500M \
        "$PY" benchmarks/fmo7_2des/run.py "$@" --out "$OUT/${tag}.npz" \
        > "$OUT/${tag}.log" 2>&1 &
}

# === BATCH A (16 tasks): Layer 1a (Biexciton) + Layer 1b (Exact 1-to-1 FMO7) + Layer 1c (Lieberherr FMO7 Debye) ===
# Layer 1a: Exact HEOM (K=0 w/ & w/o term, K=2 quantum Matsubara) + TNBT Pareto (dt=5, stride=2 -> 10 fs grid)
launch l1a_heom_k0_term    --mode l1_biexciton --solver heom --heom-depth 15 --heom-mats 0 --heom-term 1 --dt 5.0 --sample-stride 2
launch l1a_heom_k0_noterm  --mode l1_biexciton --solver heom --heom-depth 15 --heom-mats 0 --heom-term 0 --dt 5.0 --sample-stride 2
launch l1a_heom_k2         --mode l1_biexciton --solver heom --heom-depth 8  --heom-mats 2 --heom-term 1 --dt 5.0 --sample-stride 2
launch l1a_tnbt_plain_a4   --mode l1_biexciton --solver tnbt --metric plain --arm-rank 4  --back-rank 8  --dt 5.0 --sample-stride 2
launch l1a_tnbt_plain_a8   --mode l1_biexciton --solver tnbt --metric plain --arm-rank 8  --back-rank 8  --dt 5.0 --sample-stride 2
launch l1a_tnbt_plain_a16  --mode l1_biexciton --solver tnbt --metric plain --arm-rank 16 --back-rank 16 --dt 5.0 --sample-stride 2
launch l1a_tnbt_full_a4    --mode l1_biexciton --solver tnbt --metric full  --arm-rank 4  --back-rank 8  --dt 5.0 --sample-stride 2
launch l1a_tnbt_full_a8    --mode l1_biexciton --solver tnbt --metric full  --arm-rank 8  --back-rank 8  --dt 5.0 --sample-stride 2
launch l1a_tnbt_full_a16   --mode l1_biexciton --solver tnbt --metric full  --arm-rank 16 --back-rank 16 --dt 5.0 --sample-stride 2

# Layer 1b: Exact 1-to-1 ZERO-fit-error 7-site FMO 1-mode thermal Brownian (HEOM L=3/4 vs TNBT!)
launch l1b_heom_L3_all     --mode l1_fmo7_1mode --solver heom --heom-depth 3 --dt 5.0 --sample-stride 2 --pol-idx -1
launch l1b_heom_L4_p0      --mode l1_fmo7_1mode --solver heom --heom-depth 4 --dt 5.0 --sample-stride 2 --pol-idx 0
launch l1b_tnbt_p0_b16     --mode l1_fmo7_1mode --solver tnbt --metric full --arm-rank 16 --back-rank 16 --dt 5.0 --sample-stride 2 --pol-idx 0
launch l1b_tnbt_all_b12    --mode l1_fmo7_1mode --solver tnbt --metric full --arm-rank 12 --back-rank 12 --dt 5.0 --sample-stride 2 --pol-idx -1

# Layer 1c: Lieberherr 2025 7-site FMO Debye HEOM (L=4/5, all 10 pols + pol 0)
launch l1c_heom_L4_term    --mode l1_fmo7_debye --solver heom --heom-depth 4 --heom-mats 0 --heom-term 1 --dt 5.0 --sample-stride 2 --pol-idx -1
launch l1c_heom_L5_term    --mode l1_fmo7_debye --solver heom --heom-depth 5 --heom-mats 0 --heom-term 1 --dt 5.0 --sample-stride 2 --pol-idx -1
launch l1c_heom_L5_p0      --mode l1_fmo7_debye --solver heom --heom-depth 5 --heom-mats 0 --heom-term 1 --dt 5.0 --sample-stride 2 --pol-idx 0
wait
echo "BATCH A DONE"

# === BATCH B (16 tasks): Layer 2 (2-site FMO Dimer @ 77 K, 31-Lorentzian bath!) + Layer 3 pilot ===
# All share exact 8 fs (t1, t3) grid (dt=4 stride=2, and dt=2 stride=4 for dt-convergence!)
launch l2_ref_a24_b16_D6   --mode l2_dimer_77k --solver tnbt --metric full  --arm-rank 24 --back-rank 16 --bundle-rank 24 --degree 6 --dt 4.0 --sample-stride 2 --pol-idx 0
launch l2_ref_a24_b16_D8   --mode l2_dimer_77k --solver tnbt --metric full  --arm-rank 24 --back-rank 16 --bundle-rank 24 --degree 8 --dt 4.0 --sample-stride 2 --pol-idx 0
launch l2_ref_a20_dt2      --mode l2_dimer_77k --solver tnbt --metric full  --arm-rank 20 --back-rank 16 --bundle-rank 20 --degree 6 --dt 2.0 --sample-stride 4 --pol-idx 0
launch l2_plain_a4         --mode l2_dimer_77k --solver tnbt --metric plain --arm-rank 4  --back-rank 8  --degree 6 --dt 4.0 --sample-stride 2 --pol-idx 0
launch l2_plain_a6         --mode l2_dimer_77k --solver tnbt --metric plain --arm-rank 6  --back-rank 8  --degree 6 --dt 4.0 --sample-stride 2 --pol-idx 0
launch l2_plain_a8         --mode l2_dimer_77k --solver tnbt --metric plain --arm-rank 8  --back-rank 8  --degree 6 --dt 4.0 --sample-stride 2 --pol-idx 0
launch l2_plain_a12        --mode l2_dimer_77k --solver tnbt --metric plain --arm-rank 12 --back-rank 12 --degree 6 --dt 4.0 --sample-stride 2 --pol-idx 0
launch l2_plain_a16        --mode l2_dimer_77k --solver tnbt --metric plain --arm-rank 16 --back-rank 16 --degree 6 --dt 4.0 --sample-stride 2 --pol-idx 0
launch l2_full_a4          --mode l2_dimer_77k --solver tnbt --metric full  --arm-rank 4  --back-rank 8  --degree 6 --dt 4.0 --sample-stride 2 --pol-idx 0
launch l2_full_a6          --mode l2_dimer_77k --solver tnbt --metric full  --arm-rank 6  --back-rank 8  --degree 6 --dt 4.0 --sample-stride 2 --pol-idx 0
launch l2_full_a8          --mode l2_dimer_77k --solver tnbt --metric full  --arm-rank 8  --back-rank 8  --degree 6 --dt 4.0 --sample-stride 2 --pol-idx 0
launch l2_full_a12         --mode l2_dimer_77k --solver tnbt --metric full  --arm-rank 12 --back-rank 12 --degree 6 --dt 4.0 --sample-stride 2 --pol-idx 0
launch l2_full_a16         --mode l2_dimer_77k --solver tnbt --metric full  --arm-rank 16 --back-rank 16 --degree 6 --dt 4.0 --sample-stride 2 --pol-idx 0

# Layer 3 pilot: Full 7-site FMO @ 77 K, 31-Lorentzian bath, single pol 0 (plain vs full BT + timing!)
launch l3_pilot_plain_a8   --mode l3_fmo7_77k --solver tnbt --metric plain --arm-rank 8  --back-rank 8  --degree 6 --dt 4.0 --sample-stride 2 --pol-idx 0
launch l3_pilot_full_a8    --mode l3_fmo7_77k --solver tnbt --metric full  --arm-rank 8  --back-rank 8  --degree 6 --dt 4.0 --sample-stride 2 --pol-idx 0
launch l3_pilot_full_a12   --mode l3_fmo7_77k --solver tnbt --metric full  --arm-rank 12 --back-rank 12 --degree 6 --dt 4.0 --sample-stride 2 --pol-idx 0
wait
echo "BATCH B DONE"
