#!/bin/bash
#SBATCH --job-name=tnbt-fmo8-verb
#SBATCH --partition=emergency_cpu
#SBATCH --account=root
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --chdir=/hpc2hdd/home/hzhou361/autoresearch/tnbt
#SBATCH --output=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/fmo7_2des/results_higgins_verbatim/slurm_%j.out
#SBATCH --error=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/fmo7_2des/results_higgins_verbatim/slurm_%j.err

set -euo pipefail
export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=True
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=8"
export PYTHONPATH="/hpc2hdd/home/hzhou361/autoresearch/tnbt:/hpc2hdd/home/hzhou361/autoresearch/FMO"

PY="/hpc2hdd/home/hzhou361/autoresearch/FMO/.venv/bin/python"
OUT="benchmarks/fmo7_2des/results_higgins_verbatim"
mkdir -p "$OUT"
T2="0,48,100,200,400,600"

run_step() {
    local tag="$1"; shift
    srun --exact --exclusive --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=18G \
        "$PY" benchmarks/fmo7_2des/run.py --mode l3_fmo8_higgins_verbatim \
        --t1-max 320 --t3-max 320 --t2-list "$T2" --dt 4.0 --sample-stride 2 \
        --t1-batch-size 16 --out "$OUT/${tag}.npz" "$@" \
        > "$OUT/${tag}.log" 2>&1 &
}

# === WAVE 1: 8 polarizations disorder-free (verbatim Higgins H + verbatim site-dependent log-normal+260cm^-1 bath) ===
for p in 0 1 2 3 4 5 6 7; do
    run_step "hig_iso_pd_a4_p${p}" --pol-idx "$p" --metric full --dual-bt 1 --arm-rank 4 --back-rank 6 --bundle-rank 16
done
wait
echo "HIGGINS VERBATIM WAVE 1 DONE"

# === WAVE 2: p8, p9 + convergence (pd_a6, pd_a8_b10, D=8) + first 3 disorder draws ===
run_step "hig_iso_pd_a4_p8"    --pol-idx 8 --metric full --dual-bt 1 --arm-rank 4 --back-rank 6  --bundle-rank 16
run_step "hig_iso_pd_a4_p9"    --pol-idx 9 --metric full --dual-bt 1 --arm-rank 4 --back-rank 6  --bundle-rank 16
run_step "hig_iso_pd_a6_p0"    --pol-idx 0 --metric full --dual-bt 1 --arm-rank 6 --back-rank 8  --bundle-rank 16
run_step "hig_iso_pd_a6_b10_p0" --pol-idx 0 --metric full --dual-bt 1 --arm-rank 6 --back-rank 10 --bundle-rank 16
run_step "hig_iso_pd_a4_D8_p0" --pol-idx 0 --metric full --dual-bt 1 --arm-rank 4 --back-rank 6  --bundle-rank 16 --degree 8
for s in 0 1 2; do
    p=$((s % 10))
    run_step "$(printf 'hig_dis_s%02d' $s)" --pol-idx "$p" --sigma-cm -1 --disorder-seed "$s" --metric full --dual-bt 1 --arm-rank 4 --back-rank 6 --bundle-rank 16
done
wait
echo "HIGGINS VERBATIM WAVE 2 DONE"

# === WAVE 3..5: 24 more disorder draws (total 27 -> 35 draws) rotating across all 10 dodecahedron pols! ===
for batch_start in 3 11 19 27; do
    for offset in 0 1 2 3 4 5 6 7; do
        s=$((batch_start + offset))
        p=$((s % 10))
        run_step "$(printf 'hig_dis_s%02d' $s)" --pol-idx "$p" --sigma-cm -1 --disorder-seed "$s" --metric full --dual-bt 1 --arm-rank 4 --back-rank 6 --bundle-rank 16
    done
    wait
    echo "HIGGINS VERBATIM DISORDER BATCH ${batch_start} DONE"
done
echo "HIGGINS VERBATIM ALL DONE"
