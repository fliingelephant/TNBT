#!/bin/bash
#SBATCH --job-name=tnbt-lh2-2des
#SBATCH --partition=emergency_cpu
#SBATCH --account=root
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --chdir=/hpc2hdd/home/hzhou361/autoresearch/tnbt
#SBATCH --output=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/lh2_2des/results/slurm_%j.out
#SBATCH --error=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/lh2_2des/results/slurm_%j.err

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
OUT="benchmarks/lh2_2des/results"
mkdir -p "$OUT"
T2="0,100,200,500,1000"

launch() {
    local tag="$1"
    shift
    srun --exact --exclusive --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=15G \
        "$PY" benchmarks/lh2_2des/run.py "$@" --out "$OUT/${tag}.npz" \
        > "$OUT/${tag}.log" 2>&1 &
}

# === WAVE 1 (8 tasks): 27-site Rps. acidophila LH2 (351 biexcitons!) Linear + 293 K & 80 K 2DES Pilot ===
launch lh2_lin_293k              --mode linear --temp-k 293 --t1 200 --dt 4 --arm-rank 8 --back-rank 12 --metric full
launch lh2_lin_80k               --mode linear --temp-k 80  --t1 240 --dt 4 --arm-rank 8 --back-rank 12 --metric full
launch lh2_293k_p0_plain_a6      --mode 2des   --temp-k 293 --t1 120 --t3 120 --t2-list "$T2" --dt 4 --sample-stride 2 --pol-idx 0 --arm-rank 6 --back-rank 8  --metric plain
launch lh2_293k_iso_full_a6_p0   --mode 2des   --temp-k 293 --t1 120 --t3 120 --t2-list "$T2" --dt 4 --sample-stride 2 --pol-idx 0 --arm-rank 6 --back-rank 8  --metric full
launch lh2_293k_p0_full_a8       --mode 2des   --temp-k 293 --t1 120 --t3 120 --t2-list "$T2" --dt 4 --sample-stride 2 --pol-idx 0 --arm-rank 8 --back-rank 10 --metric full
launch lh2_80k_p0_plain_a6       --mode 2des   --temp-k 80  --t1 144 --t3 144 --t2-list "$T2" --dt 4 --sample-stride 2 --pol-idx 0 --arm-rank 6 --back-rank 8  --metric plain
launch lh2_80k_iso_full_a6_p0    --mode 2des   --temp-k 80  --t1 144 --t3 144 --t2-list "$T2" --dt 4 --sample-stride 2 --pol-idx 0 --arm-rank 6 --back-rank 8  --metric full
launch lh2_80k_p0_full_a8        --mode 2des   --temp-k 80  --t1 144 --t3 144 --t2-list "$T2" --dt 4 --sample-stride 2 --pol-idx 0 --arm-rank 8 --back-rank 10 --metric full
wait
echo "LH2 WAVE 1 PILOT DONE"

# === WAVE 2 (8 tasks): Remaining 293 K polarizations p1..p8 (completing exact 10-pol isotropic AP average!) ===
for p in 1 2 3 4 5 6 7 8; do
    launch "lh2_293k_iso_full_a6_p${p}" --mode 2des --temp-k 293 --t1 120 --t3 120 --t2-list "$T2" --dt 4 --sample-stride 2 --pol-idx "$p" --arm-rank 6 --back-rank 8 --metric full
done
wait
echo "LH2 WAVE 2 (293K ISO) DONE"

# === WAVE 3 (8 tasks): 293 K p9 + 80 K p1..p7 ===
launch lh2_293k_iso_full_a6_p9 --mode 2des --temp-k 293 --t1 120 --t3 120 --t2-list "$T2" --dt 4 --sample-stride 2 --pol-idx 9 --arm-rank 6 --back-rank 8 --metric full
for p in 1 2 3 4 5 6 7; do
    launch "lh2_80k_iso_full_a6_p${p}" --mode 2des --temp-k 80 --t1 144 --t3 144 --t2-list "$T2" --dt 4 --sample-stride 2 --pol-idx "$p" --arm-rank 6 --back-rank 8 --metric full
done
wait
echo "LH2 WAVE 3 (80K ISO p1..p7) DONE"

# === WAVE 4 (8 tasks): 80 K p8..p9 + Static Disorder Draws (80 K trapping vs 293 K delocalization!) ===
launch lh2_80k_iso_full_a6_p8 --mode 2des --temp-k 80 --t1 144 --t3 144 --t2-list "$T2" --dt 4 --sample-stride 2 --pol-idx 8 --arm-rank 6 --back-rank 8 --metric full
launch lh2_80k_iso_full_a6_p9 --mode 2des --temp-k 80 --t1 144 --t3 144 --t2-list "$T2" --dt 4 --sample-stride 2 --pol-idx 9 --arm-rank 6 --back-rank 8 --metric full
for s in 0 1 2; do
    launch "lh2_80k_dis_s0${s}"  --mode 2des --temp-k 80  --t1 144 --t3 144 --t2-list "$T2" --dt 4 --sample-stride 2 --pol-idx "$s" --arm-rank 6 --back-rank 8 --metric full --sigma-b850 160 --sigma-b800 60 --disorder-seed "$s"
    launch "lh2_293k_dis_s0${s}" --mode 2des --temp-k 293 --t1 120 --t3 120 --t2-list "$T2" --dt 4 --sample-stride 2 --pol-idx "$s" --arm-rank 6 --back-rank 8 --metric full --sigma-b850 160 --sigma-b800 60 --disorder-seed "$s"
done
wait
echo "LH2 WAVE 4 DONE"
