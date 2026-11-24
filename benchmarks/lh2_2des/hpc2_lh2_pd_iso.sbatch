#!/bin/bash
#SBATCH --job-name=tnbt-lh2-iso4
#SBATCH --partition=emergency_cpu
#SBATCH --account=root
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=06:00:00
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

# === WAVE 1 (8 tasks, ~1.7h): Complete 293 K 10-pol isotropic Primal-Dual BT a=4 (p1..p8; p0 from 14048334) ===
for p in 1 2 3 4 5 6 7 8; do
    launch "lh2_293k_pd_a4_p${p}" --mode 2des --temp-k 293 --t1 120 --t3 120 --t2-list "$T2" --dt 4 --sample-stride 2 --pol-idx "$p" --arm-rank 4 --back-rank 6 --metric full --dual-bt 1
done
wait
echo "LH2 ISO4 WAVE 1 (293K p1..p8) DONE"

# === WAVE 2 (8 tasks, ~1.7h): 293 K p9 + 80 K Primal-Dual BT a=4 (p1..p7; p0 from 14048334) ===
launch lh2_293k_pd_a4_p9 --mode 2des --temp-k 293 --t1 120 --t3 120 --t2-list "$T2" --dt 4 --sample-stride 2 --pol-idx 9 --arm-rank 4 --back-rank 6 --metric full --dual-bt 1
for p in 1 2 3 4 5 6 7; do
    launch "lh2_80k_pd_a4_p${p}" --mode 2des --temp-k 80 --t1 144 --t3 144 --t2-list "$T2" --dt 4 --sample-stride 2 --pol-idx "$p" --arm-rank 4 --back-rank 6 --metric full --dual-bt 1
done
wait
echo "LH2 ISO4 WAVE 2 (293K 10/10 + 80K p1..p7) DONE"

# === WAVE 3 (8 tasks, ~1.7h): 80 K p8..p9 + Static Disorder Draws (80 K vs 293 K, 3 draws each) ===
launch lh2_80k_pd_a4_p8 --mode 2des --temp-k 80 --t1 144 --t3 144 --t2-list "$T2" --dt 4 --sample-stride 2 --pol-idx 8 --arm-rank 4 --back-rank 6 --metric full --dual-bt 1
launch lh2_80k_pd_a4_p9 --mode 2des --temp-k 80 --t1 144 --t3 144 --t2-list "$T2" --dt 4 --sample-stride 2 --pol-idx 9 --arm-rank 4 --back-rank 6 --metric full --dual-bt 1
for s in 0 1 2; do
    launch "lh2_80k_pd_dis_s0${s}"  --mode 2des --temp-k 80  --t1 144 --t3 144 --t2-list "$T2" --dt 4 --sample-stride 2 --pol-idx "$s" --arm-rank 4 --back-rank 6 --metric full --dual-bt 1 --sigma-b850 160 --sigma-b800 60 --disorder-seed "$s"
    launch "lh2_293k_pd_dis_s0${s}" --mode 2des --temp-k 293 --t1 120 --t3 120 --t2-list "$T2" --dt 4 --sample-stride 2 --pol-idx "$s" --arm-rank 4 --back-rank 6 --metric full --dual-bt 1 --sigma-b850 160 --sigma-b800 60 --disorder-seed "$s"
done
wait
echo "LH2 ISO4 WAVE 3 (80K 10/10 + DISORDER) DONE"
