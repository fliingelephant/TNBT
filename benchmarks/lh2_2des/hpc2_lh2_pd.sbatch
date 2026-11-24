#!/bin/bash
#SBATCH --job-name=tnbt-lh2-pd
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

# === WAVE 1 (8 tasks): 27-site LH2 Primal-Dual BT Pareto (293 K & 80 K a=4,6,8) + 80 K iso start ===
launch lh2_293k_p0_pd_a4      --mode 2des --temp-k 293 --t1 120 --t3 120 --t2-list "$T2" --dt 4 --sample-stride 2 --pol-idx 0 --arm-rank 4 --back-rank 6  --metric full --dual-bt 1
launch lh2_293k_pd_iso_a6_p0  --mode 2des --temp-k 293 --t1 120 --t3 120 --t2-list "$T2" --dt 4 --sample-stride 2 --pol-idx 0 --arm-rank 6 --back-rank 8  --metric full --dual-bt 1
launch lh2_293k_p0_pd_a8      --mode 2des --temp-k 293 --t1 120 --t3 120 --t2-list "$T2" --dt 4 --sample-stride 2 --pol-idx 0 --arm-rank 8 --back-rank 10 --metric full --dual-bt 1
launch lh2_80k_p0_pd_a4       --mode 2des --temp-k 80  --t1 144 --t3 144 --t2-list "$T2" --dt 4 --sample-stride 2 --pol-idx 0 --arm-rank 4 --back-rank 6  --metric full --dual-bt 1
launch lh2_80k_pd_iso_a6_p0   --mode 2des --temp-k 80  --t1 144 --t3 144 --t2-list "$T2" --dt 4 --sample-stride 2 --pol-idx 0 --arm-rank 6 --back-rank 8  --metric full --dual-bt 1
launch lh2_80k_p0_pd_a8       --mode 2des --temp-k 80  --t1 144 --t3 144 --t2-list "$T2" --dt 4 --sample-stride 2 --pol-idx 0 --arm-rank 8 --back-rank 10 --metric full --dual-bt 1
launch lh2_80k_pd_iso_a6_p1   --mode 2des --temp-k 80  --t1 144 --t3 144 --t2-list "$T2" --dt 4 --sample-stride 2 --pol-idx 1 --arm-rank 6 --back-rank 8  --metric full --dual-bt 1
launch lh2_80k_pd_iso_a6_p2   --mode 2des --temp-k 80  --t1 144 --t3 144 --t2-list "$T2" --dt 4 --sample-stride 2 --pol-idx 2 --arm-rank 6 --back-rank 8  --metric full --dual-bt 1
wait
echo "LH2 PD WAVE 1 DONE"

# === WAVE 2 (8 tasks): Finish 80 K Primal-Dual 10-pol isotropic (p3..p9) + 293 K p1 ===
for p in 3 4 5 6 7 8 9; do
    launch "lh2_80k_pd_iso_a6_p${p}" --mode 2des --temp-k 80 --t1 144 --t3 144 --t2-list "$T2" --dt 4 --sample-stride 2 --pol-idx "$p" --arm-rank 6 --back-rank 8 --metric full --dual-bt 1
done
launch lh2_293k_pd_iso_a6_p1 --mode 2des --temp-k 293 --t1 120 --t3 120 --t2-list "$T2" --dt 4 --sample-stride 2 --pol-idx 1 --arm-rank 6 --back-rank 8 --metric full --dual-bt 1
wait
echo "LH2 PD WAVE 2 (80K ISO 10/10) DONE"

# === WAVE 3 (8 tasks): Finish 293 K Primal-Dual 10-pol isotropic (p2..p9) ===
for p in 2 3 4 5 6 7 8 9; do
    launch "lh2_293k_pd_iso_a6_p${p}" --mode 2des --temp-k 293 --t1 120 --t3 120 --t2-list "$T2" --dt 4 --sample-stride 2 --pol-idx "$p" --arm-rank 6 --back-rank 8 --metric full --dual-bt 1
done
wait
echo "LH2 PD WAVE 3 (293K ISO 10/10) DONE"

# === WAVE 4 (8 tasks): Primal-Dual Static Disorder Draws (80 K vs 293 K, a=4 fast & exact!) ===
for s in 0 1 2 3; do
    launch "lh2_80k_pd_dis_s0${s}"  --mode 2des --temp-k 80  --t1 144 --t3 144 --t2-list "$T2" --dt 4 --sample-stride 2 --pol-idx "$s" --arm-rank 4 --back-rank 6 --metric full --dual-bt 1 --sigma-b850 160 --sigma-b800 60 --disorder-seed "$s"
    launch "lh2_293k_pd_dis_s0${s}" --mode 2des --temp-k 293 --t1 120 --t3 120 --t2-list "$T2" --dt 4 --sample-stride 2 --pol-idx "$s" --arm-rank 4 --back-rank 6 --metric full --dual-bt 1 --sigma-b850 160 --sigma-b800 60 --disorder-seed "$s"
done
wait
echo "LH2 PD WAVE 4 DONE"
