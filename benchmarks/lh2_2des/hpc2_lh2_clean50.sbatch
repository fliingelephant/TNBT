#!/bin/bash
#SBATCH --job-name=tnbt-lh2-50m
#SBATCH --partition=emergency_cpu
#SBATCH --account=root
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --chdir=/hpc2hdd/home/hzhou361/autoresearch/tnbt
#SBATCH --output=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/lh2_2des/results_50mode/slurm_%j.out
#SBATCH --error=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/lh2_2des/results_50mode/slurm_%j.err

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
OUT="benchmarks/lh2_2des/results_50mode"
mkdir -p "$OUT"

launch() {
    local tag="$1"; shift
    srun --exact --exclusive --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=11G \
        "$PY" benchmarks/lh2_2des/run.py --top-vib 50 --vib-gamma 0.0 --dt 4.0 --sample-stride 2 \
        "$@" --out "$OUT/${tag}.npz" > "$OUT/${tag}.log" 2>&1 &
}

# === WAVE 1: Clean 50-mode undamped 27-site LH2 @ 293 K (zero-tuned Strumpfer-Schulten H, t1=t3=160 fs) ===
# Pareto on p0: plain a=6, asym a=8, pd a=4, pd a=6 + pols 1..4 of pd a=4
launch "lh2_293k_50m_plain_a6_p0" --temp-k 293 --t1 160 --t3 160 --pol-idx 0 --metric plain --no-backbone-bt --dual-bt 0 --arm-rank 6 --back-rank 8
launch "lh2_293k_50m_asym_a8_p0"  --temp-k 293 --t1 160 --t3 160 --pol-idx 0 --metric full  --dual-bt 0 --arm-rank 8 --back-rank 8
launch "lh2_293k_50m_pd_a6_p0"    --temp-k 293 --t1 160 --t3 160 --pol-idx 0 --metric full  --dual-bt 1 --arm-rank 6 --back-rank 8
for p in 0 1 2 3 4; do
    launch "lh2_293k_50m_pd_a4_p${p}" --temp-k 293 --t1 160 --t3 160 --pol-idx "$p" --metric full --dual-bt 1 --arm-rank 4 --back-rank 6
done
wait
echo "LH2 50-MODE WAVE 1 DONE"

# === WAVE 2: Finish 10/10 isotropic 293 K (pols 5..9) + linear abs 293K & 80K + 1 disorder draw ===
for p in 5 6 7 8 9; do
    launch "lh2_293k_50m_pd_a4_p${p}" --temp-k 293 --t1 160 --t3 160 --pol-idx "$p" --metric full --dual-bt 1 --arm-rank 4 --back-rank 6
done
launch "lh2_293k_50m_linabs" --mode linear --temp-k 293 --t1 400 --metric full --arm-rank 8 --back-rank 12
launch "lh2_80k_50m_linabs"  --mode linear --temp-k 80  --t1 400 --metric full --arm-rank 8 --back-rank 12
launch "lh2_293k_50m_dis_s00" --temp-k 293 --t1 160 --t3 160 --pol-idx 0 --metric full --dual-bt 1 --arm-rank 4 --back-rank 6 --sigma-b850 135 --sigma-b800 80 --disorder-seed 0
wait
echo "LH2 50-MODE WAVE 2 DONE"

# === WAVE 3..4: 16 static-disorder draws @ 293 K (sigma_B850=135, sigma_B800=80, zero artificial window!) ===
for base in 1 9; do
    for k in 0 1 2 3 4 5 6 7; do
        s=$((base + k))
        pol=$((s % 10))
        launch "$(printf 'lh2_293k_50m_dis_s%02d' $s)" --temp-k 293 --t1 160 --t3 160 --pol-idx "$pol" --metric full --dual-bt 1 --arm-rank 4 --back-rank 6 --sigma-b850 135 --sigma-b800 80 --disorder-seed "$s"
    done
    wait
done
echo "LH2 50-MODE ALL WAVES DONE"
