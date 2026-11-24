#!/bin/bash
#SBATCH --job-name=tnbt-lh2-50d2
#SBATCH --partition=emergency_cpu
#SBATCH --account=root
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --chdir=/hpc2hdd/home/hzhou361/autoresearch/tnbt
#SBATCH --output=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/lh2_2des/results_50mode/slurm_dis2_%j.out
#SBATCH --error=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/lh2_2des/results_50mode/slurm_dis2_%j.err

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

for s in 8 9 10 11 12 13 14 15; do
    pol=$((s % 10))
    tag=$(printf 'lh2_293k_50m_dis_s%02d' "$s")
    srun --exact --exclusive --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=11G \
        "$PY" benchmarks/lh2_2des/run.py --top-vib 50 --vib-gamma 0.0 --dt 4.0 --sample-stride 2 \
        --temp-k 293 --t1 160 --t3 160 --pol-idx "$pol" --metric full --dual-bt 1 --arm-rank 4 --back-rank 6 \
        --sigma-b850 135 --sigma-b800 80 --disorder-seed "$s" \
        --out "$OUT/${tag}.npz" > "$OUT/${tag}.log" 2>&1 &
done
wait
echo "LH2 50M 293K DISORDER s08..s15 DONE"
