#!/bin/bash
#SBATCH --job-name=tnbt-conv-lh2
#SBATCH --partition=emergency_cpu
#SBATCH --account=root
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --chdir=/hpc2hdd/home/hzhou361/autoresearch/tnbt
#SBATCH --output=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/lh2_2des/results_50mode/slurm_conv_%j.out
#SBATCH --error=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/lh2_2des/results_50mode/slurm_conv_%j.err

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
        "$PY" benchmarks/lh2_2des/run.py --top-vib 50 --vib-gamma 0.0 --pol-idx 0 \
        --metric full --dual-bt 1 "$@" --out "$OUT/${tag}.npz" > "$OUT/${tag}.log" 2>&1 &
}

# === 8 parallel convergence anchors for clean 50-mode undamped LH2 (293 K & 80 K): a=8, dt=2, D=8, long t1/t3 ===
launch "lh2_293k_50m_pd_a8_p0"      --temp-k 293 --t1 160 --t3 160 --dt 4.0 --sample-stride 2 --arm-rank 8 --back-rank 10
launch "lh2_293k_50m_pd_a4_dt2_p0"  --temp-k 293 --t1 160 --t3 160 --dt 2.0 --sample-stride 4 --arm-rank 4 --back-rank 6
launch "lh2_293k_50m_pd_a4_D8_p0"   --temp-k 293 --t1 160 --t3 160 --dt 4.0 --sample-stride 2 --arm-rank 4 --back-rank 6 --degree 8
launch "lh2_293k_50m_pd_a4_t240_p0" --temp-k 293 --t1 240 --t3 240 --dt 4.0 --sample-stride 2 --arm-rank 4 --back-rank 6
launch "lh2_80k_50m_pd_a8_p0"       --temp-k 80  --t1 240 --t3 240 --dt 4.0 --sample-stride 2 --arm-rank 8 --back-rank 10
launch "lh2_80k_50m_pd_a4_dt2_p0"   --temp-k 80  --t1 240 --t3 240 --dt 2.0 --sample-stride 4 --arm-rank 4 --back-rank 6
launch "lh2_80k_50m_pd_a4_D8_p0"    --temp-k 80  --t1 240 --t3 240 --dt 4.0 --sample-stride 2 --arm-rank 4 --back-rank 6 --degree 8
launch "lh2_80k_50m_pd_a4_t320_p0"  --temp-k 80  --t1 320 --t3 320 --dt 4.0 --sample-stride 2 --arm-rank 4 --back-rank 6
wait
echo "CONV LH2 50-MODE ALL DONE"
