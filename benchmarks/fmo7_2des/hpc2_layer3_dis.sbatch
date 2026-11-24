#!/bin/bash
#SBATCH --job-name=tnbt-l3-dis
#SBATCH --partition=emergency_cpu
#SBATCH --account=root
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=08:00:00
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
OUT="benchmarks/fmo7_2des/results"
mkdir -p "$OUT"
T2="0,50,100,200,400,600"

launch() {
    local tag="$1"
    shift
    srun --exact --exclusive --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=15G \
        "$PY" benchmarks/fmo7_2des/run.py "$@" --out "$OUT/${tag}.npz" \
        > "$OUT/${tag}.log" 2>&1 &
}

# Stratified (static disorder, dodecahedron polarization) Monte Carlo ensemble (seeds 3..26 -> total 27 + 3 = 30!)
for wave in 0 1 2; do
    for j in 0 1 2 3 4 5 6 7; do
        s=$((3 + 8 * wave + j))
        p=$((s % 10))
        tag=$(printf "l3_dis_s%02d" "$s")
        launch "$tag" --mode l3_fmo7_77k --solver tnbt --metric full --arm-rank 8 --back-rank 8 --degree 6 --dt 4.0 --sample-stride 2 --t2-list "$T2" --pol-idx "$p" --sigma-cm -1 --disorder-seed "$s"
    done
    wait
    echo "L3 DIS WAVE $wave DONE"
done
