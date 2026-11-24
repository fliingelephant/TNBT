#!/bin/bash
#SBATCH --job-name=tnbt-fmo8-hig
#SBATCH --partition=emergency_cpu
#SBATCH --account=root
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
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

launch() {
    local tag="$1"
    shift
    srun --exact --exclusive --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=10G \
        "$PY" benchmarks/fmo7_2des/run.py "$@" --out "$OUT/${tag}.npz" \
        > "$OUT/${tag}.log" 2>&1 &
}

# === WAVE 1: 8-site Higgins WT Reduced 2DES (pols 0..7, Primal-Dual BT a=4, b=6, vmap-batched!) ===
for p in 0 1 2 3 4 5 6 7; do
    launch "l3_fmo8_pd_a4_p${p}" --mode l3_fmo8_77k --solver tnbt --metric full --dual-bt 1 --arm-rank 4 --back-rank 6 --dt 4.0 --sample-stride 2 --t2-list 0,48,100,200,400,600 --pol-idx "$p"
done
wait
echo "FMO8 WAVE 1 DONE"

# === WAVE 2: pols 8..9 + rank convergence pd_a6_p0 + 5 static-disorder draws (Higgins FWHM 125/75) ===
for p in 8 9; do
    launch "l3_fmo8_pd_a4_p${p}" --mode l3_fmo8_77k --solver tnbt --metric full --dual-bt 1 --arm-rank 4 --back-rank 6 --dt 4.0 --sample-stride 2 --t2-list 0,48,100,200,400,600 --pol-idx "$p"
done
launch "l3_fmo8_pd_a6_p0" --mode l3_fmo8_77k --solver tnbt --metric full --dual-bt 1 --arm-rank 6 --back-rank 8 --dt 4.0 --sample-stride 2 --t2-list 0,48,100,200,400,600 --pol-idx 0
for s in 0 1 2 3 4; do
    pol=$((s % 10))
    launch "$(printf 'l3_fmo8_dis_s%02d' $s)" --mode l3_fmo8_77k --solver tnbt --metric full --dual-bt 1 --arm-rank 4 --back-rank 6 --dt 4.0 --sample-stride 2 --t2-list 0,48,100,200,400,600 --pol-idx "$pol" --sigma-cm -1 --disorder-seed "$s"
done
wait
echo "FMO8 WAVE 2 DONE"

# === WAVE 3..6: 27 more static-disorder draws (seeds 5..31, 32 draws total for unwindowed FFT) ===
for base in 5 13 21; do
    for k in 0 1 2 3 4 5 6 7; do
        s=$((base + k))
        pol=$((s % 10))
        launch "$(printf 'l3_fmo8_dis_s%02d' $s)" --mode l3_fmo8_77k --solver tnbt --metric full --dual-bt 1 --arm-rank 4 --back-rank 6 --dt 4.0 --sample-stride 2 --t2-list 0,48,100,200,400,600 --pol-idx "$pol" --sigma-cm -1 --disorder-seed "$s"
    done
    wait
done
for s in 29 30 31; do
    pol=$((s % 10))
    launch "$(printf 'l3_fmo8_dis_s%02d' $s)" --mode l3_fmo8_77k --solver tnbt --metric full --dual-bt 1 --arm-rank 4 --back-rank 6 --dt 4.0 --sample-stride 2 --t2-list 0,48,100,200,400,600 --pol-idx "$pol" --sigma-cm -1 --disorder-seed "$s"
done
wait
echo "FMO8 ALL WAVES DONE"
