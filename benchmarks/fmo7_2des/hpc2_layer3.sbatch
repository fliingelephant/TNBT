#!/bin/bash
#SBATCH --job-name=tnbt-l3-iso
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

# Wave 1 (8 tasks): Disorder-free full 7-site 31-Lorentzian 77 K FMO, pol 0..7 (full-tree BT a=8, b=8)
for p in 0 1 2 3 4 5 6 7; do
    launch "l3_iso_full_a8_p${p}" --mode l3_fmo7_77k --solver tnbt --metric full --arm-rank 8 --back-rank 8 --degree 6 --dt 4.0 --sample-stride 2 --t2-list "$T2" --pol-idx "$p"
done
wait
echo "L3 ISO WAVE 1 DONE"

# Wave 2 (8 tasks): pol 8..9 + self-convergence on pol 0 (plain a8, full a12, full a8 dt=2) + 3 disorder draws
launch l3_iso_full_a8_p8   --mode l3_fmo7_77k --solver tnbt --metric full  --arm-rank 8  --back-rank 8  --degree 6 --dt 4.0 --sample-stride 2 --t2-list "$T2" --pol-idx 8
launch l3_iso_full_a8_p9   --mode l3_fmo7_77k --solver tnbt --metric full  --arm-rank 8  --back-rank 8  --degree 6 --dt 4.0 --sample-stride 2 --t2-list "$T2" --pol-idx 9
launch l3_conv_plain_a8_p0 --mode l3_fmo7_77k --solver tnbt --metric plain --arm-rank 8  --back-rank 8  --degree 6 --dt 4.0 --sample-stride 2 --t2-list "$T2" --pol-idx 0
launch l3_conv_full_a12_p0 --mode l3_fmo7_77k --solver tnbt --metric full  --arm-rank 12 --back-rank 12 --degree 6 --dt 4.0 --sample-stride 2 --t2-list "$T2" --pol-idx 0
launch l3_conv_full_dt2_p0 --mode l3_fmo7_77k --solver tnbt --metric full  --arm-rank 8  --back-rank 8  --degree 6 --dt 2.0 --sample-stride 4 --t2-list "$T2" --pol-idx 0
launch l3_dis_s00          --mode l3_fmo7_77k --solver tnbt --metric full  --arm-rank 8  --back-rank 8  --degree 6 --dt 4.0 --sample-stride 2 --t2-list "$T2" --pol-idx 0 --sigma-cm -1 --disorder-seed 0
launch l3_dis_s01          --mode l3_fmo7_77k --solver tnbt --metric full  --arm-rank 8  --back-rank 8  --degree 6 --dt 4.0 --sample-stride 2 --t2-list "$T2" --pol-idx 1 --sigma-cm -1 --disorder-seed 1
launch l3_dis_s02          --mode l3_fmo7_77k --solver tnbt --metric full  --arm-rank 8  --back-rank 8  --degree 6 --dt 4.0 --sample-stride 2 --t2-list "$T2" --pol-idx 2 --sigma-cm -1 --disorder-seed 2
wait
echo "L3 ISO WAVE 2 DONE"
