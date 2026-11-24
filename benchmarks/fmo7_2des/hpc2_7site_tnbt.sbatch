#!/bin/bash
#SBATCH --job-name=tnbt-7s-2des
#SBATCH --partition=emergency_cpu
#SBATCH --account=root
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=06:00:00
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
    srun --exact --exclusive --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=15G \
        "$PY" benchmarks/fmo7_2des/run.py "$@" --out "$OUT/${tag}.npz" \
        > "$OUT/${tag}.log" 2>&1 &
}

# === WAVE 1 (8 tasks): Layer 1b exact 1-to-1 + Layer 1c pol-0 Pareto (vs completed HEOM refs!) ===
launch l1b_tnbt_p0_b16       --mode l1_fmo7_1mode --solver tnbt --metric full  --arm-rank 16 --back-rank 16 --dt 5.0 --sample-stride 2 --pol-idx 0
launch l1b_tnbt_p0_plain_b8  --mode l1_fmo7_1mode --solver tnbt --metric plain --arm-rank 8  --back-rank 8  --dt 5.0 --sample-stride 2 --pol-idx 0
launch l1b_tnbt_p0_full_b8   --mode l1_fmo7_1mode --solver tnbt --metric full  --arm-rank 8  --back-rank 8  --dt 5.0 --sample-stride 2 --pol-idx 0
launch l1c_tnbt_plain_a6_p0  --mode l1_fmo7_debye --solver tnbt --metric plain --arm-rank 6  --back-rank 8  --dt 5.0 --sample-stride 2 --pol-idx 0
launch l1c_tnbt_plain_a8_p0  --mode l1_fmo7_debye --solver tnbt --metric plain --arm-rank 8  --back-rank 8  --dt 5.0 --sample-stride 2 --pol-idx 0
launch l1c_tnbt_full_a6_p0   --mode l1_fmo7_debye --solver tnbt --metric full  --arm-rank 6  --back-rank 8  --dt 5.0 --sample-stride 2 --pol-idx 0
launch l1c_tnbt_full_a8_p0   --mode l1_fmo7_debye --solver tnbt --metric full  --arm-rank 8  --back-rank 8  --dt 5.0 --sample-stride 2 --pol-idx 0
launch l1c_tnbt_full_a12_p0  --mode l1_fmo7_debye --solver tnbt --metric full  --arm-rank 12 --back-rank 12 --dt 5.0 --sample-stride 2 --pol-idx 0
wait
echo "7SITE WAVE 1 DONE"

# === WAVE 2 (8 tasks): Layer 1c remaining pols p1..p8 (full a8) ===
for p in 1 2 3 4 5 6 7 8; do
    launch "l1c_tnbt_full_a8_p${p}" --mode l1_fmo7_debye --solver tnbt --metric full --arm-rank 8 --back-rank 8 --dt 5.0 --sample-stride 2 --pol-idx "$p"
done
wait
echo "7SITE WAVE 2 DONE"

# === WAVE 3 (5 tasks): Layer 1c p9 + Layer 1b all-10-pol + Layer 3 77K 31L Pilot ===
launch l1c_tnbt_full_a8_p9   --mode l1_fmo7_debye --solver tnbt --metric full  --arm-rank 8  --back-rank 8  --dt 5.0 --sample-stride 2 --pol-idx 9
launch l1b_tnbt_all_b12      --mode l1_fmo7_1mode --solver tnbt --metric full  --arm-rank 12 --back-rank 12 --dt 5.0 --sample-stride 2 --pol-idx -1
launch l3_fmo7_p0_plain_a8   --mode l3_fmo7_77k   --solver tnbt --metric plain --arm-rank 8  --back-rank 8  --degree 6 --dt 4.0 --sample-stride 2 --pol-idx 0
launch l3_fmo7_p0_full_a8    --mode l3_fmo7_77k   --solver tnbt --metric full  --arm-rank 8  --back-rank 8  --degree 6 --dt 4.0 --sample-stride 2 --pol-idx 0
launch l3_fmo7_p0_full_a12   --mode l3_fmo7_77k   --solver tnbt --metric full  --arm-rank 12 --back-rank 12 --degree 6 --dt 4.0 --sample-stride 2 --pol-idx 0
wait
echo "7SITE WAVE 3 DONE"
