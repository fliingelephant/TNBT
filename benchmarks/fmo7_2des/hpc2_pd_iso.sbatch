#!/bin/bash
#SBATCH --job-name=tnbt-pd-fmo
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

# === WAVE 1 (8 tasks): Layer 1c Primal-Dual BT a=4 10-pol isotropic (p1..p8) ===
for p in 1 2 3 4 5 6 7 8; do
    launch "l1c_tnbt_pd_a4_p${p}" --mode l1_fmo7_debye --solver tnbt --metric full --dual-bt 1 --arm-rank 4 --back-rank 6 --dt 5.0 --sample-stride 2 --pol-idx "$p"
done
wait
echo "FMO PD WAVE 1 DONE"

# === WAVE 2 (8 tasks): Layer 1c pd_a4 p9 + Layer 2 PD ref a16 + Layer 3 Pilot PD Pareto (a4, a6, a12) ===
launch l1c_tnbt_pd_a4_p9  --mode l1_fmo7_debye --solver tnbt --metric full --dual-bt 1 --arm-rank 4  --back-rank 6  --dt 5.0 --sample-stride 2 --pol-idx 9
launch l1a_tnbt_pd_a4     --mode l1_biexciton  --solver tnbt --metric full --dual-bt 1 --arm-rank 4  --back-rank 6  --dt 5.0 --sample-stride 1 --pol-idx 0
launch l1a_tnbt_pd_a8     --mode l1_biexciton  --solver tnbt --metric full --dual-bt 1 --arm-rank 8  --back-rank 10 --dt 5.0 --sample-stride 1 --pol-idx 0
launch l2_ref_pd_a16      --mode l2_dimer_77k  --solver tnbt --metric full --dual-bt 1 --arm-rank 16 --back-rank 16 --dt 4.0 --sample-stride 2 --pol-idx 0
launch l3_pilot_pd_a4     --mode l3_fmo7_77k   --solver tnbt --metric full --dual-bt 1 --arm-rank 4  --back-rank 6  --dt 4.0 --sample-stride 2 --pol-idx 0
launch l3_pilot_pd_a6     --mode l3_fmo7_77k   --solver tnbt --metric full --dual-bt 1 --arm-rank 6  --back-rank 8  --dt 4.0 --sample-stride 2 --pol-idx 0
launch l3_pilot_pd_a12    --mode l3_fmo7_77k   --solver tnbt --metric full --dual-bt 1 --arm-rank 12 --back-rank 12 --dt 4.0 --sample-stride 2 --pol-idx 0
launch l3_conv_pd_a8_p0   --mode l3_fmo7_77k   --solver tnbt --metric full --dual-bt 1 --arm-rank 8  --back-rank 8  --dt 4.0 --sample-stride 2 --pol-idx 0 --t2-list 0,48,100,200,400,600
wait
echo "FMO PD WAVE 2 DONE"
