#!/bin/bash
#SBATCH --job-name=tnbt-conv-fl
#SBATCH --partition=emergency_cpu
#SBATCH --account=root
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --chdir=/hpc2hdd/home/hzhou361/autoresearch/tnbt
#SBATCH --output=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/fmo7_2des/results/slurm_conv_%j.out
#SBATCH --error=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/fmo7_2des/results/slurm_conv_%j.err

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
OUTF="benchmarks/fmo7_2des/results"
OUTL="benchmarks/lhc2_14/results_exact"
mkdir -p "$OUTF" "$OUTL"

run_fmo() {
    local tag="$1"; shift
    srun --exact --exclusive --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=11G \
        "$PY" benchmarks/fmo7_2des/run.py --mode l3_fmo8_77k --solver tnbt \
        --t2-list 0,48,100,200,400,600 --pol-idx 0 "$@" --out "$OUTF/${tag}.npz" \
        > "$OUTF/${tag}.log" 2>&1 &
}

run_lhc() {
    local tag="$1"; shift
    srun --exact --exclusive --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=11G \
        "$PY" benchmarks/lhc2_14/run.py --intra-gamma 0.0 --dual-guide --t-max 2000 \
        "$@" --save "$OUTL/${tag}.npz" > "$OUTL/${tag}.log" 2>&1 &
}

# === WAVE 1 (8 parallel): FMO8 Higgins Pareto + convergence (dt=2, D=8, a=8) + LHCII gamma=0 dt=2 & D=8 ===
run_fmo "l3_fmo8_plain_a8_p0"   --metric plain --no-backbone-bt --dual-bt 0 --arm-rank 8  --back-rank 8  --dt 4.0 --sample-stride 2
run_fmo "l3_fmo8_asym_a8_p0"    --metric full  --dual-bt 0      --arm-rank 8  --back-rank 8  --dt 4.0 --sample-stride 2
run_fmo "l3_fmo8_asym_a12_p0"   --metric full  --dual-bt 0      --arm-rank 12 --back-rank 12 --dt 4.0 --sample-stride 2
run_fmo "l3_fmo8_pd_a8_p0"      --metric full  --dual-bt 1      --arm-rank 8  --back-rank 10 --dt 4.0 --sample-stride 2
run_fmo "l3_fmo8_pd_a4_dt2_p0"  --metric full  --dual-bt 1      --arm-rank 4  --back-rank 6  --dt 2.0 --sample-stride 4
run_fmo "l3_fmo8_pd_a4_D8_p0"   --metric full  --dual-bt 1      --arm-rank 4  --back-rank 6  --dt 4.0 --sample-stride 2 --degree 8
run_lhc "full_a12_b16_dt2"      --metric full  --backbone-bt    --arm-rank 12 --back-rank 16 --step-fs 2.0 --max-lags 100
run_lhc "full_a12_b16_dt4_D8"   --metric full  --backbone-bt    --arm-rank 12 --back-rank 16 --step-fs 4.0 --degree 8
wait
echo "CONV FMO8+LHC2 WAVE 1 DONE"

# === WAVE 2 (6 parallel): Complete LHCII gamma=0 (6,8) & (16,24) 4-tier Pareto ===
run_lhc "plain_a6_b8"        --metric plain --no-backbone-bt --arm-rank 6  --back-rank 8  --step-fs 4.0
run_lhc "local_a6_b8"        --metric local --no-backbone-bt --arm-rank 6  --back-rank 8  --step-fs 4.0
run_lhc "full_noback_a6_b8"  --metric full  --no-backbone-bt --arm-rank 6  --back-rank 8  --step-fs 4.0
run_lhc "full_a6_b8"         --metric full  --backbone-bt    --arm-rank 6  --back-rank 8  --step-fs 4.0
run_lhc "plain_a16_b24"      --metric plain --no-backbone-bt --arm-rank 16 --back-rank 24 --step-fs 4.0
run_lhc "local_a16_b24"      --metric local --no-backbone-bt --arm-rank 16 --back-rank 24 --step-fs 4.0
wait
echo "CONV FMO8+LHC2 ALL DONE"
