#!/bin/bash
#SBATCH --job-name=tnbt-scale
#SBATCH --partition=emergency_cpu
#SBATCH --account=root
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --chdir=/hpc2hdd/home/hzhou361/autoresearch/tnbt
#SBATCH --output=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/scaling/results/slurm_%j.out
#SBATCH --error=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/scaling/results/slurm_%j.err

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
OUT="benchmarks/scaling/results"
mkdir -p "$OUT"

run_step() {
    local tag="$1"; shift
    srun --exact --exclusive --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=11G \
        "$PY" benchmarks/scaling/run.py "$@" --save "$OUT/${tag}.npz" \
        > "$OUT/${tag}.log" 2>&1 &
}

# Wave 1: chain full (8,12) N=4,8,12,16
run_step chain_N04_full_a8_b12  --n-sites 4  --geometry chain --metric full --backbone-bt --arm-rank 8 --back-rank 12
run_step chain_N08_full_a8_b12  --n-sites 8  --geometry chain --metric full --backbone-bt --arm-rank 8 --back-rank 12
run_step chain_N12_full_a8_b12  --n-sites 12 --geometry chain --metric full --backbone-bt --arm-rank 8 --back-rank 12
run_step chain_N16_full_a8_b12  --n-sites 16 --geometry chain --metric full --backbone-bt --arm-rank 8 --back-rank 12
wait

# Wave 2: chain full (8,12) N=24,32,48 + N=4 anchor (20,20,dt=4)
run_step chain_N24_full_a8_b12  --n-sites 24 --geometry chain --metric full --backbone-bt --arm-rank 8  --back-rank 12
run_step chain_N32_full_a8_b12  --n-sites 32 --geometry chain --metric full --backbone-bt --arm-rank 8  --back-rank 12
run_step chain_N48_full_a8_b12  --n-sites 48 --geometry chain --metric full --backbone-bt --arm-rank 8  --back-rank 12
run_step chain_N04_full_a20_b20_dt4 --n-sites 4 --geometry chain --metric full --backbone-bt --arm-rank 20 --back-rank 20 --step-fs 4.0 --max-lags 150
wait

# Wave 3: chain full (12,16) N=4,8,12,16
run_step chain_N04_full_a12_b16 --n-sites 4  --geometry chain --metric full --backbone-bt --arm-rank 12 --back-rank 16
run_step chain_N08_full_a12_b16 --n-sites 8  --geometry chain --metric full --backbone-bt --arm-rank 12 --back-rank 16
run_step chain_N12_full_a12_b16 --n-sites 12 --geometry chain --metric full --backbone-bt --arm-rank 12 --back-rank 16
run_step chain_N16_full_a12_b16 --n-sites 16 --geometry chain --metric full --backbone-bt --arm-rank 12 --back-rank 16
wait

# Wave 4: chain full (12,16) N=24,32,48 + N=8 anchor (20,20,dt=4)
run_step chain_N24_full_a12_b16 --n-sites 24 --geometry chain --metric full --backbone-bt --arm-rank 12 --back-rank 16
run_step chain_N32_full_a12_b16 --n-sites 32 --geometry chain --metric full --backbone-bt --arm-rank 12 --back-rank 16
run_step chain_N48_full_a12_b16 --n-sites 48 --geometry chain --metric full --backbone-bt --arm-rank 12 --back-rank 16
run_step chain_N08_full_a20_b20_dt4 --n-sites 8 --geometry chain --metric full --backbone-bt --arm-rank 20 --back-rank 20 --step-fs 4.0 --max-lags 150
wait

# Wave 5: BT ablation across N=8,16,24,32 (plain & local)
run_step chain_N08_plain_a8_b12 --n-sites 8  --geometry chain --metric plain --no-backbone-bt --arm-rank 8 --back-rank 12
run_step chain_N16_plain_a8_b12 --n-sites 16 --geometry chain --metric plain --no-backbone-bt --arm-rank 8 --back-rank 12
run_step chain_N24_plain_a8_b12 --n-sites 24 --geometry chain --metric plain --no-backbone-bt --arm-rank 8 --back-rank 12
run_step chain_N32_plain_a8_b12 --n-sites 32 --geometry chain --metric plain --no-backbone-bt --arm-rank 8 --back-rank 12
wait

run_step chain_N08_local_a8_b12 --n-sites 8  --geometry chain --metric local --no-backbone-bt --arm-rank 8 --back-rank 12
run_step chain_N16_local_a8_b12 --n-sites 16 --geometry chain --metric local --no-backbone-bt --arm-rank 8 --back-rank 12
run_step chain_N24_local_a8_b12 --n-sites 24 --geometry chain --metric local --no-backbone-bt --arm-rank 8 --back-rank 12
run_step chain_N32_local_a8_b12 --n-sites 32 --geometry chain --metric local --no-backbone-bt --arm-rank 8 --back-rank 12
wait

# Wave 6: full_noback ablation across N=8,16,24,32
run_step chain_N08_noback_a8_b12 --n-sites 8  --geometry chain --metric full --no-backbone-bt --arm-rank 8 --back-rank 12
run_step chain_N16_noback_a8_b12 --n-sites 16 --geometry chain --metric full --no-backbone-bt --arm-rank 8 --back-rank 12
run_step chain_N24_noback_a8_b12 --n-sites 24 --geometry chain --metric full --no-backbone-bt --arm-rank 8 --back-rank 12
run_step chain_N32_noback_a8_b12 --n-sites 32 --geometry chain --metric full --no-backbone-bt --arm-rank 8 --back-rank 12
wait

# Wave 7: Dense all-to-all dipolar 1/r^3 geometry (N=8,16,24,32,48) + ring geometry (N=8,16,24)
run_step dipolar_N08_full_a8_b12 --n-sites 8  --geometry dipolar --metric full --backbone-bt --arm-rank 8 --back-rank 12
run_step dipolar_N16_full_a8_b12 --n-sites 16 --geometry dipolar --metric full --backbone-bt --arm-rank 8 --back-rank 12
run_step dipolar_N24_full_a8_b12 --n-sites 24 --geometry dipolar --metric full --backbone-bt --arm-rank 8 --back-rank 12
run_step dipolar_N32_full_a8_b12 --n-sites 32 --geometry dipolar --metric full --backbone-bt --arm-rank 8 --back-rank 12
wait

run_step dipolar_N48_full_a8_b12 --n-sites 48 --geometry dipolar --metric full --backbone-bt --arm-rank 8 --back-rank 12
run_step ring_N08_full_a8_b12    --n-sites 8  --geometry ring    --metric full --backbone-bt --arm-rank 8 --back-rank 12
run_step ring_N16_full_a8_b12    --n-sites 16 --geometry ring    --metric full --backbone-bt --arm-rank 8 --back-rank 12
run_step ring_N24_full_a8_b12    --n-sites 24 --geometry ring    --metric full --backbone-bt --arm-rank 8 --back-rank 12
wait

echo "SCALING SUITE COMPLETE"
