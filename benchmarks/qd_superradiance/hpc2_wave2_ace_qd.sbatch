#!/bin/bash
#SBATCH --job-name=ace-qd12
#SBATCH --partition=emergency_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=480G
#SBATCH --time=1-00:00:00
#SBATCH --array=0-7
#SBATCH --output=%x-%A_%a.out
#SBATCH --error=%x-%A_%a.err
set -euo pipefail
module load slurm
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD" JAX_ENABLE_X64=true
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE
ace=/hpc2hdd/home/hzhou361/autoresearch/ACE
export ACE_UPSTREAM_REVISION
ACE_UPSTREAM_REVISION=$(git -C "$ace" rev-parse HEAD)
test "$ACE_UPSTREAM_REVISION" = 49b151e5d89a6ced94136274426432ff2deb6d88
git -C "$ace" diff --quiet HEAD
srun --exact -N1 -n1 -c"$SLURM_CPUS_PER_TASK" --cpu-bind=cores \
    /hpc2hdd/home/hzhou361/autoresearch/FMO/.venv/bin/python -m benchmarks.qd_superradiance.wave2_ace_qd \
    --group pareto --shard "$SLURM_ARRAY_TASK_ID/8" --ace-bin "$ace/bin/CCTEMPO" \
    --flop-so "${TNBT_ACE_METER:?Provide the calibrated MKL counter path}" \
    --reference "${TNBT_QD_REFERENCE:?Provide the qualified all-site reference}" \
    --out-dir "output/qd_ace/$SLURM_ARRAY_JOB_ID"
