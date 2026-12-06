#!/bin/bash
#SBATCH --job-name=qd12-si-score
#SBATCH --partition=emergency_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=00:10:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load slurm
export PYTHONPATH="$PWD/code"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export SI_PYTHON=/hpc2hdd/home/hzhou361/autoresearch/FMO/.venv/bin/python
sha256sum -c inputs.sha256
srun --exact -n1 -c1 --cpu-bind=cores bash -eu -o pipefail -c '
    read -r original_host model < <("$SI_PYTHON" -c "import json; a=json.load(open(\"../thread-allocation.json\")); print(a[\"host\"], a.get(\"cpu_model\", \"\"))")
    if [[ -z "$model" ]]; then
        model=$(ssh -o BatchMode=yes -o ConnectTimeout=10 "$original_host" "LC_ALL=C lscpu" | sed -n "s/^Model name:[[:space:]]*//p")
    fi
    test -n "$model"
    "$SI_PYTHON" -m benchmarks.external_baselines.qd12_si .. --cpu-model "$model" \
        --coarse coarse/ace_pareto_g50_n12_thr1e-07.npz --coarse coarse/ace_pareto_g50_n12_thr1e-06.npz
'
