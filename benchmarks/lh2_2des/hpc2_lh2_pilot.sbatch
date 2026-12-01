#!/bin/bash
#SBATCH --job-name=lh2-control
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:30:00
set -eu
cd "${SLURM_SUBMIT_DIR:?Submit from the tnbt-refactor checkout}"
export PYTHONPATH="$PWD" JAX_PLATFORMS=cpu JAX_ENABLE_X64=true
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}" OMP_NUM_THREADS=1
python_bin="${TNBT_PYTHON:-$PWD/.venv/bin/python}"
"$python_bin" -c 'import pathlib, tnbt; assert pathlib.Path(tnbt.__file__).resolve().parent == pathlib.Path.cwd() / "tnbt"'
exec "$python_bin" -m benchmarks.lh2_2des.run "$@"
