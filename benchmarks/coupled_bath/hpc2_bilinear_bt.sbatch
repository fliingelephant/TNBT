#!/bin/bash
#SBATCH --job-name=tnbt-bilinbt
#SBATCH --partition=emergency_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/coupled_bath/results/slurm_bilinbt_%j.out
#SBATCH --error=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/coupled_bath/results/slurm_bilinbt_%j.err

set -euo pipefail
cd /hpc2hdd/home/hzhou361/autoresearch/tnbt
mkdir -p benchmarks/coupled_bath/results

PY=/hpc2hdd/home/hzhou361/autoresearch/FMO/.venv/bin/python
export PYTHONPATH=/hpc2hdd/home/hzhou361/autoresearch/tnbt
export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=4"

srun --exact --exclusive -n 1 -c 4 --mem=14G \
    $PY -u benchmarks/coupled_bath/bench_bilinear_bt_nongaussian.py \
    > benchmarks/coupled_bath/results/log_bilinear_bt.out 2>&1 &

# Also run our full 42-test unittest runner on HPC2 (no pytest module needed!)
srun --exact --exclusive -n 1 -c 4 --mem=14G \
    $PY -u -c "
import importlib, inspect, traceback
mods = ['tests.test_coupled_bath', 'tests.test_manybody', 'tests.test_tnbt', 'tests.test_spectroscopy']
ok, fail = 0, 0
for mname in mods:
    mod = importlib.import_module(mname)
    for name, fn in inspect.getmembers(mod, inspect.isfunction):
        if name.startswith('test_'):
            try:
                fn()
                ok += 1
                print(f'PASS {mname}::{name}', flush=True)
            except Exception:
                fail += 1
                print(f'FAIL {mname}::{name}', flush=True)
                traceback.print_exc()
print(f'SUMMARY: {ok} passed, {fail} failed', flush=True)
" > benchmarks/coupled_bath/results/log_all_tests.out 2>&1 &

wait
echo "DONE"
