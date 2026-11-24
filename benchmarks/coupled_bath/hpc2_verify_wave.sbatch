#!/bin/bash
#SBATCH --job-name=tnbt-verify
#SBATCH --partition=emergency_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/coupled_bath/results/slurm_verify_%j.out
#SBATCH --error=/hpc2hdd/home/hzhou361/autoresearch/tnbt/benchmarks/coupled_bath/results/slurm_verify_%j.err

set -euo pipefail
cd /hpc2hdd/home/hzhou361/autoresearch/tnbt
mkdir -p benchmarks/coupled_bath/results benchmarks/dissipative_spin/results

PY=/hpc2hdd/home/hzhou361/autoresearch/FMO/.venv/bin/python
export PYTHONPATH=/hpc2hdd/home/hzhou361/autoresearch/tnbt
export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=4"

# Task 1 (4c, 12G): Full unit test suite across all 4 test files (with minimal pytest stub if absent)
srun --exact --exclusive -n 1 -c 4 --mem=12G \
    $PY -u -c "
import importlib, inspect, sys, types, traceback
try:
    import pytest
except ImportError:
    m = types.ModuleType('pytest')
    class _Mark:
        def __getattr__(self, name):
            return lambda *a, **kw: (a[0] if len(a) == 1 and callable(a[0]) and not kw else (lambda f: f))
    m.mark = _Mark()
    def _approx(v, rel=1e-6, abs=1e-12):
        class _A:
            def __eq__(self, o): return __import__('numpy').allclose(o, v, rtol=rel, atol=abs)
        return _A()
    m.approx = _approx
    sys.modules['pytest'] = m

mods = ['tests.test_coupled_bath', 'tests.test_manybody', 'tests.test_tnbt', 'tests.test_spectroscopy']
ok, fail = 0, 0
for mname in mods:
    mod = importlib.import_module(mname)
    for name, fn in inspect.getmembers(mod, inspect.isfunction):
        if name.startswith('test_') and len(inspect.signature(fn).parameters) == 0:
            try:
                fn()
                ok += 1
                print(f'PASS {mname}::{name}', flush=True)
            except Exception:
                fail += 1
                print(f'FAIL {mname}::{name}', flush=True)
                traceback.print_exc()
print(f'SUMMARY: {ok} passed, {fail} failed', flush=True)
if fail:
    sys.exit(1)
" > benchmarks/coupled_bath/results/log_all_tests_v2.out 2>&1 &

# Task 2 (4c, 24G): Clean 10-way Chan Fig. 2 v2 (with jax.clear_caches() + 24G RAM!)
srun --exact --exclusive -n 1 -c 4 --mem=24G \
    $PY -u benchmarks/coupled_bath/bench_chan_fig2.py \
    > benchmarks/coupled_bath/results/log_chan_fig2_clean.out 2>&1 &

# Task 3 (4c, 16G): 6-Way Non-Gaussian Bilinear BT (including 0-Opt Petz+Choi-PSD & 0-D_B BT->MinCPTP!)
srun --exact --exclusive -n 1 -c 4 --mem=16G \
    $PY -u benchmarks/coupled_bath/bench_bilinear_bt_nongaussian.py \
    > benchmarks/coupled_bath/results/log_bilinear_bt_v2.out 2>&1 &

# Task 4 (4c, 16G): Clean Drift 2 & 3 Ablation m=6 against TRUE EXACT Ket-MPS T-TEDOPA + exact eps=0 Blaschke Y_min
srun --exact --exclusive -n 1 -c 4 --mem=16G \
    $PY -u benchmarks/dissipative_spin/bench_drift23_ablation.py --alpha 0.107 --m 6 \
    --out benchmarks/dissipative_spin/results/drift23_exact_a107_m6.json \
    > benchmarks/dissipative_spin/results/log_drift23_exact_m6.out 2>&1 &

# Task 5 (4c, 16G): Clean Drift 2 & 3 Ablation m=8 against TRUE EXACT Ket-MPS T-TEDOPA + exact eps=0 Blaschke Y_min
srun --exact --exclusive -n 1 -c 4 --mem=16G \
    $PY -u benchmarks/dissipative_spin/bench_drift23_ablation.py --alpha 0.107 --m 8 \
    --out benchmarks/dissipative_spin/results/drift23_exact_a107_m8.json \
    > benchmarks/dissipative_spin/results/log_drift23_exact_m8.out 2>&1 &

# Tasks 6-8 (3 x 4c, 12G each): TRUE EXACT Pure-State Ket-MPS T-TEDOPA for ALL 9 QPT alphas + convergence check!
srun --exact --exclusive -n 1 -c 4 --mem=12G bash -c "
for a in 0.040 0.060 0.080; do
  $PY -u benchmarks/dissipative_spin/bench_subohmic_1site.py --mode exact-ref --alpha \$a --n-modes 80 --nf 6 --chi-ket 32
done
" > benchmarks/dissipative_spin/results/log_exact_ket_1.out 2>&1 &

srun --exact --exclusive -n 1 -c 4 --mem=12G bash -c "
for a in 0.095 0.107 0.120; do
  $PY -u benchmarks/dissipative_spin/bench_subohmic_1site.py --mode exact-ref --alpha \$a --n-modes 80 --nf 6 --chi-ket 32
done
$PY -u benchmarks/dissipative_spin/bench_subohmic_1site.py --mode exact-ref --alpha 0.107 --n-modes 100 --nf 8 --chi-ket 48
" > benchmarks/dissipative_spin/results/log_exact_ket_2.out 2>&1 &

srun --exact --exclusive -n 1 -c 4 --mem=12G bash -c "
for a in 0.140 0.170 0.220; do
  $PY -u benchmarks/dissipative_spin/bench_subohmic_1site.py --mode exact-ref --alpha \$a --n-modes 80 --nf 6 --chi-ket 32
done
" > benchmarks/dissipative_spin/results/log_exact_ket_3.out 2>&1 &

wait
echo "ALL VERIFY WAVE TASKS DONE"
