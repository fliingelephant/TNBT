"""Supplementary component & convergence ablations across FMO7, LHCII, and LH2.

Covers:
  - deg_fmo_dt1 : Bargmann degree D in {4, 6, 8} (FMO7 77K/300K, LHCII) + FMO7 dt=1 & dual_guide
  - cbe         : TDVP+CBE ablation (k_exp=0 fixed-rank 1TDVP vs k_exp=2 CBE) on FMO7, LHCII, LH2
  - gamma_dt8   : LHCII intra_gamma in {5, 20} + dt=8 on LHCII & LH2
  - lhc2_dt1    : LHCII dt=1.0 stress test (1000 fs, core Russo-Dye vs dual_guide)
  - lh2_dt1     : LH2 dt=1.0 stress test (1000 fs)
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import jax
import numpy as np

jax.config.update('jax_enable_x64', True)

try:
    from bench import flops
    flops.install()
except ImportError:
    flops = None

ROOT = Path(__file__).resolve().parent


def _load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


import tnbt
_fmo_mod = _load_mod('fmo_ablation', ROOT / 'fmo7' / 'ablation.py')
_lhc2_mod = _load_mod('lhc2_run', ROOT / 'lhc2_14' / 'run.py')
_lh2_mod = _load_mod('lh2_run', ROOT / 'lh2_24' / 'run.py')
default_fmo_root = _fmo_mod.default_fmo_root
load_fmo_case_and_ref = _fmo_mod.load_fmo_case_and_ref
CHLA_IDX, CHLB_IDX, load_lhc2_case = _lhc2_mod.CHLA_IDX, _lhc2_mod.CHLB_IDX, _lhc2_mod.load_lhc2_case
load_lh2_case = _lh2_mod.load_lh2_case

OUT = ROOT / 'extra_results'


def _save(tag, meta):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'{tag}.json').write_text(json.dumps(meta, indent=2))


def run_fmo(tag, temp_k, kw):
    fmo_root = default_fmo_root()
    case, ref = load_fmo_case_and_ref(fmo_root, temp_k, variant='laser')
    if flops is not None:
        flops.TOTAL[0] = 0.0
    t0 = time.perf_counter()
    times, rhos, info = tnbt.solve(case, **kw)
    wall = time.perf_counter() - t0
    fl = float(flops.TOTAL[0] / 1e12) if flops is not None else float('nan')
    pops = np.diagonal(rhos, axis1=1, axis2=2).real
    tr_err = float(np.max(np.abs(pops.sum(axis=1) - 1.0)))
    errs = np.max(np.abs(rhos - ref), axis=(1, 2))
    pop_errs = np.max(np.abs(pops - np.diagonal(ref, axis1=1, axis2=2).real), axis=1)
    bad = np.where(errs > 0.01)[0]
    reach = float(times[bad[0] - 1]) if len(bad) and bad[0] > 0 else (0.0 if len(bad) else float(times[-1]))
    meta = dict(
        tag=tag, system=f'fmo7_{temp_k}K', kw={k: str(v) if callable(v) else v for k, v in kw.items()},
        reach=reach, max_rho=float(np.max(errs)), max_pop=float(np.max(pop_errs)),
        flops_T=fl, wall=wall, tr_err=tr_err, lags=info.get('lags_used'),
    )
    print(f'[{tag}] reach={reach:.0f} fs | rho={meta["max_rho"]:.5f} | pop={meta["max_pop"]:.5f} | flops={fl:.3f} T | {wall:.1f}s | lags={meta["lags"]}', flush=True)
    _save(tag, meta)


def run_lhc2(tag, *, t_max=2000.0, intra_gamma=10.0, kw):
    case, diag = load_lhc2_case(t_max=t_max, dt_out=4.0, intra_gamma=intra_gamma)
    if flops is not None:
        flops.TOTAL[0] = 0.0
    t0 = time.perf_counter()
    times, rhos, info = tnbt.solve(case, **kw)
    wall = time.perf_counter() - t0
    fl = float(flops.TOTAL[0] / 1e12) if flops is not None else float('nan')
    pops = np.diagonal(rhos, axis1=1, axis2=2).real
    pa = pops[:, CHLA_IDX].sum(axis=1)
    tr_err = float(np.max(np.abs(pops.sum(axis=1) - 1.0)))
    marks = {str(t): float(pa[int(round(t / 4.0))]) for t in (250, 500, 1000, 1500, 2000) if int(round(t / 4.0)) < len(pa)}
    meta = dict(
        tag=tag, system='lhc2_14', intra_gamma=intra_gamma, t_max=t_max,
        kw={k: str(v) if callable(v) else v for k, v in kw.items()},
        pa_marks=marks, flops_T=fl, wall=wall, tr_err=tr_err, lags=info.get('lags_used'),
    )
    print(f'[{tag}] Pa={marks} | flops={fl:.3f} T | {wall:.1f}s | tr={tr_err:.2e} | lags={meta["lags"]}', flush=True)
    _save(tag, meta)


def run_lh2(tag, *, t_max=1000.0, kw):
    case = load_lh2_case(t_max=t_max, dt_out=4.0, ohmic_fit='lsq', intra_gamma=0.0)
    if flops is not None:
        flops.TOTAL[0] = 0.0
    t0 = time.perf_counter()
    times, rhos, info = tnbt.solve(case, **kw)
    wall = time.perf_counter() - t0
    fl = float(flops.TOTAL[0] / 1e12) if flops is not None else float('nan')
    pops = np.diagonal(rhos, axis1=1, axis2=2).real
    b850 = pops[:, :16].sum(axis=1)
    tr_err = float(np.max(np.abs(pops.sum(axis=1) - 1.0)))
    marks = {str(t): float(b850[int(round(t / 4.0))]) for t in (250, 500, 1000) if int(round(t / 4.0)) < len(b850)}
    meta = dict(
        tag=tag, system='lh2_24', t_max=t_max,
        kw={k: str(v) if callable(v) else v for k, v in kw.items()},
        b850_marks=marks, flops_T=fl, wall=wall, tr_err=tr_err, lags=info.get('lags_used'),
    )
    print(f'[{tag}] B850={marks} | flops={fl:.3f} T | {wall:.1f}s | tr={tr_err:.2e} | lags={meta["lags"]}', flush=True)
    _save(tag, meta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lane', choices=['deg_fmo_dt1', 'cbe', 'gamma_dt8', 'lhc2_dt1_core', 'lhc2_dt1_dual', 'lh2_dt1'], required=True)
    args = ap.parse_args()

    if args.lane == 'deg_fmo_dt1':
        for temp in (77, 300):
            for deg in (4, 6, 8):
                run_fmo(f'fmo7_{temp}K_D{deg}', temp, dict(step_fs=8.0, degree=deg, arm_rank=16, back_rank=16, metric='full'))
        run_fmo('fmo7_77K_dt1', 77, dict(step_fs=1.0, degree=6, arm_rank=16, back_rank=16, metric='full', max_lags=300))
        run_fmo('fmo7_77K_dual_a8', 77, dict(step_fs=8.0, degree=6, arm_rank=8, back_rank=8, metric='full', dual_guide=True))
        for deg in (4, 8):
            run_lhc2(f'lhc2_D{deg}_a12', t_max=2000.0, intra_gamma=10.0,
                     kw=dict(step_fs=4.0, degree=deg, arm_rank=12, back_rank=16, metric='full', max_lags=80))

    elif args.lane == 'cbe':
        for r in (8, 12):
            for k in (0, 2):
                run_fmo(f'fmo7_77K_k{k}_a{r}', 77, dict(
                    step_fs=8.0, degree=6, arm_rank=r, back_rank=r, metric='full',
                    k_exp=k, expander=(None if k == 0 else tnbt.expand_bond_cbe),
                ))
        for k in (0, 2):
            run_fmo(f'fmo7_300K_k{k}_a8', 300, dict(
                step_fs=8.0, degree=6, arm_rank=8, back_rank=8, metric='full',
                k_exp=k, expander=(None if k == 0 else tnbt.expand_bond_cbe),
            ))
            run_lhc2(f'lhc2_k{k}_a8', t_max=2000.0, intra_gamma=10.0, kw=dict(
                step_fs=4.0, degree=6, arm_rank=8, back_rank=12, metric='full', max_lags=80,
                k_exp=k, expander=(None if k == 0 else tnbt.expand_bond_cbe),
            ))
            run_lh2(f'lh2_k{k}_a8', t_max=1000.0, kw=dict(
                step_fs=4.0, degree=6, arm_rank=8, back_rank=12, metric='full', max_lags=40,
                k_exp=k, expander=(None if k == 0 else tnbt.expand_bond_cbe),
            ))

    elif args.lane == 'gamma_dt8':
        for g in (5.0, 20.0):
            run_lhc2(f'lhc2_g{int(g)}_a12', t_max=2000.0, intra_gamma=g,
                     kw=dict(step_fs=4.0, degree=6, arm_rank=12, back_rank=16, metric='full', max_lags=80))
        run_lhc2('lhc2_dt8_a12', t_max=2000.0, intra_gamma=10.0,
                 kw=dict(step_fs=8.0, degree=6, arm_rank=12, back_rank=16, metric='full', max_lags=40))
        run_lh2('lh2_dt8_a12', t_max=1000.0,
                kw=dict(step_fs=8.0, degree=6, arm_rank=12, back_rank=16, metric='full', max_lags=20))

    elif args.lane == 'lhc2_dt1_core':
        run_lhc2('lhc2_dt1_core_a12', t_max=1000.0, intra_gamma=10.0,
                 kw=dict(step_fs=1.0, degree=6, arm_rank=12, back_rank=16, metric='full', max_lags=320))

    elif args.lane == 'lhc2_dt1_dual':
        run_lhc2('lhc2_dt1_dual_a12', t_max=1000.0, intra_gamma=10.0,
                 kw=dict(step_fs=1.0, degree=6, arm_rank=12, back_rank=16, metric='full', max_lags=320, dual_guide=True))

    elif args.lane == 'lh2_dt1':
        run_lh2('lh2_dt1_a12', t_max=1000.0,
                kw=dict(step_fs=1.0, degree=6, arm_rank=12, back_rank=16, metric='full', max_lags=160))


if __name__ == '__main__':
    main()
