"""Comprehensive 7-site FMO ablation, convergence, and sensitivity suite.

Covers:
  - pareto77   : 4-tier BT Pareto curves (plain, local, full_noback, full) on FMO7 77 K laser
  - pareto300  : 4-tier BT Pareto curves on FMO7 300 K laser
  - pareto_exc6: 4-tier BT Pareto curves on FMO7 77 K exciton-6 initial state
  - dt_conv    : Strang time-step convergence (step_fs in [2, 4, 8, 12, 16]) on FMO7 77 K laser
  - sensitivity: BT hyperparameter sensitivity (observables, stop_tol, dual_rank, bundle_rank, seed)
  - anchor300  : High-rank / fine-step self-convergence anchors on FMO7 300 K and 77 K
"""
import argparse
import dataclasses
import json
import resource
import sys
import time
from pathlib import Path

import jax
import numpy as np

jax.config.update('jax_enable_x64', True)

from bench import flops
flops.install()

from bench.case import load_case
import tnbt


def default_fmo_root():
    for cand in (
        Path('/Users/zhou/autoresearch/FMO'),
        Path('/hpc2hdd/home/hzhou361/autoresearch/FMO'),
    ):
        if cand.exists():
            return cand
    return Path('../FMO').resolve()


def max_rss_mb():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024.0 * 1024.0) if sys.platform == 'darwin' else rss / 1024.0


def load_fmo_case_and_ref(fmo_root, temp_k, variant='laser'):
    case_path = fmo_root / f'cases/dev/fmo7_{temp_k}K_1000fs.json'
    case = load_case(str(case_path))
    if variant == 'exciton6':
        assert temp_k == 77, 'exciton6 reference is 77 K only'
        _, evecs = np.linalg.eigh(np.asarray(case.hamiltonian, dtype=np.float64))
        v = evecs[:, 6]
        rho0 = np.outer(v, v.conj()).astype(np.complex128)
        case = dataclasses.replace(case, rho0=rho0)
        ref_path = (
            fmo_root / 'refs/zenodo_16894519/extracted/DAMPF_FMO_EET_77K/output_data'
            / 'Excited_exciton_6_rhotel_BD_27_dt_1.0_NB_10.npy'
        )
        if ref_path.exists():
            ref = np.load(ref_path)[: int(case.t_max) + 1].copy()
            ref[0] = rho0
        else:
            ref = None
    else:
        ref_path = fmo_root / f'refs/bench/fmo7_{temp_k}K_1000fs.npz'
        ref = np.load(ref_path)['rho'] if ref_path.exists() else None
    return case, ref


def run_one(fmo_root, out_dir, tag, temp_k, variant, kw, save_traj=False):
    case, ref = load_fmo_case_and_ref(fmo_root, temp_k, variant=variant)
    flops.TOTAL[0] = 0.0
    t0 = time.perf_counter()
    times, rhos, info = tnbt.solve(case, **kw)
    wall = time.perf_counter() - t0
    flops_t = float(flops.TOTAL[0] / 1e12)

    pops = np.diagonal(rhos, axis1=1, axis2=2).real
    tr_err = float(np.max(np.abs(pops.sum(axis=1) - 1.0)))
    herm_err = float(np.max(np.abs(rhos - np.swapaxes(rhos.conj(), 1, 2))))

    if ref is not None:
        errs = np.max(np.abs(rhos - ref), axis=(1, 2))
        pop_errs = np.max(np.abs(pops - np.diagonal(ref, axis1=1, axis2=2).real), axis=1)
        bad = np.where(errs > 0.01)[0]
        reach = float(times[bad[0] - 1]) if len(bad) and bad[0] > 0 else (0.0 if len(bad) else float(times[-1]))
        max_rho = float(np.max(errs))
        max_pop = float(np.max(pop_errs))
        rms_rho = float(np.sqrt(np.mean(np.abs(rhos - ref) ** 2)))
    else:
        reach = max_rho = max_pop = rms_rho = float('nan')

    rec = dict(
        tag=tag,
        temp_k=temp_k,
        variant=variant,
        kwargs=kw,
        reach=reach,
        max_rho=max_rho,
        max_pop=max_pop,
        rms_rho=rms_rho,
        tr_err=tr_err,
        herm_err=herm_err,
        flops_T=flops_t,
        wall=wall,
        max_rss_mb=max_rss_mb(),
        lags_used=info.get('lags_used'),
        info=info,
    )
    print(
        f'{tag:36s} | reach={reach:6.1f} | rho={max_rho:8.5f} | pop={max_pop:8.5f} | '
        f'tr={tr_err:7.1e} | {flops_t:7.3f}T | {wall:6.1f}s | lags={info.get("lags_used")}',
        flush=True,
    )
    if save_traj or ref is None:
        np.savez(
            out_dir / f'{tag}.npz',
            times=times,
            rhos=rhos,
            pops=pops,
            flops_T=flops_t,
            wall=wall,
            info=json.dumps(info),
        )
    return rec


def build_suite_runs(suite):
    runs = []  # (tag, temp_k, variant, kw, save_traj)
    tiers = [
        ('plain',       dict(metric='plain', backbone_bt=False)),
        ('local',       dict(metric='local', backbone_bt=False)),
        ('full_noback', dict(metric='full',  backbone_bt=False)),
        ('full',        dict(metric='full',  backbone_bt=True)),
    ]

    if suite in ('pareto77', 'all'):
        for tname, tkw in tiers:
            for r in (4, 6, 8, 10, 12, 16):
                tag = f'fmo7_77K_laser_{tname}_a{r}_b{r}_dt8'
                runs.append((tag, 77, 'laser', dict(arm_rank=r, back_rank=r, step_fs=8.0, **tkw), r in (8, 12, 16)))
        # Arm-only sweep with fixed back_rank=16 to isolate arm BT cleanly
        for tname, tkw in tiers:
            for r in (4, 6, 8, 12):
                tag = f'fmo7_77K_laser_{tname}_a{r}_b16_dt8'
                runs.append((tag, 77, 'laser', dict(arm_rank=r, back_rank=16, step_fs=8.0, **tkw), False))
        # Fine-step check
        runs.append(('fmo7_77K_laser_full_a12_b12_dt4', 77, 'laser',
                     dict(arm_rank=12, back_rank=12, step_fs=4.0, max_lags=150, metric='full', backbone_bt=True), True))

    if suite in ('pareto300', 'all'):
        for tname, tkw in tiers:
            for r in (4, 6, 8, 10, 12, 16):
                tag = f'fmo7_300K_laser_{tname}_a{r}_b{r}_dt8'
                runs.append((tag, 300, 'laser', dict(arm_rank=r, back_rank=r, step_fs=8.0, **tkw), r in (8, 12, 16)))
        for tname, tkw in tiers:
            for r in (4, 6, 8, 12):
                tag = f'fmo7_300K_laser_{tname}_a{r}_b16_dt8'
                runs.append((tag, 300, 'laser', dict(arm_rank=r, back_rank=16, step_fs=8.0, **tkw), False))

    if suite in ('pareto_exc6', 'all'):
        for tname, tkw in tiers:
            for r in (4, 6, 8, 12, 16):
                tag = f'fmo7_77K_exc6_{tname}_a{r}_b{r}_dt8'
                runs.append((tag, 77, 'exciton6', dict(arm_rank=r, back_rank=r, step_fs=8.0, **tkw), True))
        runs.append(('fmo7_77K_exc6_full_a16_b16_dt4', 77, 'exciton6',
                     dict(arm_rank=16, back_rank=16, step_fs=4.0, max_lags=150, metric='full', backbone_bt=True), True))

    if suite in ('dt_conv', 'all'):
        for dt, lags in ((16.0, 40), (12.0, 50), (8.0, 75), (4.0, 150), (2.0, 250)):
            tag = f'fmo7_77K_laser_dtconv_full_a16_b16_dt{int(dt)}'
            runs.append((tag, 77, 'laser',
                         dict(arm_rank=16, back_rank=16, step_fs=dt, max_lags=lags, metric='full', backbone_bt=True),
                         dt <= 4.0))

    if suite in ('sensitivity', 'all'):
        base77 = dict(arm_rank=8, back_rank=8, step_fs=8.0, metric='full', backbone_bt=True)
        for obs in (1, 2, 4):
            runs.append((f'sens77_obs{obs}', 77, 'laser', {**base77, 'observables': obs}, False))
        for tol in (1e-2, 2e-3, 5e-4):
            runs.append((f'sens77_tol{tol:.0e}', 77, 'laser', {**base77, 'stop_tol': tol}, False))
        for dr in (4, 6, 10):
            runs.append((f'sens77_dual{dr}', 77, 'laser', {**base77, 'dual_arm_rank': dr, 'dual_back_rank': dr}, False))
        for br in (8, 16, 24):
            runs.append((f'sens77_bundle{br}', 77, 'laser',
                         {**base77, 'bundle_rank': br, 'backbone_bundle_rank': br}, False))
        for sd in (0, 1, 2, 3, 4):
            runs.append((f'sens77_seed{sd}', 77, 'laser', {**base77, 'seed': sd}, False))

        base300 = dict(arm_rank=10, back_rank=10, step_fs=8.0, metric='full', backbone_bt=True)
        for obs in (1, 2, 4):
            runs.append((f'sens300_obs{obs}', 300, 'laser', {**base300, 'observables': obs}, False))
        for tol in (1e-2, 2e-3, 5e-4):
            runs.append((f'sens300_tol{tol:.0e}', 300, 'laser', {**base300, 'stop_tol': tol}, False))
        for sd in (0, 1, 2, 3, 4):
            runs.append((f'sens300_seed{sd}', 300, 'laser', {**base300, 'seed': sd}, False))

    if suite in ('anchor300', 'all'):
        runs.append(('anchor_300K_full_a16_b16_dt4', 300, 'laser',
                     dict(arm_rank=16, back_rank=16, step_fs=4.0, max_lags=150, metric='full', backbone_bt=True), True))
        runs.append(('anchor_300K_full_a20_b20_dt4', 300, 'laser',
                     dict(arm_rank=20, back_rank=20, step_fs=4.0, max_lags=150, metric='full', backbone_bt=True), True))
        runs.append(('anchor_300K_full_a24_b24_dt4', 300, 'laser',
                     dict(arm_rank=24, back_rank=24, step_fs=4.0, max_lags=150, metric='full', backbone_bt=True), True))
        runs.append(('anchor_300K_full_a16_b16_dt2', 300, 'laser',
                     dict(arm_rank=16, back_rank=16, step_fs=2.0, max_lags=250, metric='full', backbone_bt=True), True))
        runs.append(('anchor_77K_full_a20_b20_dt4', 77, 'laser',
                     dict(arm_rank=20, back_rank=20, step_fs=4.0, max_lags=150, metric='full', backbone_bt=True), True))

    return runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--suite',
        default='all',
        choices=['pareto77', 'pareto300', 'pareto_exc6', 'dt_conv', 'sensitivity', 'anchor300', 'all'],
    )
    parser.add_argument('--fmo-root', default='')
    parser.add_argument('--out-dir', default='benchmarks/fmo7/results')
    args = parser.parse_args()

    fmo_root = Path(args.fmo_root) if args.fmo_root else default_fmo_root()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / f'summary_{args.suite}.json'

    runs = build_suite_runs(args.suite)
    print(f'=== FMO7 suite={args.suite} ({len(runs)} runs, fmo_root={fmo_root}) ===', flush=True)
    records = []
    for tag, temp_k, variant, kw, save_traj in runs:
        rec = run_one(fmo_root, out_dir, tag, temp_k, variant, kw, save_traj=save_traj)
        records.append(rec)
        summary_path.write_text(json.dumps(records, indent=2))
    print(f'Saved {len(records)} records to {summary_path}', flush=True)


if __name__ == '__main__':
    main()
