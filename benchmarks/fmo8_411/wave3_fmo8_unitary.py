"""Borrelli & Takahashi (2026) FMO8 411-mode strictly unitary (rate=0) benchmark suite.

Evaluates TNBT (plain_pin vs one-sided full BT vs Primal-Dual dual_guide BT) in both
Thermal Bargmann (D=6) and verbatim-Borrelli strictly unitary Fock (nb=7) bases
against the official frozen Zenodo 19855478 Choi superoperator (`SM-Choi-TFD.zip`, 0-800 fs).
"""
import argparse
import gc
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

import tnbt
from benchmarks.fmo8_411.run import load_borrelli_case, ref_trajectory


def max_rss_mb():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024.0 * 1024.0) if sys.platform == 'darwin' else rss / 1024.0


def run_job(zip_path, out_dir, job, skip_existing=True):
    tag = job['tag']
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f'{tag}.json'
    npz_path = out_dir / f'{tag}.npz'
    if skip_existing and json_path.exists():
        print(f'[SKIP] {tag}', flush=True)
        return json.loads(json_path.read_text())

    case, choi = load_borrelli_case(zip_path, job['variant'])
    n_sites = case['hamiltonian'].shape[0]
    init_site = job.get('init_site', 1)
    rho0 = np.zeros((n_sites, n_sites), dtype=np.complex128)
    rho0[init_site - 1, init_site - 1] = 1.0
    case['rho0'] = rho0
    ref = ref_trajectory(choi, rho0)

    kw = dict(job['kw'])
    flops.TOTAL[0] = 0.0
    t0 = time.perf_counter()
    times, rhos, info = tnbt.solve(case, **kw)
    wall = time.perf_counter() - t0
    flops_t = float(flops.TOTAL[0] / 1e12)

    ref_idx = np.rint(times).astype(int)
    ref_aligned = ref[ref_idx]
    diff = np.abs(rhos - ref_aligned)
    errs = np.max(diff, axis=(1, 2))
    pops = np.diagonal(rhos, axis1=1, axis2=2).real
    ref_pops = np.diagonal(ref_aligned, axis1=1, axis2=2).real
    pop_errs = np.max(np.abs(pops - ref_pops), axis=1)
    bad = np.where(errs > 0.01)[0]
    reach = float(times[bad[0] - 1]) if len(bad) and bad[0] > 0 else (0.0 if len(bad) else float(times[-1]))
    tr_err = float(np.max(np.abs(np.trace(rhos, axis1=1, axis2=2) - 1.0)))
    herm_err = float(np.max(np.abs(rhos - np.swapaxes(rhos.conj(), 1, 2))))
    eigs = np.linalg.eigvalsh(0.5 * (rhos + np.swapaxes(rhos.conj(), 1, 2)))
    min_eig = float(np.min(eigs))

    rec = dict(
        tag=tag,
        group=job['group'],
        variant=job['variant'],
        init_site=init_site,
        kw=kw,
        reach=reach,
        max_rho=float(np.max(errs)),
        max_pop=float(np.max(pop_errs)),
        rms_rho=float(np.sqrt(np.mean(diff ** 2))),
        end_pop_err=float(pop_errs[-1]),
        tr_err=tr_err,
        herm_err=herm_err,
        min_eig=min_eig,
        flops_T=flops_t,
        wall_s=wall,
        max_rss_mb=max_rss_mb(),
        lags_used=info.get('lags_used'),
        info=info,
    )
    print(
        f"{tag:44s} | rho={rec['max_rho']:8.5f} | pop={rec['max_pop']:8.5f} | "
        f"reach={reach:5.0f} | tr={tr_err:7.1e} | eig={min_eig:+.2e} | "
        f"{flops_t:7.3f}T | {wall:6.1f}s | lags={info.get('lags_used')}",
        flush=True,
    )
    json_path.write_text(json.dumps(rec, indent=2) + '\n')
    np.savez_compressed(npz_path, times=times, rhos=rhos, pops=pops, ref_pops=ref_pops, meta=json.dumps(rec))
    jax.clear_caches()
    gc.collect()
    return rec


def build_jobs(group):
    jobs = []
    # Scaled dual/bundle ranks so larger r is never bottlenecked by default dual_rank=6
    def mk_kw(basis, deg, r, mode, dt=4.0):
        dr = min(r, 10)
        br = max(16, r)
        base = dict(
            basis=basis, degree=deg, arm_rank=r, back_rank=r, step_fs=dt,
            max_lags=75, stop_tol=2e-3, k_exp=2, protect_trace=True,
            skip_whitening=True, dual_arm_rank=dr, dual_back_rank=dr,
            bundle_rank=br, backbone_bundle_rank=br,
        )
        if mode == 'plain_nopin':
            base.update(metric='plain', backbone_bt=False, protect_trace=False, dual_guide=False)
        elif mode == 'plain_pin':
            base.update(metric='plain', backbone_bt=False, protect_trace=True, dual_guide=False)
        elif mode == 'full_noW':
            base.update(metric='full', backbone_bt=True, dual_guide=False)
        elif mode == 'full_dg':
            base.update(metric='full', backbone_bt=True, dual_guide=True)
        else:
            raise ValueError(mode)
        return base

    # Group 1: 3-site 163-mode exact unitary sanity & Pareto (fast)
    if group in ('fmo3', 'all'):
        for basis, deg, btag in (('bargmann', 6, 'bargD6'), ('fock', 7, 'fock7')):
            for mode in ('plain_pin', 'full_noW', 'full_dg'):
                for r in (8, 12, 16, 24, 32):
                    jobs.append(dict(
                        tag=f'fmo3_{btag}_{mode}_r{r}', group='fmo3',
                        variant='FMO-3S-R130', init_site=1,
                        kw=mk_kw(basis, deg, r, mode, dt=4.0),
                    ))

    # Group 2: Full 8-site 411-mode unitary Pareto (site-1 init)
    if group in ('fmo8', 'all'):
        for basis, deg, btag in (('bargmann', 6, 'bargD6'), ('fock', 7, 'fock7')):
            for mode in ('plain_nopin', 'plain_pin', 'full_noW', 'full_dg'):
                for r in (8, 12, 16, 20, 24, 32):
                    if mode == 'plain_nopin' and r not in (8, 16, 24):
                        continue
                    jobs.append(dict(
                        tag=f'fmo8_{btag}_{mode}_r{r}', group='fmo8',
                        variant='FMO-8S-R220', init_site=1,
                        kw=mk_kw(basis, deg, r, mode, dt=4.0),
                    ))
        # Fine-step dt=2 anchor & alternate initial condition (site 6)
        for dt in (2.0,):
            for basis, deg, btag in (('bargmann', 6, 'bargD6'), ('fock', 7, 'fock7')):
                jobs.append(dict(
                    tag=f'fmo8_{btag}_full_dg_r24_dt2', group='fmo8',
                    variant='FMO-8S-R220', init_site=1,
                    kw=mk_kw(basis, deg, 24, 'full_dg', dt=dt),
                ))
        for init_site in (6,):
            for mode in ('plain_pin', 'full_dg'):
                jobs.append(dict(
                    tag=f'fmo8_fock7_{mode}_r24_s{init_site}', group='fmo8',
                    variant='FMO-8S-R220', init_site=init_site,
                    kw=mk_kw('fock', 7, 24, mode, dt=4.0),
                ))
                jobs.append(dict(
                    tag=f'fmo8_bargD6_{mode}_r24_s{init_site}', group='fmo8',
                    variant='FMO-8S-R220', init_site=init_site,
                    kw=mk_kw('bargmann', 6, 24, mode, dt=4.0),
                ))

    return jobs


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--zip', default='benchmarks/fmo8_411/data/SM-Choi-TFD.zip')
    p.add_argument('--group', default='all', choices=['fmo3', 'fmo8', 'all'])
    p.add_argument('--shard', default='0/1')
    p.add_argument('--out-dir', default='benchmarks/fmo8_411/results_wave3')
    p.add_argument('--no-skip', action='store_true')
    args = p.parse_args()

    all_jobs = build_jobs(args.group)
    s_idx, s_tot = (int(x) for x in args.shard.split('/'))
    my_jobs = [j for i, j in enumerate(all_jobs) if i % s_tot == s_idx]
    print(f'=== FMO8 Unitary Wave 3 | group={args.group} | shard={s_idx}/{s_tot} ({len(my_jobs)}/{len(all_jobs)}) ===', flush=True)
    for job in my_jobs:
        run_job(args.zip, Path(args.out_dir), job, skip_existing=not args.no_skip)


if __name__ == '__main__':
    main()
