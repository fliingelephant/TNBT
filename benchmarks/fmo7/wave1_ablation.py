"""FMO7 Wave 1 comprehensive ablation, full Cartesian product, convergence, and 2^7 MPO suite.

Implements PLAN.md Section 1.2 cleanly with per-run crash-safe JSON + NPZ output,
exact XLA FLOPs (total, build_future, forward), trace/Hermiticity diagnostics,
and parallel shard support (`--shard i/N`) for HPC2 srun packing.
"""
import argparse
import dataclasses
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

from bench.case import load_case
import tnbt
from tnbt import manybody, tebd, tdvp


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
            import zipfile, io
            zpath = fmo_root / 'refs/zenodo_16894519/DAMPF_FMO_EET_77K.zip'
            if zpath.exists():
                with zipfile.ZipFile(zpath) as zf:
                    arr = np.load(io.BytesIO(zf.read(
                        'DAMPF_FMO_EET_77K/output_data/Excited_exciton_6_rhotel_BD_27_dt_1.0_NB_10.npy'
                    )))
                ref = arr[: int(case.t_max) + 1].copy()
                ref[0] = rho0
            else:
                ref = None
    else:
        ref_path = fmo_root / f'refs/bench/fmo7_{temp_k}K_1000fs.npz'
        ref = np.load(ref_path)['rho'] if ref_path.exists() else None
    return case, ref


def _evaluate_errors(times, rhos, ref):
    pops = np.diagonal(rhos, axis1=1, axis2=2).real
    tr_err = float(np.max(np.abs(pops.sum(axis=1) - 1.0)))
    herm_err = float(np.max(np.abs(rhos - np.swapaxes(rhos.conj(), 1, 2))))
    if ref is None:
        return dict(reach=float('nan'), max_rho=float('nan'), max_pop=float('nan'),
                    rms_rho=float('nan'), tr_err=tr_err, herm_err=herm_err)
    # Match output times to 1-fs reference grid
    ref_idx = np.rint(times).astype(int)
    ref_aligned = ref[ref_idx]
    errs = np.max(np.abs(rhos - ref_aligned), axis=(1, 2))
    pop_errs = np.max(np.abs(pops - np.diagonal(ref_aligned, axis1=1, axis2=2).real), axis=1)
    bad = np.where(errs > 0.01)[0]
    reach = float(times[bad[0] - 1]) if len(bad) and bad[0] > 0 else (0.0 if len(bad) else float(times[-1]))
    return dict(
        reach=reach,
        max_rho=float(np.max(errs)),
        max_pop=float(np.max(pop_errs)),
        rms_rho=float(np.sqrt(np.mean(np.abs(rhos - ref_aligned) ** 2))),
        tr_err=tr_err,
        herm_err=herm_err,
    )


def run_job(fmo_root, out_dir, job, skip_existing=True):
    tag = job['tag']
    json_path = out_dir / f'{tag}.json'
    npz_path = out_dir / f'{tag}.npz'
    if skip_existing and json_path.exists():
        print(f'[SKIP] {tag}', flush=True)
        return json.loads(json_path.read_text())

    temp_k = job['temp_k']
    variant = job['variant']
    case, ref = load_fmo_case_and_ref(fmo_root, temp_k, variant=variant)
    H = np.asarray(case.hamiltonian, dtype=np.float64)
    rho0 = np.asarray(case.rho0, dtype=np.complex128)
    kind = job.get('kind', 'single_exciton')

    flops.TOTAL[0] = 0.0
    t0 = time.perf_counter()

    if kind == 'manybody_2n':
        mb_kw = dict(job['kw'])
        times, rhos, info = manybody.solve_exciton_mb(
            H, rho0, case.bath, t_max_fs=float(case.t_max), **mb_kw,
        )
    else:
        kw = dict(job['kw'])
        prop_kind = job.get('propagator', 'tdvp_cbe')
        protect_trace = kw.get('protect_trace', True)
        if prop_kind == 'tdvp_cbe':
            kw.setdefault('k_exp', 2)
        elif prop_kind == 'tdvp_nocbe':
            kw['k_exp'] = 0
            kw['expander'] = None
        elif prop_kind == 'tebd':
            bt_slack = job.get('bt_slack', 2)
            n_sub = job.get('tebd_substeps', 1)
            kw['propagator'] = tebd.make_propagator(
                H, n_substeps=n_sub, protect_trace=protect_trace, bt_slack=bt_slack,
            )
        else:
            raise ValueError(f'Unknown propagator kind: {prop_kind}')
        times, rhos, info = tnbt.solve(case, **kw)

    wall = time.perf_counter() - t0
    flops_t = float(flops.TOTAL[0] / 1e12)
    metrics = _evaluate_errors(times, rhos, ref)

    rec = dict(
        tag=tag,
        group=job['group'],
        kind=kind,
        temp_k=temp_k,
        variant=variant,
        propagator=job.get('propagator', 'tdvp_cbe'),
        kw=job['kw'],
        flops_T=flops_t,
        wall_s=wall,
        max_rss_mb=max_rss_mb(),
        lags_used=info.get('lags_used'),
        info=info,
        **metrics,
    )
    print(
        f"{tag:52s} | rho={metrics['max_rho']:8.5f} | pop={metrics['max_pop']:8.5f} | "
        f"reach={metrics['reach']:6.1f} | tr={metrics['tr_err']:7.1e} | "
        f"{flops_t:7.3f}T | {wall:6.1f}s | lags={info.get('lags_used')}",
        flush=True,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(rec, indent=2) + '\n')
    if job.get('save_traj', True):
        np.savez_compressed(
            npz_path,
            times=times,
            rhos=rhos,
            pops=np.diagonal(rhos, axis1=1, axis2=2).real,
            meta=json.dumps(rec),
        )
    jax.clear_caches()
    gc.collect()
    return rec


def build_jobs(group):
    jobs = []
    ranks = (4, 6, 8, 10, 12, 16)

    # ------------------------------------------------------------------
    # Group 1: Full Cartesian product on FMO7 77K laser (dt=8, 0..1000 fs)
    #   3 bases x 3 propagators x 3 truncation modes x 6 ranks = 162 runs
    # ------------------------------------------------------------------
    if group in ('cartesian77', 'all'):
        bases = [
            ('bargmann', dict(basis='bargmann', degree=6)),
            ('wh',       dict(basis='wh',       degree=6)),
            ('fock',     dict(basis='fock',     degree=6)),
        ]
        props = ('tdvp_cbe', 'tdvp_nocbe', 'tebd')
        truncs = [
            ('plain_nopin', dict(metric='plain', backbone_bt=False, protect_trace=False, skip_whitening=True)),
            ('plain_pin',   dict(metric='plain', backbone_bt=False, protect_trace=True,  skip_whitening=True)),
            ('full_bt',     dict(metric='full',  backbone_bt=True,  protect_trace=True,  skip_whitening=True)),
        ]
        for bname, bkw in bases:
            for pname in props:
                for tname, tkw in truncs:
                    for r in ranks:
                        tag = f'cart77_{bname}_{pname}_{tname}_r{r}'
                        kw = dict(arm_rank=r, back_rank=r, step_fs=8.0, **bkw, **tkw)
                        jobs.append(dict(
                            tag=tag, group='cartesian77', kind='single_exciton',
                            temp_k=77, variant='laser', propagator=pname, kw=kw,
                            save_traj=(r in (6, 8, 12, 16)),
                        ))

    # ------------------------------------------------------------------
    # Group 2: Full 6-tier BT & trace hierarchy across ALL 3 FMO7 cases
    #   3 cases x 6 tiers x 6 ranks = 108 runs (canonical Bargmann D=6 TDVP+CBE)
    # ------------------------------------------------------------------
    if group in ('bt_hierarchy', 'all'):
        cases = [
            ('77K_laser', 77, 'laser'),
            ('77K_E7',    77, 'exciton6'),
            ('300K_laser', 300, 'laser'),
        ]
        tiers = [
            ('plain_nopin',     dict(metric='plain', backbone_bt=False, protect_trace=False, skip_whitening=True)),
            ('plain_pin',       dict(metric='plain', backbone_bt=False, protect_trace=True,  skip_whitening=True)),
            ('local_withW',     dict(metric='local', backbone_bt=False, protect_trace=True,  skip_whitening=False)),
            ('full_noback_noW', dict(metric='full',  backbone_bt=False, protect_trace=True,  skip_whitening=True)),
            ('full_noW',        dict(metric='full',  backbone_bt=True,  protect_trace=True,  skip_whitening=True)),
            ('full_withW',      dict(metric='full',  backbone_bt=True,  protect_trace=True,  skip_whitening=False)),
        ]
        for cname, tk, var in cases:
            for tname, tkw in tiers:
                for r in ranks:
                    tag = f'hier_{cname}_{tname}_r{r}'
                    kw = dict(basis='bargmann', degree=6, arm_rank=r, back_rank=r, step_fs=8.0, **tkw)
                    jobs.append(dict(
                        tag=tag, group='bt_hierarchy', kind='single_exciton',
                        temp_k=tk, variant=var, propagator='tdvp_cbe', kw=kw,
                        save_traj=True,
                    ))

    # ------------------------------------------------------------------
    # Group 3: Convergence (dt, D/nb, dt=4 Pareto, anchors, BT sensitivity)
    # ------------------------------------------------------------------
    if group in ('conv_dt_D_sens', 'all'):
        cases = [
            ('77K_laser', 77, 'laser'),
            ('77K_E7',    77, 'exciton6'),
            ('300K_laser', 300, 'laser'),
        ]
        # 3a. Step size dt in {16, 12, 8, 4, 2, 1} across all 3 cases
        for cname, tk, var in cases:
            for dt, lags in ((16.0, 40), (12.0, 50), (8.0, 75), (4.0, 150), (2.0, 250), (1.0, 400)):
                tag = f'dtconv_{cname}_full_noW_r16_dt{int(dt)}'
                kw = dict(basis='bargmann', degree=6, arm_rank=16, back_rank=16,
                          step_fs=dt, max_lags=lags, metric='full', backbone_bt=True,
                          protect_trace=True, skip_whitening=True)
                jobs.append(dict(tag=tag, group='conv_dt_D_sens', temp_k=tk, variant=var, kw=kw, save_traj=True))

        # 3b. Fine-step dt=4 rank Pareto (so Pareto is not masked by dt=8 Strang floor)
        for cname, tk, var in (('77K_laser', 77, 'laser'), ('300K_laser', 300, 'laser')):
            for tname, tkw in (
                ('plain_nopin', dict(metric='plain', backbone_bt=False, protect_trace=False, skip_whitening=True)),
                ('plain_pin',   dict(metric='plain', backbone_bt=False, protect_trace=True,  skip_whitening=True)),
                ('full_noW',    dict(metric='full',  backbone_bt=True,  protect_trace=True,  skip_whitening=True)),
            ):
                for r in ranks:
                    tag = f'pareto_dt4_{cname}_{tname}_r{r}'
                    kw = dict(basis='bargmann', degree=6, arm_rank=r, back_rank=r,
                              step_fs=4.0, max_lags=150, **tkw)
                    jobs.append(dict(tag=tag, group='conv_dt_D_sens', temp_k=tk, variant=var, kw=kw, save_traj=(r >= 8)))

        # 3c. High-rank converged anchors (especially for 300K where Zenodo BD28 has ~0.010 floor)
        for cname, tk, var in cases:
            for r, dt, lags in ((20, 4.0, 150), (24, 4.0, 150), (16, 2.0, 250)):
                tag = f'anchor_{cname}_full_noW_r{r}_dt{int(dt)}'
                kw = dict(basis='bargmann', degree=6, arm_rank=r, back_rank=r,
                          step_fs=dt, max_lags=lags, metric='full', backbone_bt=True,
                          protect_trace=True, skip_whitening=True)
                jobs.append(dict(tag=tag, group='conv_dt_D_sens', temp_k=tk, variant=var, kw=kw, save_traj=True))

        # 3d. Local cutoff convergence: Bargmann D in {4,6,8}, WH D in {4,6,8}, Fock nb in {4,5,6,7}
        for cname, tk, var in cases:
            for deg in (4, 6, 8):
                tag = f'degconv_{cname}_bargmann_D{deg}_r12'
                kw = dict(basis='bargmann', degree=deg, arm_rank=12, back_rank=12,
                          step_fs=8.0, metric='full', backbone_bt=True, protect_trace=True, skip_whitening=True)
                jobs.append(dict(tag=tag, group='conv_dt_D_sens', temp_k=tk, variant=var, kw=kw, save_traj=False))
        for deg in (4, 6, 8):
            tag = f'degconv_77K_laser_wh_D{deg}_r12'
            kw = dict(basis='wh', degree=deg, arm_rank=12, back_rank=12,
                      step_fs=8.0, metric='full', backbone_bt=True, protect_trace=True, skip_whitening=True)
            jobs.append(dict(tag=tag, group='conv_dt_D_sens', temp_k=77, variant='laser', kw=kw, save_traj=False))
        for nb in (4, 5, 6, 7):
            tag = f'degconv_77K_laser_fock_nb{nb}_r12'
            kw = dict(basis='fock', degree=nb, arm_rank=12, back_rank=12,
                      step_fs=8.0, metric='full', backbone_bt=True, protect_trace=True, skip_whitening=True)
            jobs.append(dict(tag=tag, group='conv_dt_D_sens', temp_k=77, variant='laser', kw=kw, save_traj=False))

        # 3e. BT hyperparameter sensitivity (observables, stop_tol, dual_rank, bundle_rank, dual_guide, 5 seeds)
        for cname, tk, var, r_s in (('77K_laser', 77, 'laser', 8), ('77K_E7', 77, 'exciton6', 8), ('300K_laser', 300, 'laser', 8)):
            base = dict(basis='bargmann', degree=6, arm_rank=r_s, back_rank=r_s,
                        step_fs=8.0, metric='full', backbone_bt=True, protect_trace=True, skip_whitening=True)
            for obs in (1, 2, 4):
                jobs.append(dict(tag=f'sens_{cname}_obs{obs}', group='conv_dt_D_sens', temp_k=tk, variant=var,
                                 kw={**base, 'observables': obs}, save_traj=False))
            for tol in (1e-2, 2e-3, 5e-4):
                jobs.append(dict(tag=f'sens_{cname}_tol{tol:.0e}', group='conv_dt_D_sens', temp_k=tk, variant=var,
                                 kw={**base, 'stop_tol': tol}, save_traj=False))
            for dr in (4, 6, 10):
                jobs.append(dict(tag=f'sens_{cname}_dual{dr}', group='conv_dt_D_sens', temp_k=tk, variant=var,
                                 kw={**base, 'dual_arm_rank': dr, 'dual_back_rank': dr}, save_traj=False))
            for br in (8, 16, 24):
                jobs.append(dict(tag=f'sens_{cname}_bundle{br}', group='conv_dt_D_sens', temp_k=tk, variant=var,
                                 kw={**base, 'bundle_rank': br, 'backbone_bundle_rank': br}, save_traj=False))
            for dg in (False, True):
                jobs.append(dict(tag=f'sens_{cname}_dualguide{int(dg)}', group='conv_dt_D_sens', temp_k=tk, variant=var,
                                 kw={**base, 'dual_guide': dg}, save_traj=False))
            for sd in (0, 1, 2, 3, 4):
                jobs.append(dict(tag=f'sens_{cname}_seed{sd}', group='conv_dt_D_sens', temp_k=tk, variant=var,
                                 kw={**base, 'seed': sd}, save_traj=False))

    # ------------------------------------------------------------------
    # Group 4: 2^7 Full-Space Pauli MPO FMO7 (1-to-1 state space vs CCTEMPO)
    # ------------------------------------------------------------------
    if group in ('fmo7_2n', 'all'):
        for cname, var in (('77K_laser', 'laser'), ('77K_E7', 'exciton6')):
            tiers_2n = [
                ('plain_nopin', dict(metric='plain', backbone_bt=False, protect_trace=False, skip_whitening=True, dual_guide=False)),
                ('plain_pin',   dict(metric='plain', backbone_bt=False, protect_trace=True,  skip_whitening=True, dual_guide=False)),
                ('full_noback', dict(metric='full',  backbone_bt=False, protect_trace=True,  skip_whitening=True, dual_guide=False)),
                ('full_bt',     dict(metric='full',  backbone_bt=True,  protect_trace=True,  skip_whitening=True, dual_guide=False)),
                ('full_dg',     dict(metric='full',  backbone_bt=True,  protect_trace=True,  skip_whitening=True, dual_guide=True)),
            ]
            for tname, tkw in tiers_2n:
                for a_r, b_r in ((4, 8), (6, 12), (8, 16), (8, 24), (12, 24)):
                    tag = f'mb2n_{cname}_{tname}_a{a_r}_b{b_r}_dt8'
                    kw = dict(step_fs=8.0, degree=6, arm_rank=a_r, back_rank=b_r,
                              dual_arm_rank=6, dual_back_rank=12, bundle_rank=16,
                              backbone_bundle_rank=16, k_exp=2, krylov_dim=8,
                              n_substeps=1, max_lags=75, **tkw)
                    jobs.append(dict(
                        tag=tag, group='fmo7_2n', kind='manybody_2n',
                        temp_k=77, variant=var, propagator='tdvp_cbe', kw=kw, save_traj=True,
                    ))

    return jobs


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--group', default='all', choices=['cartesian77', 'bt_hierarchy', 'conv_dt_D_sens', 'fmo7_2n', 'all'])
    p.add_argument('--shard', default='0/1', help='i/N zero-based shard filter for parallel srun')
    p.add_argument('--fmo-root', default='')
    p.add_argument('--out-dir', default='benchmarks/fmo7/results_wave1')
    p.add_argument('--no-skip', action='store_true')
    p.add_argument('--list-only', action='store_true')
    args = p.parse_args()

    fmo_root = Path(args.fmo_root) if args.fmo_root else default_fmo_root()
    out_dir = Path(args.out_dir)
    all_jobs = build_jobs(args.group)
    s_idx, s_tot = (int(x) for x in args.shard.split('/'))
    my_jobs = [j for i, j in enumerate(all_jobs) if i % s_tot == s_idx]

    print(f'=== FMO7 Wave 1 | group={args.group} | shard={s_idx}/{s_tot} ({len(my_jobs)}/{len(all_jobs)} runs) ===', flush=True)
    if args.list_only:
        for j in my_jobs:
            print(' ', j['tag'])
        return

    for job in my_jobs:
        run_job(fmo_root, out_dir, job, skip_existing=not args.no_skip)


if __name__ == '__main__':
    main()
