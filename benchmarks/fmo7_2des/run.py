"""3-Layer FMO7 2DES Verification & Benchmark Runner (HEOM + DAMPF Dimer + Full 7-site 77 K)."""
import argparse
import json
import resource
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

from tnbt import spectroscopy
from benchmarks.fmo7_2des import heom_exact, models


def _max_rss_mb():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024.0 * 1024.0) if sys.platform == 'darwin' else rss / 1024.0


def _save_run(out_path, t1, t2, t3, responses, w_ref, meta, pad_factor=4, gamma_fs=0.0):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w1, w3, s_abs, _, _ = spectroscopy.spectrum_2des(
        t1, t3, responses, w_ref=w_ref, pad_factor=pad_factor, gamma_fs=gamma_fs,
    )
    payload = dict(
        t1=t1, t2=t2, t3=t3, w1=w1, w3=w3, s_abs=s_abs, w_ref=np.asarray(w_ref),
        meta=json.dumps(meta),
    )
    for k, v in responses.items():
        payload[k] = v
    np.savez_compressed(out_path, **payload)
    out_path.with_suffix('.json').write_text(json.dumps(meta, indent=2) + '\n')


def _pol_list(pol_idx):
    if pol_idx >= 0:
        return [(pol_idx, spectroscopy.DODECAHEDRON_POLARIZATIONS[pol_idx])]
    return list(enumerate(spectroscopy.DODECAHEDRON_POLARIZATIONS))


def run_polarizations(fn, dipole_vecs, pol_idx):
    pols = _pol_list(pol_idx)
    weight = 1.0 if pol_idx >= 0 else 1.0 / len(pols)
    acc = None
    for _, e_vec in pols:
        mu = dipole_vecs @ e_vec
        t1, t2, t3, res, w_ref = fn(mu)
        if acc is None:
            acc = {k: v * weight for k, v in res.items()}
        else:
            for k in acc:
                acc[k] += res[k] * weight
    return t1, t2, t3, acc, w_ref


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', required=True,
                   choices=['l1_biexciton', 'l1_fmo7_1mode', 'l1_fmo7_debye', 'l2_dimer_77k', 'l3_fmo7_77k', 'l3_fmo8_77k', 'l3_fmo8_higgins_verbatim'])
    p.add_argument('--solver', default='tnbt', choices=['tnbt', 'heom'])
    p.add_argument('--metric', default='full', choices=['plain', 'local', 'full'])
    p.add_argument('--backbone-bt', type=int, default=1)
    p.add_argument('--dual-bt', type=int, default=1)
    p.add_argument('--t1-batch-size', type=int, default=16)
    p.add_argument('--arm-rank', type=int, default=12)
    p.add_argument('--back-rank', type=int, default=12)
    p.add_argument('--bundle-rank', type=int, default=16)
    p.add_argument('--degree', type=int, default=6)
    p.add_argument('--dt', type=float, default=5.0)
    p.add_argument('--sample-stride', type=int, default=2)
    p.add_argument('--t1-max', type=float, default=0.0)
    p.add_argument('--t3-max', type=float, default=0.0)
    p.add_argument('--t2-list', default='')
    p.add_argument('--heom-depth', type=int, default=5)
    p.add_argument('--heom-mats', type=int, default=0)
    p.add_argument('--heom-term', type=int, default=1)
    p.add_argument('--heom-nsub', type=int, default=2)
    p.add_argument('--pol-idx', type=int, default=-1)
    p.add_argument('--sigma-cm', type=float, default=0.0, help='Gaussian disorder sigma (cm^-1); <0 uses Higgins 2021 site-specific FWHM 125/75')
    p.add_argument('--disorder-seed', type=int, default=-1)
    p.add_argument('--out', required=True)
    args = p.parse_args()

    if flops is not None:
        flops.TOTAL[0] = 0.0
    t0 = time.perf_counter()
    fit_diag = None
    stride = max(1, int(args.sample_stride))

    tnbt_kw = dict(
        degree=args.degree, arm_rank=args.arm_rank, back_rank=args.back_rank,
        bundle_rank=args.bundle_rank, metric=args.metric, backbone_bt=bool(args.backbone_bt),
        dual_bt=bool(args.dual_bt), sample_stride=stride, t1_batch_size=args.t1_batch_size,
    )

    if args.mode == 'l1_biexciton':
        t1_max = args.t1_max or 500.0
        t3_max = args.t3_max or 500.0
        t2_fs = [float(x) for x in (args.t2_list or '0,50,100,150,200').split(',')]
        h = models.BIEXCITON_H
        mu = models.BIEXCITON_MU
        if args.solver == 'heom':
            dt_g = args.dt * stride
            n1, n3 = int(round(t1_max / dt_g)), int(round(t3_max / dt_g))
            t2_save = [int(round(t / dt_g)) for t in t2_fs]
            poles = heom_exact.debye_poles(50.0, 300.0, 300.0, n_matsubara=args.heom_mats, terminator=bool(args.heom_term))
            t1, t2, t3, res, w_ref = heom_exact.response_2des_heom(
                h, poles, mu, n1, max(t2_save), n3, dt_g, depth=args.heom_depth,
                n_sub=args.heom_nsub, frame_freq=0.0, t2_save=t2_save,
            )
        else:
            n1, n3 = int(round(t1_max / args.dt)), int(round(t3_max / args.dt))
            t2_save = [int(round(t / args.dt)) for t in t2_fs]
            bath, fit_diag = models.fit_debye_cptp(50.0, 300.0, 300.0, uv_cut=2000.0, t_max=max(t1_max, t3_max) + 100.0)
            t1, t2, t3, res, w_ref = spectroscopy.response_2des(
                h, bath, mu, n1, max(t2_save), n3, args.dt, frame_freq=0.0, t2_save=t2_save, **tnbt_kw,
            )

    elif args.mode == 'l1_fmo7_1mode':
        t1_max = args.t1_max or 350.0
        t3_max = args.t3_max or 350.0
        t2_fs = [float(x) for x in (args.t2_list or '0,200,600').split(',')]
        h = models.FMO7_H
        bath = models.FMO7_BATH_1MODE_300K
        if args.solver == 'heom':
            dt_g = args.dt * stride
            n1, n3 = int(round(t1_max / dt_g)), int(round(t3_max / dt_g))
            t2_save = [int(round(t / dt_g)) for t in t2_fs]
            poles = heom_exact.lorentzian_poles(bath['freq'], bath['rate'], bath['hr'], bath['temp'])
            sys_h = heom_exact.prepare_heom_system(h, poles, dt_g, depth=args.heom_depth, n_sub=args.heom_nsub)
            fn = lambda mu: heom_exact.response_2des_heom(
                h, poles, mu, n1, max(t2_save), n3, dt_g, t2_save=t2_save, prebuilt=sys_h,
            )
        else:
            n1, n3 = int(round(t1_max / args.dt)), int(round(t3_max / args.dt))
            t2_save = [int(round(t / args.dt)) for t in t2_fs]
            fn = lambda mu: spectroscopy.response_2des(
                h, bath, mu, n1, max(t2_save), n3, args.dt, t2_save=t2_save, **tnbt_kw,
            )
        t1, t2, t3, res, w_ref = run_polarizations(fn, models.FMO7_DIPOLES, args.pol_idx)

    elif args.mode == 'l1_fmo7_debye':
        t1_max = args.t1_max or 500.0
        t3_max = args.t3_max or 500.0
        t2_fs = [float(x) for x in (args.t2_list or '0,200,400,600').split(',')]
        h = models.FMO7_H
        if args.solver == 'heom':
            dt_g = args.dt * stride
            n1, n3 = int(round(t1_max / dt_g)), int(round(t3_max / dt_g))
            t2_save = [int(round(t / dt_g)) for t in t2_fs]
            poles = heom_exact.debye_poles(35.0, 106.0, 300.0, n_matsubara=args.heom_mats, terminator=bool(args.heom_term))
            sys_h = heom_exact.prepare_heom_system(h, poles, dt_g, depth=args.heom_depth, n_sub=args.heom_nsub)
            fn = lambda mu: heom_exact.response_2des_heom(
                h, poles, mu, n1, max(t2_save), n3, dt_g, t2_save=t2_save, prebuilt=sys_h,
            )
        else:
            n1, n3 = int(round(t1_max / args.dt)), int(round(t3_max / args.dt))
            t2_save = [int(round(t / args.dt)) for t in t2_fs]
            bath, fit_diag = models.fit_debye_cptp(35.0, 106.0, 300.0, uv_cut=2000.0, t_max=max(t1_max, t3_max) + 100.0)
            fn = lambda mu: spectroscopy.response_2des(
                h, bath, mu, n1, max(t2_save), n3, args.dt, t2_save=t2_save, **tnbt_kw,
            )
        t1, t2, t3, res, w_ref = run_polarizations(fn, models.FMO7_DIPOLES, args.pol_idx)

    elif args.mode == 'l2_dimer_77k':
        t1_max = args.t1_max or 400.0
        t3_max = args.t3_max or 400.0
        t2_fs = [float(x) for x in (args.t2_list or '0,100,200,400,600').split(',')]
        n1, n3 = int(round(t1_max / args.dt)), int(round(t3_max / args.dt))
        t2_save = [int(round(t / args.dt)) for t in t2_fs]
        h = models.FMO7_H[:2, :2]
        vecs = models.FMO7_DIPOLES[:2]
        bath = models.FMO7_BATH_77K_31L
        fn = lambda mu: spectroscopy.response_2des(
            h, bath, mu, n1, max(t2_save), n3, args.dt, t2_save=t2_save, **tnbt_kw,
        )
        t1, t2, t3, res, w_ref = run_polarizations(fn, vecs, args.pol_idx)

    elif args.mode in ('l3_fmo7_77k', 'l3_fmo8_77k', 'l3_fmo8_higgins_verbatim'):
        t1_max = args.t1_max or 320.0
        t3_max = args.t3_max or 320.0
        t2_fs = [float(x) for x in (args.t2_list or '0,100,200,400,600').split(',')]
        n1, n3 = int(round(t1_max / args.dt)), int(round(t3_max / args.dt))
        t2_save = [int(round(t / args.dt)) for t in t2_fs]
        is8 = args.mode in ('l3_fmo8_77k', 'l3_fmo8_higgins_verbatim')
        h_base = models.FMO8_HIGGINS_H if is8 else models.FMO7_H
        vecs = models.FMO8_HIGGINS_DIPOLES if is8 else models.FMO7_DIPOLES
        sig_def = models.FMO8_HIGGINS_SIGMA if is8 else models.FMO7_HIGGINS_SIGMA
        sig = sig_def if args.sigma_cm < 0 else args.sigma_cm
        h = models.disorder_hamiltonian(h_base, sigma_cm=sig, seed=args.disorder_seed)
        if args.mode == 'l3_fmo8_higgins_verbatim':
            bath, fit_diag = models.fmo8_higgins_verbatim_baths(temp_k=77.0, t_max=max(t1_max, t3_max) + 280.0)
        else:
            bath = models.FMO7_BATH_77K_31L
        fn = lambda mu: spectroscopy.response_2des(
            h, bath, mu, n1, max(t2_save), n3, args.dt, t2_save=t2_save, **tnbt_kw,
        )
        t1, t2, t3, res, w_ref = run_polarizations(fn, vecs, args.pol_idx)

    wall = time.perf_counter() - t0
    flops_T = None if flops is None else float(flops.TOTAL[0] / 1e12)
    meta = dict(
        mode=args.mode, solver=args.solver, metric=args.metric, backbone_bt=bool(args.backbone_bt),
        dual_bt=bool(args.dual_bt), t1_batch_size=args.t1_batch_size,
        arm_rank=args.arm_rank, back_rank=args.back_rank, bundle_rank=args.bundle_rank,
        degree=args.degree, dt=args.dt, sample_stride=stride,
        t1_max=float(t1[-1]), t2_list=[float(x) for x in t2], t3_max=float(t3[-1]),
        pol_idx=args.pol_idx, sigma_cm=args.sigma_cm, disorder_seed=args.disorder_seed,
        heom_depth=args.heom_depth, heom_mats=args.heom_mats, heom_term=bool(args.heom_term),
        wall_s=wall, flops_T=flops_T, max_rss_mb=_max_rss_mb(), fit_diag=fit_diag,
    )
    _save_run(args.out, t1, t2, t3, res, w_ref, meta)
    print(f'DONE {args.mode} ({args.solver}) -> {args.out} | wall={wall:.1f}s | flops={flops_T} T | rss={meta["max_rss_mb"]:.0f} MB',
          flush=True)


if __name__ == '__main__':
    main()
