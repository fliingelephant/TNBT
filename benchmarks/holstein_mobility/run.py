"""CLI runner for 1D Damped Holstein Organic Semiconductor Mobility benchmark."""
import argparse
import json
import resource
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

from benchmarks.holstein_mobility import kubo


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n-sites', type=int, default=15)
    p.add_argument('--periodic', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--w0', type=float, default=1.0 / 3.0)
    p.add_argument('--lam-h', type=float, default=0.5)
    p.add_argument('--gamma-over-w0', type=float, default=0.5)
    p.add_argument('--temp', type=float, default=1.0)
    p.add_argument('--match-var', action='store_true')
    p.add_argument('--bath-mode', default='pm', choices=['pm', 'thermal', 'mitric11'])
    p.add_argument('--basis', default='bargmann', choices=['bargmann', 'wh'])
    p.add_argument('--t-eq', type=float, default=12.0)
    p.add_argument('--t-max', type=float, default=20.0)
    p.add_argument('--dt', type=float, default=0.1)
    p.add_argument('--degree', type=int, default=8)
    p.add_argument('--alpha-cap', type=float, default=1.8)
    p.add_argument('--arm-rank', type=int, default=8)
    p.add_argument('--back-rank', type=int, default=12)
    p.add_argument('--bundle-rank', type=int, default=12)
    p.add_argument('--metric', default='full', choices=['plain', 'local', 'full'])
    p.add_argument('--backbone-bt', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--q-samples', type=int, default=24)
    p.add_argument('--out', required=True)
    args = p.parse_args()

    if args.bath_mode == 'mitric11':
        bath, diag = kubo.load_mitric_fig1_bath(
            args.gamma_over_w0, args.temp, t_max=max(args.t_max, args.t_eq), alpha_cap=args.alpha_cap,
        )
    elif args.bath_mode == 'thermal':
        bath, diag = kubo.fit_brownian_thermal_star(
            args.w0, args.lam_h, args.gamma_over_w0, args.temp,
            t_max=max(args.t_max, args.t_eq), alpha_cap=args.alpha_cap,
            match_disorder_variance=args.match_var,
        )
    else:
        bath, diag = kubo.fit_brownian_cptp(
            args.w0, args.lam_h, args.gamma_over_w0, args.temp,
            t_max=max(args.t_max, args.t_eq), alpha_cap=args.alpha_cap,
            match_disorder_variance=args.match_var,
        )
    if flops is not None:
        flops.TOTAL[0] = 0.0
    t0 = time.perf_counter()
    res = kubo.compute_kubo_cjj(
        args.n_sites, bath, temp=args.temp, periodic=args.periodic,
        t_eq=args.t_eq, t_max=args.t_max, dt=args.dt, degree=args.degree,
        arm_rank=args.arm_rank, back_rank=args.back_rank, bundle_rank=args.bundle_rank,
        metric=args.metric, backbone_bt=args.backbone_bt, q_samples=args.q_samples,
        basis=args.basis,
    )
    wall = time.perf_counter() - t0
    flops_t = None if flops is None else float(flops.TOTAL[0] / 1e12)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mb = rss / (1024.0 * 1024.0) if rss > 10**7 else rss / 1024.0

    w_grid, mu_w = kubo.dynamical_mobility(res['times'], res['c_jj'], args.temp)
    meta = dict(
        n_sites=args.n_sites, periodic=args.periodic, w0=args.w0, lam_h=args.lam_h,
        gamma_over_w0=args.gamma_over_w0, temp=args.temp, match_var=args.match_var,
        t_eq=args.t_eq, t_max=args.t_max, dt=args.dt, degree=args.degree,
        basis=args.basis, bath_mode=args.bath_mode,
        arm_rank=args.arm_rank, back_rank=args.back_rank, metric=args.metric,
        backbone_bt=args.backbone_bt, bath_diag=diag, wall_s=wall,
        flops_T=flops_t, rss_mb=rss_mb,
        he_eq=float(res['eq_he'][-1]), tr_eq=float(res['eq_tr'][-1]),
        c0=float(res['c_jj'][0].real), d_max=float(np.max(res['d_t'])),
        d_end=float(res['d_t'][-1]), mu_dc=float(mu_w[0]),
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        times=res['times'], c_jj=res['c_jj'], d_t=res['d_t'],
        w_grid=w_grid, mu_w=mu_w,
        eq_times=res['eq_times'], eq_he=res['eq_he'], eq_tr=res['eq_tr'],
        meta=json.dumps(meta),
    )
    print(
        f'DONE holstein N={args.n_sites} w0={args.w0:.3f} lh={args.lam_h} g/w0={args.gamma_over_w0} '
        f'T={args.temp} ({args.metric} a={args.arm_rank} b={args.back_rank}) -> {out} | '
        f'<He>={meta["he_eq"]:.4f} tr={meta["tr_eq"]:.5f} C(0)={meta["c0"]:.4f} '
        f'Dmax={meta["d_max"]:.4f} Dend={meta["d_end"]:.4f} mu0={meta["mu_dc"]:.4f} | '
        f'wall={wall:.1f}s flops={flops_t}T rss={rss_mb:.0f}MB',
        flush=True,
    )


if __name__ == '__main__':
    main()
