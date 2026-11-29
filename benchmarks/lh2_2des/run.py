"""CLI runner for 27-site Rps. acidophila LH2 (PDB 1NKZ) Linear Absorption & Full 2DES."""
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
from benchmarks.lh2_2des import models


def _zipper_permutation():
    """Fold 9-unit LH2 ring (beta, alpha, B800) in zipper order so ring closure & B800-B850 are local!"""
    # Original order: 0..17 = B850 (unit u has 2*u, 2*u+1), 18..26 = B800 (unit u has 18+u)
    unit_order = [0, 8, 1, 7, 2, 6, 3, 5, 4]
    perm = []
    for u in unit_order:
        perm.extend([2 * u, 2 * u + 1, 18 + u])
    return np.array(perm, dtype=np.int64)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', default='2des', choices=['linear', '2des'])
    p.add_argument('--temp-k', type=float, default=293.0)
    p.add_argument('--t1', type=float, default=160.0)
    p.add_argument('--t3', type=float, default=160.0)
    p.add_argument('--t2-list', default='0,100,200,500,1000')
    p.add_argument('--dt', type=float, default=4.0)
    p.add_argument('--sample-stride', type=int, default=2)
    p.add_argument('--pol-idx', type=int, choices=range(-1, 10), default=0,
                   help='Fixed dodecahedral projection, or -1 for the isotropic parallel response')
    p.add_argument('--top-vib', type=int, default=50)
    p.add_argument('--vib-gamma', type=float, default=0.0)
    p.add_argument('--degree', type=int, default=6)
    p.add_argument('--arm-rank', type=int, default=8)
    p.add_argument('--back-rank', type=int, default=8)
    p.add_argument('--bundle-rank', type=int, default=12)
    p.add_argument('--observability', '--metric', default='full', choices=['none', 'trace_only', 'full', 'plain'],
                   help='The historical plain option selects trace_only')
    p.add_argument('--basis', default='bargmann', choices=['bargmann', 'wh', 'fock'])
    p.add_argument('--backbone-bt', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--dual-iters', '--dual-bt', type=int, default=1)
    p.add_argument('--sigma-b850', type=float, default=0.0)
    p.add_argument('--sigma-b800', type=float, default=0.0)
    p.add_argument('--disorder-seed', type=int, default=-1)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    observability = 'trace_only' if args.observability == 'plain' else args.observability
    rss_divisor = 1024.0 ** (2 if sys.platform == 'darwin' else 1)

    h_raw, mu_raw, baths_raw, diag = models.lh2_hamiltonian_for_temp(
        args.temp_k, add_reorg=True, top_vib=args.top_vib, vib_gamma=args.vib_gamma,
        sigma_b850=args.sigma_b850, sigma_b800=args.sigma_b800, seed=args.disorder_seed,
    )
    # Apply local zipper ring permutation (exact unitary similarity — identical observables, ~2x less entanglement!)
    perm = _zipper_permutation()
    h = h_raw[np.ix_(perm, perm)]
    mu_vecs = mu_raw[perm]
    baths = [baths_raw[i] for i in perm]
    frame_freq = 12050.0  # centered right between B850 (~11600) and B800 (~12460)
    meta = dict(mode=args.mode, temp_k=args.temp_k, basis=args.basis, metric=args.observability,
                observability=observability, degree=args.degree, arm_rank=args.arm_rank, back_rank=args.back_rank,
                bundle_rank=args.bundle_rank, dt=args.dt, top_vib=args.top_vib, vib_gamma=args.vib_gamma,
                sigma_b850=args.sigma_b850, sigma_b800=args.sigma_b800, disorder_seed=args.disorder_seed, bath_diag=diag)

    if flops is not None:
        flops.TOTAL[0] = 0.0
    t0 = time.perf_counter()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    if args.mode == 'linear':
        n_steps = int(round(args.t1 / args.dt))
        times, corr, w_ref = spectroscopy.isotropic_linear(
            h, baths, mu_vecs, n_steps, args.dt,
            degree=args.degree, arm_rank=args.arm_rank, back_rank=args.back_rank,
            frame_freq=frame_freq, observability=observability, bundle_rank=args.bundle_rank, basis=args.basis,
        )
        wall = time.perf_counter() - t0
        flops_t = None if flops is None else float(flops.TOTAL[0] / 1e12)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_mb = rss / rss_divisor
        meta.update(wall_s=wall, flops_T=flops_t, rss_mb=rss_mb)
        np.savez(out, times=times, corr=corr, w_ref=w_ref, meta=json.dumps(meta))
        print(f'DONE lh2 linear T={args.temp_k}K -> {out} | wall={wall:.1f}s flops={flops_t}T rss={rss_mb:.0f}MB', flush=True)
        return

    n1 = int(round(args.t1 / args.dt))
    n3 = int(round(args.t3 / args.dt))
    t2_fs = [float(x) for x in args.t2_list.split(',')]
    t2_steps = [int(round(x / args.dt)) for x in t2_fs]
    n2 = max(t2_steps)
    kw = dict(
        degree=args.degree, arm_rank=args.arm_rank, back_rank=args.back_rank,
        bundle_rank=args.bundle_rank, observability=observability, backbone_bt=args.backbone_bt, basis=args.basis,
        dual_iters=args.dual_iters, frame_freq=frame_freq, t2_save=t2_steps, sample_stride=args.sample_stride,
    )
    if args.pol_idx < 0:
        t1, t2, t3, res, w_ref = spectroscopy.isotropic_2des(h, baths, mu_vecs, n1, n2, n3, args.dt, **kw)
    else:
        mu = mu_vecs @ spectroscopy.DODECAHEDRON_POLARIZATIONS[args.pol_idx]
        t1, t2, t3, res, w_ref = spectroscopy.solve_2des(h, baths, mu, n1, n2, n3, args.dt, **kw)

    w1, w3, s_abs, _, _ = spectroscopy.spectrum_2des(t1, t3, res, w_ref=w_ref, pad_factor=4)
    wall = time.perf_counter() - t0
    flops_t = None if flops is None else float(flops.TOTAL[0] / 1e12)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mb = rss / rss_divisor
    meta.update(pol_idx=args.pol_idx, dual_iters=args.dual_iters, dual_bt=bool(args.dual_iters),
                backbone_bt=args.backbone_bt, stride=args.sample_stride, wall_s=wall, flops_T=flops_t, rss_mb=rss_mb)
    np.savez(out, t1=t1, t2=t2, t3=t3, w1=w1, w3=w3, s_abs=s_abs, w_ref=w_ref, meta=json.dumps(meta), **res)
    print(f'DONE lh2 2des T={args.temp_k}K pol={args.pol_idx} ({observability} a={args.arm_rank} b={args.back_rank}) -> {out} | '
          f'wall={wall:.1f}s flops={flops_t}T rss={rss_mb:.0f}MB', flush=True)


if __name__ == '__main__':
    main()
