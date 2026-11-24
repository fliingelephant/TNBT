"""System-size scaling benchmark (N = 4..48 sites) for tnbt.

Runs a single isolated (N, geometry, metric, ranks) configuration per process so
that peak memory (MaxRSS), FLOPs, and wall time are cleanly measured per N.

Geometries (alternating site energies 0 / +100 cm^-1, center-site initial state,
shared 31-mode damped FMO 77 K bath on every site, t_max = 1000 fs):
  - chain  : nearest-neighbor V1=80 cm^-1 + next-nearest-neighbor V2=15 cm^-1 (exact MPO rank 2)
  - ring   : periodic wrap-around V1=80, V2=15 (exact constant MPO rank 4)
  - dipolar: dense all-to-all dipolar V_ij = 100 / |i - j|^3 (SVD-compressed MPO)
"""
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

import tnbt
from tnbt import tdvp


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


def build_hamiltonian(n_sites, geometry='chain'):
    h = np.zeros((n_sites, n_sites), dtype=np.float64)
    for i in range(n_sites):
        h[i, i] = 100.0 if (i % 2 == 1) else 0.0
    if geometry == 'chain':
        for i in range(n_sites - 1):
            h[i, i + 1] = h[i + 1, i] = 80.0
        for i in range(n_sites - 2):
            h[i, i + 2] = h[i + 2, i] = 15.0
    elif geometry == 'ring':
        for i in range(n_sites):
            j1 = (i + 1) % n_sites
            h[i, j1] = h[j1, i] = 80.0
            if n_sites > 4:
                j2 = (i + 2) % n_sites
                h[i, j2] = h[j2, i] = 15.0
    elif geometry == 'dipolar':
        for i in range(n_sites):
            for j in range(i + 1, n_sites):
                v = 100.0 / ((j - i) ** 3)
                h[i, j] = h[j, i] = v
    else:
        raise ValueError(f'Unknown geometry: {geometry}')
    return h


def load_scaling_case(fmo_root, n_sites, geometry='chain', temp_k=77, t_max=1000.0, dt_out=8.0):
    raw = json.loads((fmo_root / f'cases/dev/fmo7_{temp_k}K_1000fs.json').read_text())
    h = build_hamiltonian(n_sites, geometry=geometry)
    rho0 = np.zeros((n_sites, n_sites), dtype=np.complex128)
    init = n_sites // 2
    rho0[init, init] = 1.0
    return dict(hamiltonian=h, rho0=rho0, bath=raw['bath'], dt_out=dt_out, t_max=t_max)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n-sites', type=int, required=True)
    parser.add_argument('--geometry', default='chain', choices=['chain', 'ring', 'dipolar'])
    parser.add_argument('--temp', type=int, default=77, choices=[77, 300])
    parser.add_argument('--t-max', type=float, default=1000.0)
    parser.add_argument('--dt-out', type=float, default=8.0)
    parser.add_argument('--step-fs', type=float, default=8.0)
    parser.add_argument('--arm-rank', type=int, default=8)
    parser.add_argument('--back-rank', type=int, default=12)
    parser.add_argument('--metric', default='full', choices=['plain', 'local', 'full'])
    parser.add_argument('--backbone-bt', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--max-lags', type=int, default=75)
    parser.add_argument('--fmo-root', default='')
    parser.add_argument('--save', default='')
    args = parser.parse_args()

    fmo_root = Path(args.fmo_root) if args.fmo_root else default_fmo_root()
    case = load_scaling_case(
        fmo_root, args.n_sites, geometry=args.geometry, temp_k=args.temp,
        t_max=args.t_max, dt_out=args.dt_out,
    )
    mpo = tdvp.build_mpo(case['hamiltonian'])
    mpo_rank = max((max(v.shape) for w in mpo for v in w.values()), default=1)

    if flops is not None:
        flops.TOTAL[0] = 0.0
    t0 = time.perf_counter()
    times, rhos, info = tnbt.solve(
        case,
        step_fs=args.step_fs,
        arm_rank=args.arm_rank,
        back_rank=args.back_rank,
        metric=args.metric,
        backbone_bt=args.backbone_bt,
        max_lags=args.max_lags,
    )
    wall = time.perf_counter() - t0
    flops_t = float(flops.TOTAL[0] / 1e12) if flops is not None else float('nan')
    rss_mb = max_rss_mb()

    pops = np.diagonal(rhos, axis1=1, axis2=2).real
    tr_err = float(np.max(np.abs(pops.sum(axis=1) - 1.0)))
    herm_err = float(np.max(np.abs(rhos - np.swapaxes(rhos.conj(), 1, 2))))
    init = args.n_sites // 2
    p_init_end = float(pops[-1, init])
    spread = float(np.sqrt(np.sum(pops[-1] * ((np.arange(args.n_sites) - init) ** 2))))

    meta = dict(
        n_sites=args.n_sites,
        geometry=args.geometry,
        temp_k=args.temp,
        mpo_rank=int(mpo_rank),
        n_modes_per_site=int(len(case['bath']['freq'])),
        t_max=args.t_max,
        step_fs=args.step_fs,
        arm_rank=args.arm_rank,
        back_rank=args.back_rank,
        metric=args.metric,
        backbone_bt=args.backbone_bt,
        flops_T=flops_t,
        flops_per_site_G=flops_t * 1e3 / args.n_sites,
        wall=wall,
        max_rss_mb=rss_mb,
        tr_err=tr_err,
        herm_err=herm_err,
        p_init_end=p_init_end,
        rms_spread_end=spread,
        info=info,
    )
    print(
        f'N={args.n_sites:2d} {args.geometry:7s} rH={mpo_rank} {args.metric:5s} '
        f'bb={int(args.backbone_bt)} ({args.arm_rank:2d},{args.back_rank:2d}) dt={args.step_fs:3.0f} | '
        f'flops={flops_t:7.3f}T ({meta["flops_per_site_G"]:6.2f}G/site) | wall={wall:6.1f}s | '
        f'rss={rss_mb:6.0f}MB | tr={tr_err:7.1e} | spread={spread:.2f} | lags={info.get("lags_used")}',
        flush=True,
    )
    if args.save:
        out = Path(args.save)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, times=times, rhos=rhos, pops=pops, meta=json.dumps(meta))
        out.with_suffix('.json').write_text(json.dumps(meta, indent=2))


if __name__ == '__main__':
    main()
