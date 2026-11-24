"""Audited DAMPF (Lorenzoni et al. 2025, Zenodo 16894519) FMO7 77K Pareto runner.

1. First runs an exact 10-step `lapack` audit at archive settings (BD=27, NB=10/4, dt=1 fs)
   against frozen Zenodo `rhotel_BD_27_dt_1.0_NB_10.npy` to verify faithful implementation.
2. Then sweeps unmodified DAMPF bond dimensions BD in {4, 6, 8, 10, 12, 16} to full 1000 fs
   using `bench.flops` exact XLA FLOPs + exact max_rho vs Zenodo BD35.
"""
import argparse
import gc
import io
import json
import resource
import sys
import time
import zipfile
from pathlib import Path

import jax
import numpy as np

jax.config.update('jax_enable_x64', True)

import os

FMO_ROOT = Path(os.environ.get('FMO_ROOT', '/hpc2hdd/home/hzhou361/autoresearch/FMO'))
if not FMO_ROOT.exists():
    for _cand in (
        Path('/data/user/hzhou361/projects/FMO'),
        Path('/Users/zhou/autoresearch/FMO'),
    ):
        if _cand.exists():
            FMO_ROOT = _cand
            break
sys.path.insert(0, str(FMO_ROOT))
sys.path.insert(0, str(FMO_ROOT / 'baselines/dampf_jax'))

from bench import flops
flops.install()

from dampf_jax.evolve import Simulator
from dampf_jax.model import fmo_77k


def max_rss_mb():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024.0 * 1024.0) if sys.platform == 'darwin' else rss / 1024.0


def load_zenodo_ref(name='BD35'):
    if name == 'BD35':
        return np.load(FMO_ROOT / 'refs/bench/fmo7_77K_1000fs.npz')['rho']
    p = FMO_ROOT / 'refs/zenodo_16894519/extracted/DAMPF_FMO_EET_77K/output_data/rhotel_BD_27_dt_1.0_NB_10.npy'
    if p.exists():
        return np.load(p)
    with zipfile.ZipFile(FMO_ROOT / 'refs/zenodo_16894519/DAMPF_FMO_EET_77K.zip') as zf:
        return np.load(io.BytesIO(zf.read('DAMPF_FMO_EET_77K/output_data/rhotel_BD_27_dt_1.0_NB_10.npy')))


def run_dampf(out_dir, tag, *, chi, nb_hi=10, nb_lo=4, dt_fs=1.0, n_steps=1000,
              kernels='lapack', execution='batched', workers=8, ref_name='BD35', skip_existing=True):
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f'{tag}.json'
    npz_path = out_dir / f'{tag}.npz'
    if skip_existing and json_path.exists():
        print(f'[SKIP] {tag}', flush=True)
        return json.loads(json_path.read_text())

    base = fmo_77k(chi=chi, dt_fs=dt_fs)
    q = len(base.freq)
    nb_tuple = tuple([nb_hi] * 4 + [nb_lo] * (q - 4))
    from dataclasses import replace
    model = replace(base, nb=nb_tuple, t_end_fs=dt_fs * n_steps)

    flops.TOTAL[0] = 0.0
    t0 = time.perf_counter()
    sim = Simulator(model, kernels=kernels, workers=workers, execution=execution)
    sim.compile(sim.initial())
    t_compile = time.perf_counter() - t0
    flops_setup = float(flops.TOTAL[0] / 1e12)
    print(f'[COMPILED] {tag} backend={jax.default_backend()} ({t_compile:.1f}s, {flops_setup:.3f}T)', flush=True)

    flops.TOTAL[0] = 0.0
    t1 = time.perf_counter()
    _, rhos_list = sim.run(n_steps)
    wall_exec = time.perf_counter() - t1
    flops_exec = float(flops.TOTAL[0] / 1e12)
    flops_total = flops_setup + flops_exec

    rhos = np.stack([np.asarray(r) for r in rhos_list])
    # Note: Zenodo archive stores t=0 unnormalized (tr~1.86); bench/fmo7_77K_1000fs.npz has normalized rho[0]
    ref_full = load_zenodo_ref(ref_name)
    times = np.arange(len(rhos), dtype=np.float64) * dt_fs
    idx = np.rint(times).astype(int)
    ref = ref_full[idx]
    if ref_name == 'BD35':
        # Compare t >= 1 fs (or normalized t=0)
        rhos_cmp = rhos.copy()
        rhos_cmp[0] = rhos_cmp[0] / np.trace(rhos_cmp[0])
    else:
        rhos_cmp = rhos

    errs = np.max(np.abs(rhos_cmp - ref), axis=(1, 2))
    pops = np.diagonal(rhos_cmp, axis1=1, axis2=2).real
    ref_pops = np.diagonal(ref, axis1=1, axis2=2).real
    pop_errs = np.max(np.abs(pops - ref_pops), axis=1)
    bad = np.where(errs > 0.01)[0]
    reach = float(times[bad[0] - 1]) if len(bad) and bad[0] > 0 else (0.0 if len(bad) else float(times[-1]))
    tr_err = float(np.max(np.abs(np.trace(rhos_cmp[1:], axis1=1, axis2=2) - 1.0))) if len(rhos_cmp) > 1 else 0.0

    rec = dict(
        tag=tag,
        solver='DAMPF_JAX',
        chi=chi,
        nb_hi=nb_hi,
        nb_lo=nb_lo,
        dt_fs=dt_fs,
        n_steps=n_steps,
        kernels=kernels,
        execution=execution,
        backend=jax.default_backend(),
        ref_name=ref_name,
        reach=reach,
        max_rho=float(np.max(errs)),
        max_rho_post0=float(np.max(errs[1:])) if len(errs) > 1 else float(errs[0]),
        max_pop=float(np.max(pop_errs)),
        rms_rho=float(np.sqrt(np.mean(np.abs(rhos_cmp - ref) ** 2))),
        tr_err=tr_err,
        flops_total_T=flops_total,
        flops_setup_T=flops_setup,
        flops_exec_T=flops_exec,
        wall_compile_s=t_compile,
        wall_exec_s=wall_exec,
        max_rss_mb=max_rss_mb(),
    )
    print(
        f"{tag:36s} | rho={rec['max_rho']:9.2e} | pop={rec['max_pop']:8.5f} | "
        f"reach={reach:6.1f} | flops={flops_total:8.2f}T | wall={wall_exec:7.1f}s | rss={rec['max_rss_mb']:.0f}MB",
        flush=True,
    )
    json_path.write_text(json.dumps(rec, indent=2) + '\n')
    np.savez_compressed(npz_path, times=times, rhos=rhos_cmp, meta=json.dumps(rec))
    jax.clear_caches()
    gc.collect()
    return rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', default='pareto', choices=['audit', 'audit_lapack', 'audit_env', 'pareto', 'single'])
    p.add_argument('--chi', type=int, default=8)
    p.add_argument('--chis', default='4,6,8,10,12,16')
    p.add_argument('--nb-hi', type=int, default=10)
    p.add_argument('--nb-lo', type=int, default=4)
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--kernels', default='lapack', choices=['lapack', 'env'])
    p.add_argument('--execution', default='batched', choices=['threaded', 'batched'])
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--out-dir', default='benchmarks/fmo7/results_dampf')
    p.add_argument('--no-skip', action='store_true')
    args = p.parse_args()
    out_dir = Path(args.out_dir)

    if args.mode == 'audit':
        run_dampf(out_dir, 'audit_bd27_lapack_10fs', chi=27, nb_hi=10, nb_lo=4, dt_fs=1.0,
                  n_steps=10, kernels='lapack', execution=args.execution, workers=args.workers,
                  ref_name='BD27', skip_existing=not args.no_skip)
        run_dampf(out_dir, 'audit_bd27_env_10fs', chi=27, nb_hi=10, nb_lo=4, dt_fs=1.0,
                  n_steps=10, kernels='env', execution=args.execution, workers=args.workers,
                  ref_name='BD27', skip_existing=not args.no_skip)
    elif args.mode == 'audit_lapack':
        run_dampf(out_dir, 'audit_bd27_lapack_10fs', chi=27, nb_hi=10, nb_lo=4, dt_fs=1.0,
                  n_steps=10, kernels='lapack', execution=args.execution, workers=args.workers,
                  ref_name='BD27', skip_existing=not args.no_skip)
    elif args.mode == 'audit_env':
        run_dampf(out_dir, 'audit_bd27_env_10fs', chi=27, nb_hi=10, nb_lo=4, dt_fs=1.0,
                  n_steps=10, kernels='env', execution=args.execution, workers=args.workers,
                  ref_name='BD27', skip_existing=not args.no_skip)
    elif args.mode == 'single':
        tag = f'dampf_77K_{args.kernels}_chi{args.chi}_nb{args.nb_hi}_{args.nb_lo}_{args.steps}fs'
        run_dampf(out_dir, tag, chi=args.chi, nb_hi=args.nb_hi, nb_lo=args.nb_lo, dt_fs=1.0,
                  n_steps=args.steps, kernels=args.kernels, execution=args.execution,
                  workers=args.workers, ref_name='BD35', skip_existing=not args.no_skip)
    else:
        for chi in [int(x) for x in args.chis.split(',') if x.strip()]:
            tag = f'dampf_77K_{args.kernels}_chi{chi}_nb{args.nb_hi}_{args.nb_lo}_{args.steps}fs'
            run_dampf(out_dir, tag, chi=chi, nb_hi=args.nb_hi, nb_lo=args.nb_lo, dt_fs=1.0,
                      n_steps=args.steps, kernels=args.kernels, execution=args.execution,
                      workers=args.workers, ref_name='BD35', skip_existing=not args.no_skip)


if __name__ == '__main__':
    main()
