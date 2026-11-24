"""7-site FMO @ 77 K & 300 K benchmark against converged DAMPF references."""
import argparse
import dataclasses
import json
import time
from pathlib import Path

import jax
import numpy as np

jax.config.update('jax_enable_x64', True)

from bench import flops
flops.install()

from bench.case import load_case
import tnbt

FMO_ROOT = Path('/Users/zhou/autoresearch/FMO')


def eval_case(temp_k, variant='laser', **kwargs):
    case_path = FMO_ROOT / f'cases/dev/fmo7_{temp_k}K_1000fs.json'
    case = load_case(str(case_path))
    if variant == 'exciton6':
        assert temp_k == 77, 'exciton6 reference is 77 K only'
        ref_path = (FMO_ROOT / 'refs/zenodo_16894519/extracted/DAMPF_FMO_EET_77K/output_data'
                    / 'Excited_exciton_6_rhotel_BD_27_dt_1.0_NB_10.npy')
        ref = np.load(ref_path)[: int(case.t_max) + 1].copy()
        _, evecs = np.linalg.eigh(np.asarray(case.hamiltonian, dtype=np.float64))
        v = evecs[:, 6]
        rho0 = np.outer(v, v.conj()).astype(np.complex128)
        case = dataclasses.replace(case, rho0=rho0)
        ref[0] = rho0
    else:
        ref_path = FMO_ROOT / f'refs/bench/fmo7_{temp_k}K_1000fs.npz'
        ref = np.load(ref_path)['rho']

    flops.TOTAL[0] = 0.0
    t0 = time.perf_counter()
    times, rhos, info = tnbt.solve(case, **kwargs)
    wall = time.perf_counter() - t0
    fl_T = flops.TOTAL[0] / 1e12

    errs = np.max(np.abs(rhos - ref), axis=(1, 2))
    pop_errs = np.max(np.abs(np.diagonal(rhos, 0, 1, 2).real - np.diagonal(ref, 0, 1, 2).real), axis=1)
    bad = np.where(errs > 0.01)[0]
    reach = float(times[bad[0] - 1]) if len(bad) and bad[0] > 0 else (0.0 if len(bad) else float(times[-1]))
    tr_err = float(np.max(np.abs(np.trace(rhos, axis1=1, axis2=2) - 1.0)))
    return dict(
        times=times, rhos=rhos, ref=ref, info=info,
        reach=reach, max_err=float(np.max(errs)), max_pop_err=float(np.max(pop_errs)),
        tr_err=tr_err, flops_T=fl_T, wall=wall,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--temp', type=int, default=300, choices=[77, 300])
    parser.add_argument('--variant', default='laser', choices=['laser', 'exciton6'])
    parser.add_argument('--save', default='')
    args = parser.parse_args()

    configs = [
        ('plain     a=8  b=8 ', dict(arm_rank=8,  back_rank=8,  metric='plain')),
        ('full-tree a=8  b=8 ', dict(arm_rank=8,  back_rank=8,  metric='full', backbone_bt=True)),
        ('full-tree a=12 b=12', dict(arm_rank=12, back_rank=12, metric='full', backbone_bt=True)),
    ]
    print(f'=== FMO7 {args.temp} K ({args.variant}, 1000 fs) ===', flush=True)
    print(f'{"config":20s} | {"reach":7s} | {"max_rho":8s} | {"max_pop":8s} | {"tr_err":8s} | {"flops_T":7s} | {"wall":6s} | lags')
    print('-' * 92)
    last = None
    for name, kw in configs:
        res = eval_case(args.temp, variant=args.variant, **kw)
        last = res
        print(f'{name:20s} | {res["reach"]:7.1f} | {res["max_err"]:8.5f} | {res["max_pop_err"]:8.5f} | '
              f'{res["tr_err"]:8.1e} | {res["flops_T"]:7.3f} | {res["wall"]:5.1f}s | {res["info"].get("lags_used")}',
              flush=True)
    if args.save and last is not None:
        out = Path(args.save)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, times=last['times'], rhos=last['rhos'], ref=last['ref'], info=json.dumps(last['info']))


if __name__ == '__main__':
    main()
