"""Publication-grade benchmark & ablation suite for temporal-comb `CCTEMPO + BT` vs `T206`.

Runs on the identical anchored temporal-response comb (`T206`) with unified `bench.flops`
(strictly single `flops.install()`, counting full cold-start `build_temporal_future` +
forward evolution FLOPs with zero amortizing), comparing:
  - plain   : verbatim T206 (plain SVD + trace protection, matches T206 to 0.00e+00)
  - arm_bt  : T206 + future-observability temporal arm BT
  - full_bt : T206 + future-observability temporal arm + stage-aligned backbone BT
across FMO7 77K_laser, 77K_E7, 300K_laser (dt=8 full memory) and 77K_laser fine-step dt=4.
"""
import argparse
import dataclasses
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

for _fmo in (
    Path('/hpc2hdd/home/hzhou361/autoresearch/FMO'),
    Path('/data/user/hzhou361/projects/FMO'),
    Path('/Users/zhou/autoresearch/FMO'),
):
    if _fmo.exists():
        FMO_ROOT = _fmo
        if str(_fmo) not in sys.path:
            sys.path.insert(0, str(_fmo))
        break

from bench import flops
flops.install()

from bench.case import load_case
from benchmarks.fmo7 import cctempo_bt


def load_fmo_case_and_ref(fmo_root, temp_k, variant='laser'):
    """Standalone FMO7 case/ref loader (no cross-import of wave1_ablation)."""
    case = load_case(str(fmo_root / f'cases/dev/fmo7_{temp_k}K_1000fs.json'))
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
            zpath = fmo_root / 'refs/zenodo_16894519/DAMPF_FMO_EET_77K.zip'
            with zipfile.ZipFile(zpath) as zf:
                arr = np.load(io.BytesIO(zf.read(
                    'DAMPF_FMO_EET_77K/output_data/Excited_exciton_6_rhotel_BD_27_dt_1.0_NB_10.npy'
                )))
            ref = arr[: int(case.t_max) + 1].copy()
            ref[0] = rho0
    else:
        ref = np.load(fmo_root / f'refs/bench/fmo7_{temp_k}K_1000fs.npz')['rho']
    return case, ref


def max_rss_mb():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024.0 * 1024.0) if sys.platform == 'darwin' else rss / 1024.0


def run_job(out_dir, job, skip_existing=True):
    tag = job['tag']
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f'{tag}.json'
    npz_path = out_dir / f'{tag}.npz'
    if skip_existing and json_path.exists():
        print(f'[SKIP] {tag}', flush=True)
        return json.loads(json_path.read_text())

    case, ref = load_fmo_case_and_ref(FMO_ROOT, job['temp_k'], variant=job['variant'])
    dt_fs = float(job['dt_fs'])
    case = dataclasses.replace(case, dt_out=dt_fs)
    steps = int(round(case.t_max / case.dt_out))
    mem_lags = int(job.get('memory_lags', -1))
    memory = steps - 1 if mem_lags == -1 else min(mem_lags, steps - 1)

    metric = job['metric']
    bt_kw = dict(job.get('bt_kw', {}))
    r = int(job['rank'])

    flops.TOTAL[0] = 0.0
    t0 = time.perf_counter()
    fut = None
    if metric in ('arm_bt', 'full_bt'):
        fut = cctempo_bt.build_temporal_future(
            np.asarray(case.hamiltonian, dtype=np.float64), case.bath,
            dt_fs, memory,
            backbone_bt=(metric == 'full_bt'),
            **bt_kw,
        )
    wall_fut = time.perf_counter() - t0
    flops_fut_t = float(flops.TOTAL[0] / 1e12)

    times_list, rhos_list = [], []
    def emit(t_fs, rho):
        times_list.append(float(t_fs))
        rhos_list.append(np.asarray(rho, dtype=np.complex128))

    t1 = time.perf_counter()
    info = cctempo_bt.solve(
        case, emit,
        arm_cap=r, backbone_cap=r, memory_lags=mem_lags,
        metric=metric, future_bundle=fut,
        elec_bt=bool(bt_kw.get('elec_bt', False)),
    )
    wall_fwd = time.perf_counter() - t1
    flops_total_t = float(flops.TOTAL[0] / 1e12)
    flops_fwd_t = flops_total_t - flops_fut_t

    times = np.asarray(times_list, dtype=np.float64)
    rhos = np.stack(rhos_list)
    idx = np.rint(times).astype(int)
    ref_aligned = ref[idx]
    errs = np.max(np.abs(rhos - ref_aligned), axis=(1, 2))
    pops = np.diagonal(rhos, axis1=1, axis2=2).real
    pop_errs = np.max(np.abs(pops - np.diagonal(ref_aligned, axis1=1, axis2=2).real), axis=1)
    bad = np.where(errs > 0.01)[0]
    reach = float(times[bad[0] - 1]) if len(bad) and bad[0] > 0 else (0.0 if len(bad) else float(times[-1]))
    tr_err = float(np.max(np.abs(np.trace(rhos, axis1=1, axis2=2) - 1.0)))
    herm_err = float(np.max(np.abs(rhos - np.swapaxes(rhos.conj(), 1, 2))))

    rec = dict(
        **job,
        reach=reach,
        max_rho=float(np.max(errs)),
        max_pop=float(np.max(pop_errs)),
        rms_rho=float(np.sqrt(np.mean(np.abs(rhos - ref_aligned) ** 2))),
        tr_err=tr_err,
        herm_err=herm_err,
        flops_T=flops_total_t,
        flops_future_T=flops_fut_t,
        flops_fwd_T=flops_fwd_t,
        wall_s=wall_fut + wall_fwd,
        wall_fut_s=wall_fut,
        wall_fwd_s=wall_fwd,
        max_rss_mb=max_rss_mb(),
        lags_used=info.get('lags_used'),
        L_fut=info.get('L_fut'),
    )
    print(
        f"{tag:50s} | rho={rec['max_rho']:8.5f} | pop={rec['max_pop']:8.5f} | "
        f"reach={reach:6.1f} | tr={tr_err:7.1e} | tot={flops_total_t:7.4f}T "
        f"(fut={flops_fut_t:6.4f}T) | {rec['wall_s']:5.1f}s",
        flush=True,
    )
    json_path.write_text(json.dumps(rec, indent=2) + '\n')
    np.savez_compressed(npz_path, times=times, rhos=rhos, meta=json.dumps(rec))
    jax.clear_caches()
    gc.collect()
    return rec


def build_jobs(group):
    jobs = []

    # Publication-grade low-overhead Pareto suite (single flops.install(), decoupled da=6, db=3..4)
    if group in ('pareto_opt', 'all'):
        opt_cfgs_dt8 = [
            ('plain',           'plain',   dict()),
            ('arm_o1_L32_d63',  'arm_bt',  dict(head_mode='full', max_lags=32, dual_arm_cap=6, dual_back_cap=3, bundle_rank=16, observables=1)),
            ('full_o1_L32_d63', 'full_bt', dict(head_mode='full', max_lags=32, dual_arm_cap=6, dual_back_cap=3, bundle_rank=16, backbone_bundle_rank=16, observables=1)),
            ('arm_o2_L32_d64',  'arm_bt',  dict(head_mode='full', max_lags=32, dual_arm_cap=6, dual_back_cap=4, bundle_rank=16, observables=2)),
        ]
        for case_lbl, tk, var in (('77K_laser', 77, 'laser'), ('77K_E7', 77, 'exciton6'), ('300K_laser', 300, 'laser')):
            for cname, metric, bkw in opt_cfgs_dt8:
                for r in (2, 3, 4, 5, 6, 8, 10, 12, 16):
                    if case_lbl != '77K_laser' and r in (2, 5):
                        continue
                    jobs.append(dict(
                        tag=f'opt_{case_lbl}_dt8_{cname}_r{r}',
                        group='pareto_opt', temp_k=tk, variant=var, dt_fs=8.0,
                        memory_lags=-1, rank=r, metric=metric, bt_kw=bkw,
                    ))
        # Fine-step dt=4 Pareto on 77K_laser & 300K_laser (zero Strang masking!)
        opt_cfgs_dt4 = [
            ('plain',           'plain',   dict()),
            ('arm_o1_L48_d63',  'arm_bt',  dict(head_mode='full', max_lags=48, dual_arm_cap=6, dual_back_cap=3, bundle_rank=16, observables=1)),
            ('full_o1_L48_d63', 'full_bt', dict(head_mode='full', max_lags=48, dual_arm_cap=6, dual_back_cap=3, bundle_rank=16, backbone_bundle_rank=16, observables=1)),
        ]
        for case_lbl, tk, var in (('77K_laser', 77, 'laser'), ('300K_laser', 300, 'laser')):
            for cname, metric, bkw in opt_cfgs_dt4:
                for r in (4, 6, 8, 10, 12):
                    jobs.append(dict(
                        tag=f'opt_{case_lbl}_dt4_{cname}_r{r}',
                        group='pareto_opt', temp_k=tk, variant=var, dt_fs=4.0,
                        memory_lags=-1, rank=r, metric=metric, bt_kw=bkw,
                    ))
        # 5-seed robustness check on 77K_laser dt=8 (r=4, 6, 8)
        for r in (4, 6, 8):
            for sd in (0, 1, 2, 3, 4):
                jobs.append(dict(
                    tag=f'opt_seed{sd}_77K_laser_dt8_arm_o1_L32_d63_r{r}',
                    group='pareto_opt', temp_k=77, variant='laser', dt_fs=8.0,
                    memory_lags=-1, rank=r, metric='arm_bt',
                    bt_kw=dict(head_mode='full', max_lags=32, dual_arm_cap=6, dual_back_cap=3, bundle_rank=16, observables=1, seed=sd),
                ))

    return jobs


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--group', default='pareto_opt', choices=['pareto_opt', 'all'])
    p.add_argument('--shard', default='0/1')
    p.add_argument('--out-dir', default='benchmarks/fmo7/results_cctempo_bt_pareto')
    p.add_argument('--no-skip', action='store_true')
    args = p.parse_args()

    all_jobs = build_jobs(args.group)
    s_idx, s_tot = (int(x) for x in args.shard.split('/'))
    my_jobs = [j for i, j in enumerate(all_jobs) if i % s_tot == s_idx]
    print(f'=== CCTEMPO + BT Pareto | group={args.group} | shard={s_idx}/{s_tot} ({len(my_jobs)}/{len(all_jobs)}) ===', flush=True)
    for job in my_jobs:
        run_job(Path(args.out_dir), job, skip_existing=not args.no_skip)


if __name__ == '__main__':
    main()
