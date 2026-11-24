"""Drop-in trace-protection + BT upgrade demonstration on temporal-comb CCTEMPO (FMO7 77K).

Compares plain temporal-comb CCTEMPO (`FMO/experiments/T196_cctempo_aligned`) vs
trace-protected temporal-comb CCTEMPO (`FMO/experiments/T206_protected_temporal`)
on identical FMO7 77K (Lorenzoni 31-mode, 0-1000 fs, dt=8 fs) using unified `bench.flops`.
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

FMO_ROOT = Path('/hpc2hdd/home/hzhou361/autoresearch/FMO')
if not FMO_ROOT.exists():
    FMO_ROOT = Path('/Users/zhou/autoresearch/FMO')
sys.path.insert(0, str(FMO_ROOT))

from bench import flops
flops.install()

from bench.case import load_case
from experiments.T196_cctempo_aligned import numerical as t196_num
from experiments.T206_protected_temporal import numerical as t206_num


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

    temp_k = job['temp_k']
    case = load_case(str(FMO_ROOT / f'cases/dev/fmo7_{temp_k}K_1000fs.json'))
    case = dataclasses.replace(case, dt_out=8.0)
    ref = np.load(FMO_ROOT / f'refs/bench/fmo7_{temp_k}K_1000fs.npz')['rho']

    times_list, rhos_list = [], []
    is_dynamic_rank = (job['method'] == 't196_plain_cctempo')
    def emit(t_fs, rho):
        times_list.append(float(t_fs))
        rhos_list.append(np.asarray(rho, dtype=np.complex128))
        if is_dynamic_rank and len(times_list) % 8 == 0:
            jax.clear_caches()
            gc.collect()

    flops.TOTAL[0] = 0.0
    t0 = time.perf_counter()
    if job['method'] == 't196_plain_cctempo':
        thr = job['thr']
        t196_num.solve(case, emit, forward_threshold=thr, backward_threshold=thr,
                       backbone_threshold=thr, memory_lags=job['memory_lags'])
    elif job['method'] == 't206_protected_cctempo':
        t206_num.solve(case, emit, arm_cap=job['arm_cap'], backbone_cap=job['back_cap'],
                       memory_lags=job['memory_lags'])
    else:
        raise ValueError(job['method'])
    wall = time.perf_counter() - t0
    flops_t = float(flops.TOTAL[0] / 1e12)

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
        flops_T=flops_t,
        wall_s=wall,
        max_rss_mb=max_rss_mb(),
    )
    print(
        f"{tag:42s} | rho={rec['max_rho']:8.5f} | pop={rec['max_pop']:8.5f} | "
        f"reach={reach:6.1f} | tr={tr_err:7.1e} | {flops_t:7.3f}T | {wall:6.1f}s",
        flush=True,
    )
    json_path.write_text(json.dumps(rec, indent=2) + '\n')
    np.savez_compressed(npz_path, times=times, rhos=rhos, meta=json.dumps(rec))
    jax.clear_caches()
    gc.collect()
    return rec


def build_jobs():
    jobs = []
    # Protected-trace temporal-comb CCTEMPO (T206): full 1000 fs rank sweep
    for r in (4, 6, 8, 10, 12, 16):
        jobs.append(dict(
            tag=f't206_prot_77K_r{r}_fullmem',
            method='t206_protected_cctempo', temp_k=77,
            arm_cap=r, back_cap=r, memory_lags=-1,
        ))
    for r in (6, 8, 12, 16):
        jobs.append(dict(
            tag=f't206_prot_300K_r{r}_fullmem',
            method='t206_protected_cctempo', temp_k=300,
            arm_cap=r, back_cap=r, memory_lags=-1,
        ))
    # Unprotected plain temporal-comb CCTEMPO (T196): threshold sweep (200fs memory & full memory)
    for thr in (1e-2, 3e-3, 1e-3):
        jobs.append(dict(
            tag=f't196_plain_77K_thr{thr:.0e}_mem25',
            method='t196_plain_cctempo', temp_k=77,
            thr=thr, memory_lags=25,
        ))
    for thr in (1e-2, 3e-3, 1e-3):
        jobs.append(dict(
            tag=f't196_plain_77K_thr{thr:.0e}_fullmem',
            method='t196_plain_cctempo', temp_k=77,
            thr=thr, memory_lags=-1,
        ))
    return jobs


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--shard', default='0/1')
    p.add_argument('--out-dir', default='benchmarks/fmo7/results_cctempo_upgrade')
    p.add_argument('--no-skip', action='store_true')
    args = p.parse_args()

    all_jobs = build_jobs()
    s_idx, s_tot = (int(x) for x in args.shard.split('/'))
    my_jobs = [j for i, j in enumerate(all_jobs) if i % s_tot == s_idx]
    print(f'=== Temporal CCTEMPO Upgrade | shard={s_idx}/{s_tot} ({len(my_jobs)}/{len(all_jobs)}) ===', flush=True)
    for job in my_jobs:
        run_job(Path(args.out_dir), job, skip_existing=not args.no_skip)


if __name__ == '__main__':
    main()
