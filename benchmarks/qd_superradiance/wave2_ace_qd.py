"""Official C++ mcygorek/ACE (CCTEMPO) benchmark & reference runner for QD Superradiance.

Runs the verbatim upstream ACE/bin/CCTEMPO binary with LD_PRELOAD=libace_mkl_flops.so
and /usr/bin/time -v to record:
  - exact time-series N_ex(t), I(t), I*/I0, I*_4K/I*_Dicke
  - unified Golub-Van Loan linear-algebra FLOPs (matching FMO/bench/flops.py)
  - exact peak RSS (MB) and walltime (s)
"""
import argparse
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np

from benchmarks.qd_superradiance import models


def default_t_max_ps(n_sites, gamma_inv_ps):
    tau_d = gamma_inv_ps * math.log(max(n_sites, 2)) / n_sites
    return round(max(12.0, 3.5 * tau_d + 2.0 * gamma_inv_ps / n_sites), 2)


def write_qd_param(param_path, out_file, n_sites, gamma_inv_ps, t_max_ps, dt_ps, thr,
                   temp_k=4.0, t_mem=25.6, det_mev=None, pin_trace=False, record_trace=False):
    lines = [
        f'te         {t_max_ps}',
        f't_mem      {min(t_mem, t_max_ps)}',
        f'dt         {dt_ps}',
        f'threshold  {thr}',
        'set_precision 12',
        'buffer_blocksize -1',
        f'outfile    {out_file}',
        f'N_sites    {n_sites}',
        f'add_collective_decay {{1/{gamma_inv_ps}}}',
    ]
    if pin_trace:
        lines.append('pin_trace  true')
        lines.append('SysPropMPO_threshold 1e-12')
    if det_mev is not None and np.max(np.abs(det_mev)) > 0.0:
        for i in range(n_sites):
            lines.append(f'S{i}_add_Hamiltonian {{{det_mev[i]:.12f}*|1><1|_2}}')
            lines.append(f'S{i}_add_Output {{|1><1|_2}}')
        if record_trace:
            lines.append('S0_add_Output {|0><0|_2}')
    else:
        lines.append('S0_add_Output  {|1><1|_2}')
        if record_trace:
            lines.append('S0_add_Output  {|0><0|_2}')
    for i in range(n_sites):
        lines.append(f'S{i}_initial {{|1><1|_2}}')
    if temp_k >= 0.0:
        lines.append('S0_Boson_J_type       QDPhonon')
        lines.append('S0_Boson_omega_max    10')
        lines.append(f'S0_Boson_temperature  {temp_k}')
        for i in range(1, n_sites):
            lines.append(f'S{i}_env_sameas_S 0')
    param_path.write_text('\n'.join(lines) + '\n')


def parse_max_rss_mb(stderr_text):
    m = re.search(r'Maximum resident set size \(kbytes\):\s*(\d+)', stderr_text)
    return float(m.group(1)) / 1024.0 if m else float('nan')


def run_job(ace_bin, flop_so, out_dir, job, skip_existing=True, pin_trace=False, record_trace=False):
    tag = job['tag'] + ('_pin' if pin_trace else '')
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f'{tag}.json'
    npz_path = out_dir / f'{tag}.npz'
    if skip_existing and json_path.exists():
        print(f'[SKIP] {tag}', flush=True)
        return json.loads(json_path.read_text())

    n_sites = job['n_sites']
    gamma_inv_ps = job['gamma_inv_ps']
    t_max_ps = job.get('t_max_ps', default_t_max_ps(n_sites, gamma_inv_ps))
    dt_ps = job['dt_ps']
    thr = job['thr']
    temp_k = job.get('temp_k', 4.0)
    det_std = job.get('detuning_std_mev', 0.0)
    det_seed = job.get('detuning_seed', 0)

    if det_std > 0.0:
        rng = np.random.default_rng(det_seed)
        det_mev = rng.normal(0.0, det_std, size=n_sites)
        det_mev -= np.mean(det_mev)
    else:
        det_mev = None

    work_dir = out_dir / f'_work_{tag}'
    work_dir.mkdir(parents=True, exist_ok=True)
    param_path = work_dir / f'{tag}.param'
    ace_out = work_dir / f'{tag}.out'
    flop_json = work_dir / f'{tag}_flops.json'
    write_qd_param(
        param_path, str(ace_out), n_sites, gamma_inv_ps, t_max_ps, dt_ps, thr,
        temp_k=temp_k, det_mev=det_mev, pin_trace=pin_trace, record_trace=(record_trace or pin_trace),
    )

    env = os.environ.copy()
    mkl_lib = '/opt/intel/oneapi/mkl/latest/lib/intel64'
    env['LD_LIBRARY_PATH'] = f"{mkl_lib}:{env.get('LD_LIBRARY_PATH', '')}"
    cmd = ['/usr/bin/time', '-v', 'env']
    if flop_so and Path(flop_so).exists():
        cmd.extend([f'LD_PRELOAD={flop_so}', f'ACE_FLOP_JSON={flop_json}'])
    cmd.extend([str(ace_bin), str(param_path)])

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(work_dir), env=env, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        print(f'[FAIL] {tag} rc={proc.returncode}\n{proc.stderr[-800:]}', flush=True)
        raise RuntimeError(f'ACE failed on {tag}: rc={proc.returncode}')

    rss_mb = parse_max_rss_mb(proc.stderr)
    flop_data = json.loads(flop_json.read_text()) if flop_json.exists() else {}
    flops_t = float(flop_data.get('total_flops', 0)) / 1e12

    arr = np.loadtxt(ace_out)
    times_ps = arr[:, 0]
    has_tr = record_trace or pin_trace
    if det_mev is not None:
        # Columns 1, 3, 5, ... are Re(<|1><1|_i>) for i=0..N-1
        pops = np.stack([arr[:, 1 + 2 * i] for i in range(n_sites)], axis=1)
        n_ex = np.sum(pops, axis=1)
        traces = (arr[:, 1] + arr[:, 1 + 2 * n_sites]) if has_tr else None
    else:
        pops = np.broadcast_to(arr[:, 1:2], (len(times_ps), n_sites)).copy()
        n_ex = n_sites * arr[:, 1]
        traces = (arr[:, 1] + arr[:, 3]) if has_tr else None
    max_trace_err = float(np.max(np.abs(traces - 1.0))) if traces is not None else float('nan')

    # Exact emission intensity I(t) = -dN_ex/dt (same definition as CCTEMPO paper Eq. S5)
    intensity_ps = -np.gradient(n_ex, times_ps)
    i0_ps = n_sites / gamma_inv_ps
    dense_t = np.linspace(0.0, t_max_ps, 2001)
    _, inten_dicke_dense = models.exact_dicke_reference(n_sites, gamma_inv_ps, dense_t)
    i_star_dicke = float(np.max(inten_dicke_dense))
    i_star = float(np.max(intensity_ps[1:-1]))
    t_star = float(times_ps[1 + int(np.argmax(intensity_ps[1:-1]))])
    ratio_peak = i_star / i_star_dicke

    rec = dict(
        tag=tag,
        group=job['group'],
        solver=('ACE_CCTEMPO_pin' if pin_trace else 'ACE_CCTEMPO'),
        pin_trace=pin_trace,
        n_sites=n_sites,
        gamma_inv_ps=gamma_inv_ps,
        t_max_ps=t_max_ps,
        dt_ps=dt_ps,
        thr=thr,
        temp_k=temp_k,
        detuning_std_mev=det_std,
        wall_s=wall,
        max_rss_mb=rss_mb,
        flops_T=flops_t,
        flop_breakdown=flop_data,
        i_star_ps=i_star,
        i_star_over_i0=i_star / i0_ps,
        t_star_ps=t_star,
        i_star_dicke_over_i0=i_star_dicke / i0_ps,
        i_ratio_over_dicke=ratio_peak,
        n_ex_end_frac=float(n_ex[-1] / n_sites),
        max_trace_err=max_trace_err,
    )
    print(
        f"{tag:44s} | I*/I_D={ratio_peak:7.4f} | tr={max_trace_err:8.2e} | flops={flops_t:8.3f}T | "
        f"rss={rss_mb:7.1f}MB | wall={wall:6.1f}s | n_svd={flop_data.get('n_svd')}",
        flush=True,
    )
    json_path.write_text(json.dumps(rec, indent=2) + '\n')
    save_kw = dict(times_ps=times_ps, pops=pops, n_ex=n_ex, intensity_ps=intensity_ps, meta=json.dumps(rec))
    if traces is not None:
        save_kw['traces'] = traces
    np.savez_compressed(npz_path, **save_kw)
    return rec


def build_jobs(group):
    jobs = []
    # Group 1: Exact CCTEMPO Fig. 4 reference grid (N=4,8,12,16,20 x g500,g50,g5)
    # Use paper's converged dt (0.1 for g500, 0.05/0.02/0.01 for g50 & g5) and thr=1e-7
    if group in ('fig4_ref', 'all'):
        for gamma_inv, dt_ps in ((500.0, 0.1), (50.0, 0.05), (5.0, 0.01)):
            for n in (4, 8, 12, 16, 20):
                jobs.append(dict(
                    tag=f'ace_fig4_g{int(gamma_inv)}_n{n}_thr1e-7',
                    group='fig4_ref', n_sites=n, gamma_inv_ps=gamma_inv,
                    dt_ps=dt_ps, thr=1e-7, temp_k=4.0,
                ))
        # Fine dt=0.01 verification check at N=8, 12 for g50
        for n in (8, 12):
            jobs.append(dict(
                tag=f'ace_fig4_g50_n{n}_dt001_thr1e-7',
                group='fig4_ref', n_sites=n, gamma_inv_ps=50.0,
                dt_ps=0.01, thr=1e-7, temp_k=4.0,
            ))

    # Group 2: Threshold Pareto sweep for FLOPs & RAM vs Error at N=12 & N=20 (g50)
    # Ordered loosest-threshold-first so fast points complete immediately across all shards.
    if group in ('pareto', 'all'):
        for thr in (1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 1e-7):
            tstr = f'{thr:.0e}'
            for n in (12, 20):
                jobs.append(dict(
                    tag=f'ace_pareto_g50_n{n}_thr{tstr}',
                    group='pareto', n_sites=n, gamma_inv_ps=50.0,
                    dt_ps=0.05, thr=thr, temp_k=4.0,
                ))

    # Group 3: Small-N=8 inhomogeneous detuning exact external reference (matches wave1_qd.py seed=0)
    if group in ('detuning', 'all'):
        for sig in (0.05, 0.10, 0.20):
            for tk, lbl in ((4.0, '4K'), (-1.0, 'noph')):
                jobs.append(dict(
                    tag=f'ace_det_g50_n8_s{int(round(sig*100)):02d}_{lbl}',
                    group='detuning', n_sites=8, gamma_inv_ps=50.0,
                    dt_ps=0.05, thr=1e-7, temp_k=tk, detuning_std_mev=sig, detuning_seed=0,
                ))
    return jobs


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ace-bin', default='')
    p.add_argument('--flop-so', default='/hpc2hdd/home/hzhou361/autoresearch/ACE/lib/libace_mkl_flops.so')
    p.add_argument('--group', default='all', choices=['fig4_ref', 'pareto', 'detuning', 'all'])
    p.add_argument('--shard', default='0/1')
    p.add_argument('--out-dir', default='benchmarks/qd_superradiance/results_ace')
    p.add_argument('--pin-trace', action='store_true')
    p.add_argument('--record-trace', action='store_true')
    p.add_argument('--no-skip', action='store_true')
    args = p.parse_args()
    ace_bin = args.ace_bin or (
        '/hpc2hdd/home/hzhou361/autoresearch/ACE_pin/bin/CCTEMPO'
        if args.pin_trace else '/hpc2hdd/home/hzhou361/autoresearch/ACE/bin/CCTEMPO'
    )

    all_jobs = build_jobs(args.group)
    s_idx, s_tot = (int(x) for x in args.shard.split('/'))
    my_jobs = [j for i, j in enumerate(all_jobs) if i % s_tot == s_idx]
    print(f'=== ACE QD | group={args.group} | pin={args.pin_trace} | shard={s_idx}/{s_tot} ({len(my_jobs)}/{len(all_jobs)}) ===', flush=True)
    for job in my_jobs:
        run_job(ace_bin, args.flop_so, Path(args.out_dir), job,
                skip_existing=not args.no_skip, pin_trace=args.pin_trace, record_trace=args.record_trace)


if __name__ == '__main__':
    main()
