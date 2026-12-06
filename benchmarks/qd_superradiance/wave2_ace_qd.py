"""Run the official ACE collective-emission model and record every emitter occupation."""
import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np

from benchmarks import runtime
from benchmarks.qd_superradiance import models


def default_t_max_ps(n_sites, gamma_inv_ps):
    tau_d = gamma_inv_ps * math.log(max(n_sites, 2)) / n_sites
    return round(max(12.0, 3.5 * tau_d + 2.0 * gamma_inv_ps / n_sites), 2)


def qd_param_text(out_file, n_sites, gamma_inv_ps, t_max_ps, dt_ps, thr,
                  temp_k=4.0, t_mem=25.6, det_mev=None, record_trace=True):
    lines = [
        f'te         {t_max_ps}',
        f't_mem      {min(t_mem, t_max_ps)}',
        f'dt         {dt_ps}',
        f'threshold  {thr}',
        'set_precision 16',
        'buffer_blocksize -1',
        f'outfile    {out_file}',
        f'N_sites    {n_sites}',
        f'add_collective_decay {{1/{gamma_inv_ps}}}',
    ]
    for i in range(n_sites):
        if det_mev is not None:
            lines.append(f'S{i}_add_Hamiltonian {{{det_mev[i]:.12f}*|1><1|_2}}')
        lines.append(f'S{i}_add_Output {{|1><1|_2}}')
    if record_trace:
        # The final site's second observable follows all N excited occupations.
        lines.append(f'S{n_sites-1}_add_Output {{|0><0|_2}}')
    for i in range(n_sites):
        lines.append(f'S{i}_initial {{|1><1|_2}}')
    if temp_k >= 0.0:
        lines.append('S0_Boson_J_type       QDPhonon')
        lines.append('S0_Boson_omega_max    10')
        lines.append(f'S0_Boson_temperature  {temp_k}')
        for i in range(1, n_sites):
            lines.append(f'S{i}_env_sameas_S 0')
    return '\n'.join(lines) + '\n'


def write_qd_param(param_path, *args, **kwargs):
    param_path.write_text(qd_param_text(*args, **kwargs))


def parse_max_rss_mb(stderr_text):
    m = re.search(r'Maximum resident set size \(kbytes\):\s*(\d+)', stderr_text)
    return float(m.group(1)) / 1024.0 if m else float('nan')


def run_job(ace_bin, flop_so, out_dir, job, skip_existing=True, record_trace=True, reference=None):
    tag = job['tag']
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f'{tag}.json'
    npz_path = out_dir / f'{tag}.npz'
    n_sites = job['n_sites']
    gamma_inv_ps = job['gamma_inv_ps']
    dt_ps = job['dt_ps']
    default_end = math.ceil(default_t_max_ps(n_sites, gamma_inv_ps) / dt_ps - 1e-10) * dt_ps
    t_max_ps = job.get('t_max_ps', default_end)
    thr = job['thr']
    temp_k = job.get('temp_k', 4.0)
    det_std = job.get('detuning_std_mev', 0.0)
    det_seed = job.get('detuning_seed', 0)
    t_mem = job.get('t_mem_ps', 25.6)
    if reference is not None and ((n_sites, gamma_inv_ps, temp_k, det_std) != (12, 50., 4., 0.)
                                  or not np.isclose(t_max_ps, 44.5, rtol=0, atol=1e-9)):
        raise ValueError('Use the SI waveform reference only for the identical 12-dot, 4 K, 50 ps, 44.5 ps instance.')

    if det_std > 0.0:
        rng = np.random.default_rng(det_seed)
        det_mev = rng.normal(0.0, det_std, size=n_sites)
        det_mev -= np.mean(det_mev)
    else:
        det_mev = None

    work_dir = out_dir / f'_work_{tag}'
    param_path = work_dir / f'{tag}.param'
    ace_out = work_dir / f'{tag}.out'
    flop_json = work_dir / f'{tag}_flops.json'
    param_text = qd_param_text(str(ace_out), n_sites, gamma_inv_ps, t_max_ps, dt_ps, thr, temp_k=temp_k,
                               t_mem=t_mem, det_mev=det_mev, record_trace=record_trace)
    ace_bin = Path(ace_bin).resolve(strict=True)
    flop_so = Path(flop_so).resolve(strict=True)
    ace_lib = ace_bin.parents[1] / 'lib/libACE.so'
    sources = [__file__, models.__file__, Path(__file__).with_name('hpc2_wave2_ace_qd.sbatch')]
    if reference is not None:
        sources.append(Path(__file__).resolve().parents[1] / 'external_baselines/qd12_si.py')
    source = runtime.provenance(*sources)
    identity = dict(input_sha256=hashlib.sha256(param_text.encode()).hexdigest(), record_trace=bool(record_trace),
                    detuning_seed=det_seed, reference_sha256=None, cpu_model=source['cpu_model'], cpu_count=source['cpu_count'],
                    benchmark_revision=source['revision'], benchmark_source_tree=source.get('worktree_sha256') or source['source_tree'],
                    omp_threads=os.environ.get('OMP_NUM_THREADS'), mkl_threads=os.environ.get('MKL_NUM_THREADS'),
                    upstream_revision=os.environ.get('ACE_UPSTREAM_REVISION'))
    for label, path in (('executable', ace_bin), ('ace_library', ace_lib), ('flop_meter', flop_so)):
        with path.open('rb') as stream:
            identity[label + '_sha256'] = hashlib.file_digest(stream, 'sha256').hexdigest()
    if reference is not None:
        with Path(reference).open('rb') as stream:
            identity['reference_sha256'] = hashlib.file_digest(stream, 'sha256').hexdigest()
    if skip_existing and json_path.is_file() and npz_path.is_file():
        cached = json.loads(json_path.read_text())
        with np.load(npz_path) as z:
            embedded = json.loads(z['meta'].item())
        if (cached != embedded or cached.get('occupation_source') != 'all measured sites'
                or any(k not in cached or cached[k] != v for k, v in identity.items())):
            raise ValueError(f'{tag} has different setup, software, hardware, output or reference. Select a fresh output directory.')
        print(f'[SKIP] {tag}', flush=True)
        return cached
    work_dir.mkdir(parents=True, exist_ok=True)
    param_path.write_text(param_text)

    env = os.environ.copy()
    mkl_lib = '/opt/intel/oneapi/mkl/latest/lib/intel64'
    env['LD_LIBRARY_PATH'] = f"{ace_lib.parent}:{mkl_lib}:{env.get('LD_LIBRARY_PATH', '')}"
    cmd = ['/usr/bin/time', '-v', 'env']
    cmd.extend([f'LD_PRELOAD={flop_so}', f'ACE_FLOP_JSON={flop_json}'])
    cmd.extend([str(ace_bin), str(param_path)])

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(work_dir), env=env, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        print(f'[FAIL] {tag} rc={proc.returncode}\n{proc.stderr[-800:]}', flush=True)
        raise RuntimeError(f'ACE failed on {tag}: rc={proc.returncode}')

    rss_mb = parse_max_rss_mb(proc.stderr)
    flop_data = json.loads(flop_json.read_text())
    flops_t = float(flop_data['total_flops']) / 1e12

    arr = np.loadtxt(ace_out, ndmin=2)
    times_ps = arr[:, 0]
    if arr.shape != (round(t_max_ps / dt_ps) + 1, 1 + 2*(n_sites + record_trace)) or not np.isfinite(arr).all():
        raise ValueError(f'Incomplete native ACE occupation output for {tag}.')
    np.testing.assert_allclose(times_ps, np.arange(len(times_ps)) * dt_ps, rtol=0, atol=1e-9)
    pops = arr[:, 1:1+2*n_sites:2]
    n_ex = pops.sum(axis=1)
    traces = pops[:, -1] + arr[:, -2] if record_trace else None

    # The native finite-difference peak is a secondary observable.
    intensity_ps = -np.gradient(n_ex, times_ps)
    i0_ps = n_sites / gamma_inv_ps
    i_star_dicke = i0_ps * models.dicke_peak(n_sites)[0]
    i_star = float(np.max(intensity_ps[1:-1]))
    t_star = float(times_ps[1 + int(np.argmax(intensity_ps[1:-1]))])
    ratio_peak = i_star / i_star_dicke

    rec = dict(
        tag=tag,
        group=job['group'],
        solver='official C++ ACE (CCTEMPO)', occupation_source='all measured sites',
        **source,
        n_sites=n_sites,
        gamma_inv_ps=gamma_inv_ps,
        t_max_ps=t_max_ps,
        dt_ps=dt_ps,
        thr=thr,
        temp_k=temp_k,
        t_mem_ps=min(t_mem, t_max_ps),
        detuning_std_mev=det_std,
        wall_s=wall, warm_wall_s=wall, total_flops=flop_data['total_flops'],
        max_rss_mb=rss_mb,
        flops_T=flops_t,
        flop_breakdown=flop_data,
        i_star_ps=i_star,
        i_star_over_i0=i_star / i0_ps,
        t_star_ps=t_star,
        i_star_dicke_over_i0=i_star_dicke / i0_ps,
        i_ratio_over_dicke=ratio_peak,
        n_ex_end_frac=float(n_ex[-1] / n_sites),
    )
    print(
        f"{tag:44s} | I*/I_D={ratio_peak:7.4f} | flops={flops_t:8.3f}T | "
        f"rss={rss_mb:7.1f}MB | wall={wall:6.1f}s | n_svd={flop_data.get('n_svd')}",
        flush=True,
    )
    if record_trace:
        rec['max_trace_err'] = float(np.max(np.abs(traces - 1.)))
    rec.update(identity)
    if reference is not None:
        from benchmarks.external_baselines.qd12_si import score_waveform
        rec['reference'] = str(reference.resolve())
        rec['scores'] = score_waveform(times_ps, n_ex, reference, populations=pops)
        if rec['scores']['reference_sha256'] != identity['reference_sha256']:
            raise ValueError('The SI reference changed during the native solve.')
    save_kw = dict(times_ps=times_ps, pops=pops, n_ex=n_ex, intensity_ps=intensity_ps,
                   input_text=param_text, meta=json.dumps(rec))
    if traces is not None:
        save_kw['traces'] = traces
    runtime.save_npz(npz_path, **save_kw)
    json_path.write_text(json.dumps(rec, indent=2, allow_nan=False) + '\n')
    return rec


def build_jobs(group):
    jobs = []
    # Author SI time steps for the three lifetimes.
    if group in ('fig4_ref', 'all'):
        for gamma_inv, dt_ps in ((500.0, 0.1), (50.0, 0.01), (5.0, 0.01)):
            for n in (4, 8, 12, 16, 20):
                jobs.append(dict(
                    tag=f'ace_fig4_g{int(gamma_inv)}_n{n}_thr1e-7',
                    group='fig4_ref', n_sites=n, gamma_inv_ps=gamma_inv,
                    dt_ps=dt_ps, thr=1e-7, temp_k=4.0,
                ))

    # N=12 and 44.5 ps match the SI reference instance.
    if group in ('pareto', 'all'):
        for thr in (1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 1e-7):
            tstr = f'{thr:.0e}'
            jobs.append(dict(tag=f'ace_pareto_g50_n12_thr{tstr}', group='pareto', n_sites=12,
                             gamma_inv_ps=50., t_max_ps=44.5, dt_ps=.05, thr=thr, temp_k=4.))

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
    p.add_argument('--ace-bin', default='/hpc2hdd/home/hzhou361/autoresearch/ACE/bin/CCTEMPO')
    p.add_argument('--flop-so', default='/hpc2hdd/home/hzhou361/autoresearch/ACE/lib/libace_mkl_flops.so')
    p.add_argument('--group', default='all', choices=['fig4_ref', 'pareto', 'detuning', 'all'])
    p.add_argument('--shard', default='0/1')
    p.add_argument('--out-dir', default='output/qd_ace')
    p.add_argument('--record-trace', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--reference', type=Path, help='All-site N=12 SI archive for the Pareto grid.')
    p.add_argument('--no-skip', action='store_true')
    args = p.parse_args()
    if args.reference is not None and args.group != 'pareto':
        p.error('--reference requires the N=12 Pareto group.')
    all_jobs = build_jobs(args.group)
    s_idx, s_tot = (int(x) for x in args.shard.split('/'))
    my_jobs = [j for i, j in enumerate(all_jobs) if i % s_tot == s_idx]
    print(f'ACE QD | group={args.group} | shard={s_idx}/{s_tot} ({len(my_jobs)}/{len(all_jobs)})', flush=True)
    for job in my_jobs:
        run_job(args.ace_bin, args.flop_so, Path(args.out_dir), job,
                skip_existing=not args.no_skip, record_trace=args.record_trace, reference=args.reference)


if __name__ == '__main__':
    main()
