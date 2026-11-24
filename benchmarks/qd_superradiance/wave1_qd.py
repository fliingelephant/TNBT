"""QD Superradiance Wave 1 clean Thermal Bargmann (skip_whitening=True) suite.

Implements PLAN.md Section 2.2 with per-run crash-safe JSON + NPZ output,
exact XLA FLOPs, peak RAM, Dicke exact checks, and `--shard i/N` packing for HPC2.
"""
import argparse
import gc
import json
import math
import resource
import sys
import time
from pathlib import Path

import jax
import numpy as np

jax.config.update('jax_enable_x64', True)

from bench import flops
flops.install()

from benchmarks.qd_superradiance import models
from tnbt import manybody

_PS_TO_FS = 1000.0
_MEV_TO_RAD_FS = 1.519267447878626e-3


def max_rss_mb():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024.0 * 1024.0) if sys.platform == 'darwin' else rss / 1024.0


def default_t_max_ps(n_sites, gamma_inv_ps):
    tau_d = gamma_inv_ps * math.log(max(n_sites, 2)) / n_sites
    return round(max(12.0, 3.5 * tau_d + 2.0 * gamma_inv_ps / n_sites), 2)


def run_job(out_dir, job, skip_existing=True):
    tag = job['tag']
    json_path = out_dir / f'{tag}.json'
    npz_path = out_dir / f'{tag}.npz'
    if skip_existing and json_path.exists():
        print(f'[SKIP] {tag}', flush=True)
        return json.loads(json_path.read_text())

    n_sites = job['n_sites']
    gamma_inv_ps = job['gamma_inv_ps']
    dt_ps = job['dt_ps']
    temp_k = job.get('temp_k', 4.0)
    phonons = job.get('phonons', True)
    w_max = job.get('w_max_rad_ps', 10.0)  # Matches official ACE S0_Boson_omega_max=10
    margin_ps = job.get('margin_ps', 8.0)
    det_std = job.get('detuning_std_mev', 0.0)
    det_seed = job.get('detuning_seed', 0)
    t_max_ps = job.get('t_max_ps', default_t_max_ps(n_sites, gamma_inv_ps))
    gamma_inv_fs = 1.0 / (gamma_inv_ps * _PS_TO_FS)

    if phonons:
        bath, bath_diag = models.discretize_gaas_midpoint(
            t_max_ps=t_max_ps, temp_k=temp_k, w_max_rad_ps=w_max, margin_ps=margin_ps,
        )
        t_chk = np.linspace(0.0, 15.0, 301)
        c_chk, _, _ = models.exact_gaas_bcf(t_chk, temp_k=temp_k)
        above = np.where(np.abs(c_chk) / abs(c_chk[0]) >= 1e-3)[0]
        tau_mem_ps = float(t_chk[above[-1]]) if len(above) else 5.0
        max_lags = job.get('max_lags') or max(4, min(14, int(round(max(4.5, tau_mem_ps) / dt_ps))))
    else:
        bath, bath_diag = None, dict(n_modes=0)
        max_lags = job.get('max_lags') or 20

    if det_std > 0.0:
        rng = np.random.default_rng(det_seed)
        det_mev = rng.normal(0.0, det_std, size=n_sites)
        det_mev -= np.mean(det_mev)
        det_rad_fs = det_mev * _MEV_TO_RAD_FS
    else:
        det_mev = np.zeros(n_sites, dtype=np.float64)
        det_rad_fs = None

    kw = dict(job['kw'])
    flops.TOTAL[0] = 0.0
    t0 = time.perf_counter()
    res = manybody.solve_superradiance(
        n_sites,
        gamma_inv_fs,
        t_max_fs=t_max_ps * _PS_TO_FS,
        step_fs=dt_ps * _PS_TO_FS,
        bath=bath,
        detunings_rad_fs=det_rad_fs,
        max_lags=max_lags,
        **kw,
    )
    wall = time.perf_counter() - t0
    flops_t = float(flops.TOTAL[0] / 1e12)
    rss_mb = max_rss_mb()

    times_ps = res['times_fs'] / _PS_TO_FS
    intensity_ps = res['intensity_inv_fs'] * _PS_TO_FS
    i0_ps = n_sites / gamma_inv_ps

    nex_dicke, inten_dicke = models.exact_dicke_reference(n_sites, gamma_inv_ps, times_ps)
    dense_t = np.linspace(0.0, t_max_ps, 2001)
    _, inten_dicke_dense = models.exact_dicke_reference(n_sites, gamma_inv_ps, dense_t)
    i_star_dicke = float(np.max(inten_dicke_dense))
    t_star_dicke = float(dense_t[int(np.argmax(inten_dicke_dense))])

    peak_idx = int(np.argmax(intensity_ps))
    i_star = float(intensity_ps[peak_idx])
    t_star = float(times_ps[peak_idx])
    ratio_peak = i_star / i_star_dicke

    rec = dict(
        tag=tag,
        group=job['group'],
        n_sites=n_sites,
        gamma_inv_ps=gamma_inv_ps,
        t_max_ps=t_max_ps,
        dt_ps=dt_ps,
        temp_k=temp_k,
        phonons=phonons,
        w_max_rad_ps=w_max,
        detuning_std_mev=det_std,
        kw=kw,
        bath_diag=bath_diag,
        info=res['info'],
        wall_s=wall,
        flops_T=flops_t,
        max_rss_mb=rss_mb,
        i_star_ps=i_star,
        i_star_over_i0=i_star / i0_ps,
        t_star_ps=t_star,
        i_star_dicke_over_i0=i_star_dicke / i0_ps,
        t_star_dicke_ps=t_star_dicke,
        i_ratio_over_dicke=ratio_peak,
        n_ex_end_frac=float(res['n_ex'][-1] / n_sites),
    )
    if not phonons and det_std == 0.0:
        rec['dicke_rel_nex_err'] = float(np.max(np.abs(res['n_ex'] - nex_dicke)) / n_sites)
        rec['dicke_rel_int_err'] = float(np.max(np.abs(intensity_ps - inten_dicke)) / i_star_dicke)

    print(
        f"{tag:44s} | I*/I_D={ratio_peak:7.4f} | tr={res['info']['max_tr_err']:7.1e} | "
        f"{flops_t:7.3f}T | {rss_mb:5.0f}MB | {wall:6.1f}s | M={bath_diag['n_modes']}",
        flush=True,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(rec, indent=2) + '\n')
    np.savez_compressed(
        npz_path,
        times_ps=times_ps,
        traces=res['traces'],
        pops=res['pops'],
        n_ex=res['n_ex'],
        intensity_ps=intensity_ps,
        nex_dicke=nex_dicke,
        intensity_dicke_ps=inten_dicke,
        max_bonds=res['max_bonds'],
        detunings_mev=det_mev,
        meta=json.dumps(rec),
    )
    jax.clear_caches()
    gc.collect()
    return rec


def build_jobs(group):
    jobs = []
    base_full = dict(
        degree=4, arm_rank=8, metric='full', backbone_bt=True,
        protect_trace=True, skip_whitening=True, dual_guide=False,
        dual_arm_rank=8, dual_back_rank=16, bundle_rank=12, backbone_bundle_rank=16,
        k_exp=4, krylov_dim=10,
    )

    # ------------------------------------------------------------------
    # Group 1: Exact CCTEMPO Fig. 4 match (N=4..20 x gamma^-1=500, 50, 5)
    # ------------------------------------------------------------------
    if group in ('cctempo_fig4', 'all'):
        b_for_n = {4: 16, 8: 24, 12: 24, 16: 32, 20: 36}
        # Exact horizon & dt matching clean CCTEMPO burst windows
        for gamma_inv, dt_ps in ((500.0, 2.0), (50.0, 0.5), (5.0, 0.1)):
            for n in (4, 8, 12, 16, 20):
                b = b_for_n[n]
                kw = {**base_full, 'back_rank': b, 'dual_back_rank': min(b, 16)}
                tag = f'fig4_g{int(gamma_inv)}_n{n}_full_noW_b{b}'
                jobs.append(dict(
                    tag=tag, group='cctempo_fig4', n_sites=n,
                    gamma_inv_ps=gamma_inv, dt_ps=dt_ps, temp_k=4.0, phonons=True, kw=kw,
                ))
        # No-phonon exact Dicke verification at N=8, 20
        for n, b in ((8, 24), (20, 36)):
            kw = {**base_full, 'back_rank': b}
            jobs.append(dict(
                tag=f'fig4_g50_n{n}_noph_b{b}', group='cctempo_fig4', n_sites=n,
                gamma_inv_ps=50.0, dt_ps=0.5, temp_k=4.0, phonons=False, kw=kw,
            ))

    # ------------------------------------------------------------------
    # Group 2: Beyond CCTEMPO's N=20 / 128 GB wall (N=24, 30, 40, 64)
    # ------------------------------------------------------------------
    if group in ('beyond_wall', 'all'):
        for n, bs in ((24, (36,)), (30, (36, 48)), (40, (36, 48)), (64, (36, 48))):
            for b in bs:
                kw = {**base_full, 'back_rank': b, 'dual_back_rank': 16}
                jobs.append(dict(
                    tag=f'beyond_g50_n{n}_full_noW_b{b}', group='beyond_wall', n_sites=n,
                    gamma_inv_ps=50.0, dt_ps=0.5, temp_k=4.0, phonons=True, kw=kw,
                ))
        # Fast non-Markovian burst g5 beyond N=20
        for n, b in ((30, 48), (40, 48), (64, 48)):
            kw = {**base_full, 'back_rank': b, 'dual_back_rank': 16}
            jobs.append(dict(
                tag=f'beyond_g5_n{n}_full_noW_b{b}', group='beyond_wall', n_sites=n,
                gamma_inv_ps=5.0, dt_ps=0.1, temp_k=4.0, phonons=True, kw=kw,
            ))
        # Exact Dicke checks at N=40 and N=64
        for n in (40, 64):
            kw = {**base_full, 'back_rank': 48}
            jobs.append(dict(
                tag=f'beyond_g50_n{n}_noph_b48', group='beyond_wall', n_sites=n,
                gamma_inv_ps=50.0, dt_ps=0.5, temp_k=4.0, phonons=False, kw=kw,
            ))

    # ------------------------------------------------------------------
    # Group 3: Inhomogeneous detuning (small-N vs ACE + large-N mechanism)
    # ------------------------------------------------------------------
    if group in ('detuning', 'all'):
        # Small-N=8 exact cross-check against official ACE
        for sig in (0.05, 0.10, 0.20):
            for ph, lbl in ((True, '4K'), (False, 'noph')):
                kw = {**base_full, 'back_rank': 24}
                jobs.append(dict(
                    tag=f'det_g50_n8_s{int(round(sig*100)):02d}_{lbl}', group='detuning',
                    n_sites=8, gamma_inv_ps=50.0, dt_ps=0.5, temp_k=4.0,
                    phonons=ph, detuning_std_mev=sig, kw=kw,
                ))
        # Mechanism phase diagram N=16, 30, 40
        for n, b, sigs in ((16, 32, (0.05, 0.10, 0.20, 0.40)), (30, 40, (0.05, 0.10, 0.20)), (40, 48, (0.05,))):
            for sig in sigs:
                for ph, tk, lbl in ((True, 4.0, '4K'), (False, 4.0, 'noph')):
                    kw = {**base_full, 'back_rank': b}
                    jobs.append(dict(
                        tag=f'det_g50_n{n}_s{int(round(sig*100)):02d}_{lbl}', group='detuning',
                        n_sites=n, gamma_inv_ps=50.0, dt_ps=0.5, temp_k=tk,
                        phonons=ph, detuning_std_mev=sig, kw=kw,
                    ))
        for sig in (0.0, 0.10, 0.20):
            kw = {**base_full, 'back_rank': 32}
            jobs.append(dict(
                tag=f'det_g50_n16_s{int(round(sig*100)):02d}_20K', group='detuning',
                n_sites=16, gamma_inv_ps=50.0, dt_ps=0.5, temp_k=20.0,
                phonons=True, detuning_std_mev=sig, kw=kw,
            ))

    # ------------------------------------------------------------------
    # Group 4: QD Focused Ablations (BT hierarchy, CBE, dt/D/M convergence)
    # ------------------------------------------------------------------
    if group in ('qd_ablation', 'all'):
        tiers = [
            ('plain_nopin', dict(metric='plain', backbone_bt=False, protect_trace=False, skip_whitening=True, dual_guide=False)),
            ('plain_pin',   dict(metric='plain', backbone_bt=False, protect_trace=True,  skip_whitening=True, dual_guide=False)),
            ('full_noback', dict(metric='full',  backbone_bt=False, protect_trace=True,  skip_whitening=True, dual_guide=False)),
            ('full_noW',    dict(metric='full',  backbone_bt=True,  protect_trace=True,  skip_whitening=True, dual_guide=False)),
            ('full_dg',     dict(metric='full',  backbone_bt=True,  protect_trace=True,  skip_whitening=True, dual_guide=True)),
        ]
        # N=12 & N=20 BT Pareto sweeps (directly vs official ACE exact ref!)
        for n, bs in ((12, (8, 12, 16, 24, 36)), (20, (8, 12, 16, 24, 36))):
            for tname, tkw in tiers:
                for b in bs:
                    kw = {**base_full, **tkw, 'back_rank': b, 'dual_back_rank': min(b, 16)}
                    jobs.append(dict(
                        tag=f'ablat_g50_n{n}_{tname}_b{b}', group='qd_ablation',
                        n_sites=n, gamma_inv_ps=50.0, dt_ps=0.5, temp_k=4.0, phonons=True, kw=kw,
                    ))
        # N=40 BT Pareto (plain_nopin, plain_pin, full_noW at B=16, 24, 36, 48)
        for tname, tkw in (tiers[0], tiers[1], tiers[3]):
            for b in (16, 24, 36, 48):
                kw = {**base_full, **tkw, 'back_rank': b, 'dual_back_rank': 16}
                jobs.append(dict(
                    tag=f'ablat_g50_n40_{tname}_b{b}', group='qd_ablation',
                    n_sites=40, gamma_inv_ps=50.0, dt_ps=0.5, temp_k=4.0, phonons=True, kw=kw,
                ))
        # N=16 inhomogeneous detuning sigma=0.05 Pareto
        for tname, tkw in (tiers[0], tiers[1], tiers[3], tiers[4]):
            for b in (8, 12, 16, 24, 36):
                kw = {**base_full, **tkw, 'back_rank': b, 'dual_back_rank': min(b, 16)}
                jobs.append(dict(
                    tag=f'ablat_det_n16_s05_{tname}_b{b}', group='qd_ablation',
                    n_sites=16, gamma_inv_ps=50.0, dt_ps=0.5, temp_k=4.0,
                    phonons=True, detuning_std_mev=0.05, kw=kw,
                ))
        # CBE ablation: k_exp=0 vs k_exp=4 at N=12 & N=20
        for n, b in ((12, 24), (20, 36)):
            for tname, tkw in (tiers[1], tiers[3]):
                kw = {**base_full, **tkw, 'back_rank': b, 'k_exp': 0}
                jobs.append(dict(
                    tag=f'ablat_nocbe_g50_n{n}_{tname}_b{b}', group='qd_ablation',
                    n_sites=n, gamma_inv_ps=50.0, dt_ps=0.5, temp_k=4.0, phonons=True, kw=kw,
                ))
        # Convergence axes at N=12, g50: dt, D, w_max / M
        for dt_ps in (1.0, 0.5, 0.25, 0.1):
            kw = {**base_full, 'back_rank': 24}
            jobs.append(dict(
                tag=f'conv_g50_n12_dt{str(dt_ps).replace(".", "p")}', group='qd_ablation',
                n_sites=12, gamma_inv_ps=50.0, dt_ps=dt_ps, temp_k=4.0, phonons=True, kw=kw,
            ))
        for deg in (3, 4, 6):
            kw = {**base_full, 'degree': deg, 'back_rank': 24}
            jobs.append(dict(
                tag=f'conv_g50_n12_D{deg}', group='qd_ablation',
                n_sites=12, gamma_inv_ps=50.0, dt_ps=0.5, temp_k=4.0, phonons=True, kw=kw,
            ))
        for wm, mg in ((10.0, 4.0), (10.0, 16.0), (12.0, 8.0)):
            kw = {**base_full, 'back_rank': 24}
            jobs.append(dict(
                tag=f'conv_g50_n12_w{int(wm)}_m{int(mg)}', group='qd_ablation',
                n_sites=12, gamma_inv_ps=50.0, dt_ps=0.5, temp_k=4.0,
                phonons=True, w_max_rad_ps=wm, margin_ps=mg, kw=kw,
            ))

    # ------------------------------------------------------------------
    # Group 5: Properly scaled large-N (N=48, 64) on H100 GPU
    #   Respects collective rate scaling dt ~ 1/(N*gamma) and Dicke rank B >= N
    # ------------------------------------------------------------------
    if group == 'beyond_n64_h100':
        for n, bs, dt_ps in ((48, (64,), 0.25), (64, (64, 80), 0.25)):
            for b in bs:
                kw = {**base_full, 'back_rank': b, 'dual_back_rank': 16}
                jobs.append(dict(
                    tag=f'beyond_g50_n{n}_full_noW_b{b}_dt0p25', group='beyond_n64_h100',
                    n_sites=n, gamma_inv_ps=50.0, dt_ps=dt_ps, temp_k=4.0, phonons=True, kw=kw,
                ))
            kw_noph = {**base_full, 'back_rank': max(bs)}
            jobs.append(dict(
                tag=f'beyond_g50_n{n}_noph_b{max(bs)}_dt0p25', group='beyond_n64_h100',
                n_sites=n, gamma_inv_ps=50.0, dt_ps=dt_ps, temp_k=4.0, phonons=False, kw=kw_noph,
            ))

    return jobs


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--group', default='all',
                   choices=['cctempo_fig4', 'beyond_wall', 'detuning', 'qd_ablation', 'beyond_n64_h100', 'all'])
    p.add_argument('--shard', default='0/1')
    p.add_argument('--out-dir', default='benchmarks/qd_superradiance/results_wave1')
    p.add_argument('--no-skip', action='store_true')
    p.add_argument('--list-only', action='store_true')
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    all_jobs = build_jobs(args.group)
    s_idx, s_tot = (int(x) for x in args.shard.split('/'))
    my_jobs = [j for i, j in enumerate(all_jobs) if i % s_tot == s_idx]

    print(f'=== QD Wave 1 | group={args.group} | shard={s_idx}/{s_tot} ({len(my_jobs)}/{len(all_jobs)} runs) ===', flush=True)
    if args.list_only:
        for j in my_jobs:
            print(' ', j['tag'])
        return

    for job in my_jobs:
        run_job(out_dir, job, skip_existing=not args.no_skip)


if __name__ == '__main__':
    main()
