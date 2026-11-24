"""CLI runner for Explicit-CT PSII-RC (12-state) and Plant PSII Core (41-state) TNBT benchmarks.

Computes full-state observables impossible for rate/Pauli models:
- Pathway-resolved CT yields (ChlD1+PheoD1- vs PD2+PD1- -> PD1+ChlD1- -> PD1+PheoD1-)
- Pathway branching ratio B_ChlD1(t)
- Site-pair coherences (|rho_{PD1,PD2}|, |rho_{ChlD1,PheoD1}|), FE-FE / FE-CT / CT-CT l1-coherence
- Exciton IPR, purity Tr(rho^2), and full density matrix snapshots
- For 41-state Core: 1-to-1 comparison against Fleming PNAS 2024 37+1 irreversible RP1 sink model
"""
import argparse
import json
import resource
import sys
import time
from pathlib import Path

import jax
import numpy as np
from scipy.io import loadmat
from scipy.linalg import expm

jax.config.update('jax_enable_x64', True)

try:
    from bench import flops
    flops.install()
except ImportError:
    flops = None

import tnbt
from benchmarks.psii import hybrid_rates, models as psii37
from benchmarks.psii_ct import models


def max_rss_mb():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024.0 * 1024.0) if sys.platform == 'darwin' else rss / 1024.0


def fleming_37_plus_rp1(h37, flags37, doms37, rho0_37, times_fs, *, temp_k=300.0, include_vib48=False):
    """Exact Fleming PNAS 2024 37-site Modified Redfield/Forster + verbatim irreversible RP1 sink."""
    rate_res = hybrid_rates.compute_fleming_hybrid_rates(
        h37, flags37, doms37, temp_k=temp_k, include_vib48=include_vib48,
    )
    # Extract verbatim Fleming RP1 sink rates from C2S2M2_300K_RateMtx_RP1.mat (monomer 1 RC domain 17 -> RP1=316)
    mat_path = psii37.DATA_DIR / 'C2S2M2_300K_RateMtx_RP1.mat'
    k_ps = rate_res['k_ps']
    n = 37
    k38 = np.zeros((n + 1, n + 1), dtype=np.float64)
    k38[:n, :n] = k_ps
    if mat_path.exists():
        m = loadmat(mat_path)
        rm = m['Ravg']  # (318, 318) in ps^-1; monomer-1 RC domain-17 excitons are cols 60..65 -> RP1=316
        rp1_rates_rc6 = np.asarray(rm[316, 60:66], dtype=np.float64)
        # Map onto the 6 RC domain-17 exciton indices in our 37-site ordering
        dom_exc = rate_res['dom_exc']
        rc_exc_idx = np.where(dom_exc == 17)[0]
        if len(rc_exc_idx) == len(rp1_rates_rc6):
            for idx_e, rate_r in zip(rc_exc_idx, rp1_rates_rc6):
                k38[n, idx_e] = rate_r
                k38[idx_e, idx_e] -= rate_r
    u = rate_res['u_exc']
    p0_exc = np.zeros(n + 1, dtype=np.float64)
    p0_exc[:n] = np.real(np.einsum('mi,mn,ni->i', u, rho0_37, u))
    k_fs = k38 / 1000.0
    u2 = u**2
    pops_sites = np.zeros((len(times_fs), n), dtype=np.float64)
    p_rp1 = np.zeros(len(times_fs), dtype=np.float64)
    for idx, t in enumerate(times_fs):
        pt = expm(k_fs * float(t)) @ p0_exc
        pops_sites[idx] = u2 @ pt[:n]
        p_rp1[idx] = pt[n]
    return pops_sites, p_rp1


def compute_diagnostics(rhos, fe_idx, ct_idx, pair_pd, pair_chl):
    """Extract time-resolved full-state quantum observables from rho(t) [T, N, N]."""
    pops = np.diagonal(rhos, axis1=1, axis2=2).real
    t_len = len(rhos)
    abs_r = np.abs(rhos)
    # Zero out diagonal for l1-coherence
    off = abs_r.copy()
    idx = np.arange(rhos.shape[1])
    off[:, idx, idx] = 0.0

    l1_tot = off.sum(axis=(1, 2))
    l1_fe_fe = off[:, fe_idx][:, :, fe_idx].sum(axis=(1, 2))
    l1_ct_ct = off[:, ct_idx][:, :, ct_idx].sum(axis=(1, 2))
    l1_fe_ct = 2.0 * off[:, fe_idx][:, :, ct_idx].sum(axis=(1, 2))

    coh_pd = abs_r[:, pair_pd[0], pair_pd[1]]
    coh_chl = abs_r[:, pair_chl[0], pair_chl[1]]
    purity = np.real(np.einsum('tij,tji->t', rhos, rhos))
    fe_pops = pops[:, fe_idx]
    fe_sum = np.maximum(fe_pops.sum(axis=1), 1e-12)
    fe_norm = fe_pops / fe_sum[:, None]
    ipr_fe = 1.0 / np.maximum(np.sum(fe_norm**2, axis=1), 1e-12)

    p_ct_each = pops[:, ct_idx]  # [T, 4]: PD2+PD1-, ChlD1+PheoD1-, PD1+ChlD1-, PD1+PheoD1-
    p_ct_tot = p_ct_each.sum(axis=1)
    denom = np.maximum(p_ct_each[:, 0] + p_ct_each[:, 1] + p_ct_each[:, 2], 1e-12)
    branch_chld1 = p_ct_each[:, 1] / denom

    return dict(
        pops=pops, p_ct_each=p_ct_each, p_ct_tot=p_ct_tot, branch_chld1=branch_chld1,
        l1_tot=l1_tot, l1_fe_fe=l1_fe_fe, l1_fe_ct=l1_fe_ct, l1_ct_ct=l1_ct_ct,
        coh_pd=coh_pd, coh_chl=coh_chl, purity=purity, ipr_fe=ipr_fe,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--system', required=True, choices=['rc12', 'core41'])
    p.add_argument('--temp-k', type=float, default=300.0)
    p.add_argument('--t-max', type=float, default=3000.0)
    p.add_argument('--dt-out', type=float, default=4.0)
    p.add_argument('--step-fs', type=float, default=4.0)
    p.add_argument('--degree', type=int, default=6)
    p.add_argument('--arm-rank', type=int, default=8)
    p.add_argument('--back-rank', type=int, default=12)
    p.add_argument('--metric', default='full', choices=['plain', 'local', 'full'])
    p.add_argument('--basis', default='bargmann', choices=['bargmann', 'wh'])
    p.add_argument('--backbone-bt', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--dual-guide', action='store_true')
    p.add_argument('--max-lags', type=int, default=60)
    p.add_argument('--bath', default='drude48',
                   choices=['drude48', 'drude0', 'sciadv_ohmic', 'sciadv_ohmic_v340',
                            'ohmic48_prot_ct', 'ohmic0_prot_ct'])
    p.add_argument('--vib-48', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--vib-gamma', type=float, default=-1.0, help='<0: 10.09 cm^-1; 0: undamped')
    p.add_argument('--init', default='uniform_rc')
    p.add_argument('--disorder-seed', type=int, default=-1)
    p.add_argument('--disorder-scale', type=float, default=1.0)
    p.add_argument('--save', required=True)
    args = p.parse_args()

    vg = None if args.vib_gamma < 0.0 else float(args.vib_gamma)
    if args.system == 'rc12':
        case, meta, h_raw, rho0_raw = models.build_psii_rc12_case(
            temp_k=args.temp_k, t_max=args.t_max, dt_out=args.dt_out,
            bath=args.bath, vib_gamma=vg, init=args.init,
            disorder_seed=args.disorder_seed, disorder_scale=args.disorder_scale,
        )
        fe_idx = np.arange(8, dtype=int)
        ct_idx = np.arange(8, 12, dtype=int)
        pair_pd, pair_chl = (0, 1), (2, 4)
    else:
        case, meta, h_raw, rho0_raw = models.build_psii_core41_case(
            temp_k=args.temp_k, t_max=args.t_max, dt_out=args.dt_out,
            include_vib48=args.vib_48, vib_gamma=vg, init=args.init,
            disorder_seed=args.disorder_seed,
        )
        fe_idx = np.arange(37, dtype=int)
        ct_idx = np.arange(37, 41, dtype=int)
        pair_pd, pair_chl = (0, 35), (1, 3)

    inv_perm = np.asarray(meta['inv_perm'], dtype=int)
    print(
        f"PSII-{args.system.upper()} @ {args.temp_k:.0f}K | init={args.init} | bath={args.bath if args.system=='rc12' else f'b777+v48={args.vib_48}'} "
        f"| modes/site={meta['n_modes_per_site']} (total={meta['n_modes_per_site']*len(inv_perm)}) | "
        f"metric={args.metric} ({args.arm_rank},{args.back_rank}) dt={args.step_fs} D={args.degree} basis={args.basis} dis={args.disorder_seed}",
        flush=True,
    )

    if flops is not None:
        flops.TOTAL[0] = 0.0
    t_start = time.perf_counter()
    t_first_step = [None]
    times_list, rhos_ord_list = [], []
    out_path = Path(args.save)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def emit(t_fs, rho):
        rho_np = np.asarray(rho)
        if t_fs > 0.0 and t_first_step[0] is None:
            t_first_step[0] = time.perf_counter()
        times_list.append(float(t_fs))
        rhos_ord_list.append(rho_np)
        if t_fs > 0.0 and abs(t_fs % 1000.0) < 1e-6:
            pops_raw = np.diagonal(rho_np).real[inv_perm]
            ct = pops_raw[ct_idx]
            elapsed = time.perf_counter() - t_start
            print(
                f"  [t={t_fs:6.0f} fs, {elapsed/60:.1f}m] CT_tot={ct.sum():.4f} "
                f"(PD2+PD1-={ct[0]:.4f}, Chl+Pheo-={ct[1]:.4f}, PD1+Chl-={ct[2]:.4f}, PD1+Pheo-={ct[3]:.4f}) "
                f"tr_err={abs(pops_raw.sum()-1.0):.2e}",
                flush=True,
            )

    info = tnbt.solve(
        case,
        emit=emit,
        step_fs=args.step_fs,
        degree=args.degree,
        arm_rank=args.arm_rank,
        back_rank=args.back_rank,
        metric=args.metric,
        basis=args.basis,
        backbone_bt=args.backbone_bt,
        max_lags=args.max_lags,
        dual_guide=args.dual_guide,
    )
    t_end = time.perf_counter()
    wall_total = t_end - t_start
    t_setup_jit = (t_first_step[0] - t_start) if t_first_step[0] is not None else float('nan')
    wall_exec = (t_end - t_first_step[0]) if t_first_step[0] is not None else wall_total
    flops_t = (flops.TOTAL[0] / 1e12) if flops is not None else float('nan')
    rss_mb = max_rss_mb()

    times = np.asarray(times_list, dtype=np.float64)
    rhos_ord = np.stack(rhos_ord_list)
    rhos = rhos_ord[:, inv_perm][:, :, inv_perm]
    tr_err = float(np.max(np.abs(np.diagonal(rhos, axis1=1, axis2=2).real.sum(axis=1) - 1.0)))
    herm_err = float(np.max(np.abs(rhos - np.swapaxes(rhos.conj(), 1, 2))))
    diag = compute_diagnostics(rhos, fe_idx, ct_idx, pair_pd, pair_chl)

    extra_save = {}
    fleming_summary = None
    if args.system == 'core41':
        pf_sites, pf_rp1 = fleming_37_plus_rp1(
            h_raw[:37, :37], np.asarray(meta['flags37']), np.asarray(meta['doms37']),
            rho0_raw[:37, :37], times, temp_k=args.temp_k, include_vib48=args.vib_48,
        )
        p_rc_fe = diag['pops'][:, psii37.RC_LOCAL].sum(axis=1)
        p_cp47 = diag['pops'][:, psii37.CP47_LOCAL].sum(axis=1)
        p_cp43 = diag['pops'][:, psii37.CP43_LOCAL].sum(axis=1)
        p_trap = diag['pops'][:, psii37.CP47_RED_TRAP_LOCAL]
        extra_save.update(
            pf_sites=pf_sites, pf_rp1=pf_rp1,
            p_rc_fe=p_rc_fe, p_cp47=p_cp47, p_cp43=p_cp43, p_trap=p_trap,
        )
        fleming_summary = dict(
            rc_fe=float(pf_sites[-1, psii37.RC_LOCAL].sum()),
            cp47=float(pf_sites[-1, psii37.CP47_LOCAL].sum()),
            cp43=float(pf_sites[-1, psii37.CP43_LOCAL].sum()),
            trap617=float(pf_sites[-1, psii37.CP47_RED_TRAP_LOCAL]),
            rp1=float(pf_rp1[-1]),
        )

    # Save key density matrix snapshots to keep file compact while preserving full quantum state
    snap_ts = [t for t in (0, 100, 250, 500, 1000, 2000, 3000, 4000) if t <= times[-1] + 1e-6]
    snap_idx = [int(np.argmin(np.abs(times - t))) for t in snap_ts]
    rho_snaps = rhos[snap_idx]

    ct_end = diag['p_ct_each'][-1]
    summary = dict(
        args=vars(args), model_meta=meta, info=info,
        wall_total_s=wall_total, t_setup_jit_s=t_setup_jit, wall_exec_s=wall_exec,
        flops_T=flops_t, max_rss_mb=rss_mb, tr_err=tr_err, herm_err=herm_err,
        final_ct=dict(
            tot=float(diag['p_ct_tot'][-1]),
            pd2_pd1=float(ct_end[0]),
            chld1_pheod1=float(ct_end[1]),
            pd1_chld1=float(ct_end[2]),
            pd1_pheod1=float(ct_end[3]),
            branch_chld1=float(diag['branch_chld1'][-1]),
        ),
        coherence_summary=dict(
            max_coh_pd=float(np.max(diag['coh_pd'])),
            coh_pd_250fs=float(diag['coh_pd'][int(np.argmin(np.abs(times - 250.0)))]),
            max_coh_chl=float(np.max(diag['coh_chl'])),
            l1_fe_fe_end=float(diag['l1_fe_fe'][-1]),
            l1_fe_ct_max=float(np.max(diag['l1_fe_ct'])),
            l1_fe_ct_end=float(diag['l1_fe_ct'][-1]),
            ipr_fe_end=float(diag['ipr_fe'][-1]),
            purity_end=float(diag['purity'][-1]),
        ),
        final_fleming_rp1=fleming_summary,
    )
    if args.system == 'core41':
        summary['final_core'] = dict(
            rc_fe=float(extra_save['p_rc_fe'][-1]),
            rc_plus_ct=float(extra_save['p_rc_fe'][-1] + diag['p_ct_tot'][-1]),
            cp47=float(extra_save['p_cp47'][-1]),
            cp43=float(extra_save['p_cp43'][-1]),
            trap617=float(extra_save['p_trap'][-1]),
        )

    print(
        f"DONE wall={wall_total:.1f}s (jit={t_setup_jit:.1f}s, exec={wall_exec:.1f}s) | "
        f"flops={flops_t:.3f}T | rss={rss_mb:.0f}MB | tr_err={tr_err:.2e} | "
        f"CT_end={diag['p_ct_tot'][-1]:.4f} (B_ChlD1={diag['branch_chld1'][-1]:.3f})",
        flush=True,
    )

    np.savez(
        out_path,
        times=times, snap_times=times[snap_idx], rho_snaps=rho_snaps,
        **diag, **extra_save,
        meta=json.dumps(summary),
    )
    out_path.with_suffix('.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
