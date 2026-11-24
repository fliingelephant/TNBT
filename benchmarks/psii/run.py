"""CLI runner for 37-site Plant PSII Core (CP43 + RC + CP47) exact TNBT vs Fleming Modified Redfield."""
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
from benchmarks.psii import hybrid_rates, models


def max_rss_mb():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024.0 * 1024.0) if sys.platform == 'darwin' else rss / 1024.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--temp-k', type=float, default=300.0)
    p.add_argument('--t-max', type=float, default=4000.0)
    p.add_argument('--dt-out', type=float, default=4.0)
    p.add_argument('--step-fs', type=float, default=4.0)
    p.add_argument('--degree', type=int, default=6)
    p.add_argument('--arm-rank', type=int, default=8)
    p.add_argument('--back-rank', type=int, default=12)
    p.add_argument('--metric', default='full', choices=['plain', 'local', 'full'])
    p.add_argument('--backbone-bt', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--dual-guide', action='store_true')
    p.add_argument('--max-lags', type=int, default=50)
    p.add_argument('--vib-48', action='store_true', help='Include all 48 Chl-a intramolecular modes')
    p.add_argument('--vib-gamma', type=float, default=-1.0, help='<0: Fleming 10.09 cm^-1; 0: undamped')
    p.add_argument('--init', default='cp43_508',
                   choices=['cp43_uniform', 'cp47_uniform', 'cp43_501', 'cp43_508', 'cp47_603', 'cp47_trap', 'rc_pd1'])
    p.add_argument('--disorder-seed', type=int, default=-1)
    p.add_argument('--save', required=True)
    args = p.parse_args()

    vg = None if args.vib_gamma < 0.0 else float(args.vib_gamma)
    case, meta, h_raw, rho0_raw = models.build_psii_core_case(
        temp_k=args.temp_k, t_max=args.t_max, dt_out=args.dt_out,
        include_vib48=args.vib_48, vib_gamma=vg, init=args.init,
        disorder_seed=args.disorder_seed, use_spatial_order=True,
    )
    inv_perm = np.asarray(meta['inv_perm'], dtype=int)
    print(
        f"PSII Core 37-site @ {args.temp_k:.0f}K | init={args.init} | vib48={args.vib_48} (gamma={meta['vib_gamma']}) | "
        f"modes/site={meta['n_modes_per_site']} | metric={args.metric} ({args.arm_rank},{args.back_rank}) "
        f"dt={args.step_fs} D={args.degree} dual_guide={args.dual_guide} dis={args.disorder_seed}",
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
            elapsed = time.perf_counter() - t_start
            print(
                f"  [t={t_fs:6.0f} fs, {elapsed/60:.1f}m] RC={pops_raw[models.RC_LOCAL].sum():.4f} "
                f"CP47={pops_raw[models.CP47_LOCAL].sum():.4f} CP43={pops_raw[models.CP43_LOCAL].sum():.4f} "
                f"trap617={pops_raw[models.CP47_RED_TRAP_LOCAL]:.4f} tr_err={abs(pops_raw.sum()-1.0):.2e}",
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
    # Restore canonical 0..36 ordering (RC D1 0..5, CP47 6..21, CP43 22..34, RC D2 35..36)
    rhos = rhos_ord[:, inv_perm][:, :, inv_perm]
    pops = np.diagonal(rhos, axis1=1, axis2=2).real
    tr_err = float(np.max(np.abs(pops.sum(axis=1) - 1.0)))
    herm_err = float(np.max(np.abs(rhos - np.swapaxes(rhos.conj(), 1, 2))))

    # Compute exact Fleming Modified Redfield + Generalized Forster reference on identical H & bath
    rate_res = hybrid_rates.compute_fleming_hybrid_rates(
        h_raw, np.asarray(meta['flags']), np.asarray(meta['doms']),
        temp_k=args.temp_k, include_vib48=args.vib_48,
    )
    pops_fleming = hybrid_rates.propagate_hybrid_rates(rate_res, rho0_raw, times)

    p_rc = pops[:, models.RC_LOCAL].sum(axis=1)
    p_cp47 = pops[:, models.CP47_LOCAL].sum(axis=1)
    p_cp43 = pops[:, models.CP43_LOCAL].sum(axis=1)
    p_trap = pops[:, models.CP47_RED_TRAP_LOCAL]

    pf_rc = pops_fleming[:, models.RC_LOCAL].sum(axis=1)
    pf_cp47 = pops_fleming[:, models.CP47_LOCAL].sum(axis=1)
    pf_cp43 = pops_fleming[:, models.CP43_LOCAL].sum(axis=1)
    pf_trap = pops_fleming[:, models.CP47_RED_TRAP_LOCAL]

    print(
        f"DONE wall_total={wall_total:.1f}s (setup+jit={t_setup_jit:.1f}s, exec={wall_exec:.1f}s) | "
        f"flops={flops_t:.3f}T | rss={rss_mb:.0f}MB | tr_err={tr_err:.2e} | lags={info.get('lags_used')}",
        flush=True,
    )
    print(
        f"  t={times[-1]:.0f}fs TNBT   : RC={p_rc[-1]:.4f} CP47={p_cp47[-1]:.4f} CP43={p_cp43[-1]:.4f} trap617={p_trap[-1]:.4f}\n"
        f"  t={times[-1]:.0f}fs Fleming: RC={pf_rc[-1]:.4f} CP47={pf_cp47[-1]:.4f} CP43={pf_cp43[-1]:.4f} trap617={pf_trap[-1]:.4f}",
        flush=True,
    )

    summary = dict(
        args=vars(args), model_meta=meta, info=info,
        wall_total_s=wall_total, t_setup_jit_s=t_setup_jit, wall_exec_s=wall_exec,
        flops_T=flops_t, max_rss_mb=rss_mb, tr_err=tr_err, herm_err=herm_err,
        final_tnbt=dict(rc=float(p_rc[-1]), cp47=float(p_cp47[-1]), cp43=float(p_cp43[-1]), trap617=float(p_trap[-1])),
        final_fleming=dict(rc=float(pf_rc[-1]), cp47=float(pf_cp47[-1]), cp43=float(pf_cp43[-1]), trap617=float(pf_trap[-1])),
    )
    np.savez(
        out_path,
        times=times, pops=pops, pops_fleming=pops_fleming,
        p_rc=p_rc, p_cp47=p_cp47, p_cp43=p_cp43, p_trap=p_trap,
        pf_rc=pf_rc, pf_cp47=pf_cp47, pf_cp43=pf_cp43, pf_trap=pf_trap,
        rho_final=rhos[-1],
        meta=json.dumps(summary),
    )
    out_path.with_suffix('.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
