"""CLI runner for N-QD waveguide superradiance + GaAs 4 K super-Ohmic phonon bath (CCTEMPO arXiv:2610.10259 Fig. 4)."""
import argparse
import json
import math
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

from benchmarks.qd_superradiance import models
from tnbt import manybody

_PS_TO_FS = 1000.0
_MEV_TO_RAD_FS = 1.519267447878626e-3  # 1 meV / hbar in rad/fs


def max_rss_mb():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024.0 * 1024.0) if sys.platform == 'darwin' else rss / 1024.0


def default_t_max_ps(n_sites, gamma_inv_ps):
    """Cover ~3.5x the Dicke peak delay time tau_d ~ ln(N)/(N*gamma), bounded cleanly."""
    tau_d = gamma_inv_ps * math.log(max(n_sites, 2)) / n_sites
    return round(max(12.0, 3.5 * tau_d + 2.0 * gamma_inv_ps / n_sites), 2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n-sites', type=int, default=8)
    p.add_argument('--gamma-inv-ps', type=float, default=50.0)
    p.add_argument('--t-max-ps', type=float, default=-1.0)
    p.add_argument('--dt-ps', type=float, default=0.5)
    p.add_argument('--temp-k', type=float, default=4.0)
    p.add_argument('--phonons', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--w-max-rad-ps', type=float, default=10.5)
    p.add_argument('--detuning-std-mev', type=float, default=0.0)
    p.add_argument('--detuning-seed', type=int, default=0)
    p.add_argument('--degree', type=int, default=3)
    p.add_argument('--arm-rank', type=int, default=6)
    p.add_argument('--back-rank', type=int, default=16)
    p.add_argument('--metric', default='full', choices=['plain', 'local', 'full'])
    p.add_argument('--backbone-bt', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--protect-trace', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--skip-whitening', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--dual-guide', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--basis', default='bargmann', choices=['bargmann', 'wh'])
    p.add_argument('--dual-arm-rank', type=int, default=8)
    p.add_argument('--dual-back-rank', type=int, default=16)
    p.add_argument('--bundle-rank', type=int, default=12)
    p.add_argument('--backbone-bundle-rank', type=int, default=16)
    p.add_argument('--max-lags', type=int, default=0, help='0 = auto from bath memory window (~5 ps / dt)')
    p.add_argument('--k-exp', type=int, default=4)
    p.add_argument('--krylov-dim', type=int, default=10)
    p.add_argument('--n-substeps', type=int, default=0, help='0 = auto')
    p.add_argument('--save', required=True)
    args = p.parse_args()

    t_max_ps = args.t_max_ps if args.t_max_ps > 0.0 else default_t_max_ps(args.n_sites, args.gamma_inv_ps)
    gamma_inv_fs = 1.0 / (args.gamma_inv_ps * _PS_TO_FS)

    if args.phonons:
        bath, bath_diag = models.discretize_gaas_midpoint(
            t_max_ps=t_max_ps, temp_k=args.temp_k, w_max_rad_ps=args.w_max_rad_ps,
        )
        # Physical bath memory time tau_mem: last time where |C(t)|/|C(0)| >= 1e-3 (~4.5 ps for GaAs 4K).
        # Capping backward lags to ~tau_mem prevents ballistic rank inflation on undamped continuum modes.
        t_chk = np.linspace(0.0, 15.0, 301)
        c_chk, _, _ = models.exact_gaas_bcf(t_chk, temp_k=args.temp_k)
        above = np.where(np.abs(c_chk) / abs(c_chk[0]) >= 1e-3)[0]
        tau_mem_ps = float(t_chk[above[-1]]) if len(above) else 5.0
        max_lags = args.max_lags if args.max_lags > 0 else max(4, min(14, int(round(max(4.5, tau_mem_ps) / args.dt_ps))))
    else:
        bath, bath_diag = None, dict(n_modes=0)
        max_lags = args.max_lags if args.max_lags > 0 else 20

    if args.detuning_std_mev > 0.0:
        rng = np.random.default_rng(args.detuning_seed)
        det_mev = rng.normal(0.0, args.detuning_std_mev, size=args.n_sites)
        det_mev -= np.mean(det_mev)
        det_rad_fs = det_mev * _MEV_TO_RAD_FS
    else:
        det_mev = np.zeros(args.n_sites, dtype=np.float64)
        det_rad_fs = None

    print(
        f"QD Superradiance N={args.n_sites} | gamma^-1={args.gamma_inv_ps} ps | t_max={t_max_ps} ps, dt={args.dt_ps} ps | "
        f"phonons={args.phonons} (M={bath_diag['n_modes']}, D={args.degree}) | det_std={args.detuning_std_mev} meV | "
        f"metric={args.metric} bbt={args.backbone_bt} (A={args.arm_rank}, B={args.back_rank})",
        flush=True,
    )
    if args.phonons:
        print(
            f"  Bath: t_rec={bath_diag['t_rec_ps']:.1f}ps, bcf_err={bath_diag['max_bcf_err_rel']:.2e}, "
            f"ibm_err={bath_diag['max_ibm_err']:.2e}, alpha_max={bath_diag['alpha_max']:.4f}, Gamma_phi=0",
            flush=True,
        )

    if flops is not None:
        flops.TOTAL[0] = 0.0
    t_start = time.perf_counter()
    t_step1 = [None]
    n_steps = int(round(t_max_ps / args.dt_ps))
    log_every = max(1, n_steps // 6)

    def emit(t_fs, tr_f, nex_f, inten_fs, b_max, pops_np):
        step_i = int(round(t_fs / (args.dt_ps * _PS_TO_FS)))
        if step_i == 1 and t_step1[0] is None:
            t_step1[0] = time.perf_counter()
        if step_i > 0 and (step_i % log_every == 0 or step_i == n_steps):
            el = time.perf_counter() - t_start
            i0 = args.n_sites / args.gamma_inv_ps
            i_ps = inten_fs * _PS_TO_FS
            print(
                f"  [t={t_fs/1000.0:6.2f} ps, {el:6.1f}s] N_ex={nex_f:6.3f}, I/I0={i_ps/i0:6.4f}, "
                f"max_b={b_max:2d}, tr_err={abs(tr_f-1.0):.2e}",
                flush=True,
            )

    res = manybody.solve_superradiance(
        args.n_sites,
        gamma_inv_fs,
        t_max_fs=t_max_ps * _PS_TO_FS,
        step_fs=args.dt_ps * _PS_TO_FS,
        bath=bath,
        detunings_rad_fs=det_rad_fs,
        degree=args.degree,
        arm_rank=args.arm_rank,
        back_rank=args.back_rank,
        metric=args.metric,
        backbone_bt=args.backbone_bt,
        protect_trace=args.protect_trace,
        skip_whitening=args.skip_whitening,
        dual_guide=args.dual_guide,
        basis=args.basis,
        dual_arm_rank=args.dual_arm_rank,
        dual_back_rank=args.dual_back_rank,
        bundle_rank=args.bundle_rank,
        backbone_bundle_rank=args.backbone_bundle_rank,
        max_lags=max_lags,
        k_exp=args.k_exp,
        krylov_dim=args.krylov_dim,
        n_substeps=(None if args.n_substeps <= 0 else args.n_substeps),
        emit=emit,
    )
    t_end = time.perf_counter()
    wall_total = t_end - t_start
    t_setup_jit = (t_step1[0] - t_start) if t_step1[0] is not None else float('nan')
    wall_exec = (t_end - t_step1[0]) if t_step1[0] is not None else wall_total
    flops_t = (flops.TOTAL[0] / 1e12) if flops is not None else float('nan')
    rss_mb = max_rss_mb()

    times_ps = res['times_fs'] / _PS_TO_FS
    intensity_ps = res['intensity_inv_fs'] * _PS_TO_FS
    i0_ps = args.n_sites / args.gamma_inv_ps

    # Exact no-phonon Dicke reference on identical time grid (and dense grid for exact peak I*)
    nex_dicke, inten_dicke = models.exact_dicke_reference(args.n_sites, args.gamma_inv_ps, times_ps)
    dense_t = np.linspace(0.0, t_max_ps, 2001)
    _, inten_dicke_dense = models.exact_dicke_reference(args.n_sites, args.gamma_inv_ps, dense_t)
    i_star_dicke = float(np.max(inten_dicke_dense))
    t_star_dicke = float(dense_t[int(np.argmax(inten_dicke_dense))])

    peak_idx = int(np.argmax(intensity_ps))
    i_star = float(intensity_ps[peak_idx])
    t_star = float(times_ps[peak_idx])
    ratio_peak = i_star / i_star_dicke

    # Also compute -d(N_ex)/dt check (consistency between gamma<L^dag L> and -dN_ex/dt)
    d_nex_dt = -np.gradient(res['n_ex'], times_ps)
    consist_err = float(np.max(np.abs(d_nex_dt[2:-2] - intensity_ps[2:-2])) / max(i_star, 1e-12))

    print(
        f"DONE wall={wall_total:.1f}s (setup+jit={t_setup_jit:.1f}s, exec={wall_exec:.1f}s) | "
        f"flops={flops_t:.3f}T | rss={rss_mb:.0f}MB | tr_err={res['info']['max_tr_err']:.2e} | "
        f"I*/I0={i_star/i0_ps:.4f} (Dicke={i_star_dicke/i0_ps:.4f}) | I*_4K/I*={ratio_peak:.4f} @ t*={t_star:.2f}ps "
        f"(Dicke t*={t_star_dicke:.2f}ps) | lags={res['info'].get('lags_used')}",
        flush=True,
    )

    out_path = Path(args.save)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = dict(
        args=vars(args),
        t_max_ps=t_max_ps,
        bath_diag=bath_diag,
        info=res['info'],
        wall_total_s=wall_total,
        t_setup_jit_s=t_setup_jit,
        wall_exec_s=wall_exec,
        flops_T=flops_t,
        max_rss_mb=rss_mb,
        i_star_ps=i_star,
        i_star_over_i0=i_star / i0_ps,
        t_star_ps=t_star,
        i_star_dicke_ps=i_star_dicke,
        i_star_dicke_over_i0=i_star_dicke / i0_ps,
        t_star_dicke_ps=t_star_dicke,
        i_ratio_over_dicke=ratio_peak,
        d_nex_dt_consistency=consist_err,
    )
    if not args.phonons and args.detuning_std_mev == 0.0:
        summary['dicke_rel_nex_err'] = float(np.max(np.abs(res['n_ex'] - nex_dicke)) / args.n_sites)
        summary['dicke_rel_int_err'] = float(np.max(np.abs(intensity_ps - inten_dicke)) / i_star_dicke)
    np.savez(
        out_path,
        times_ps=times_ps,
        traces=res['traces'],
        pops=res['pops'],
        n_ex=res['n_ex'],
        intensity_ps=intensity_ps,
        nex_dicke=nex_dicke,
        intensity_dicke_ps=inten_dicke,
        max_bonds=res['max_bonds'],
        detunings_mev=det_mev,
        meta=json.dumps(summary),
    )
    out_path.with_suffix('.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
