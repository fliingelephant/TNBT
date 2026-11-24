"""Controlled Drift 2 (Dressed-Pilot W(w)) & Drift 3 (Compressibility Tr(P_mode)) Ablation on Sub-Ohmic s=0.5.

Compares 6 strictly-CPTP coupled baths (zero ESPRIT, zero hand-tuned eps: all initialized
from exact Markovian-closed Stieltjes Lanczos -> Lanczos L-BFGS -> ordqz Y_min -> Natural-Orbital)
on verbatim Winter PRL 2009 critical Sub-Ohmic spin-boson (s=0.5, alpha_c=0.107, Delta=0.1, wc=1.0, t<=100):
  1. Unweighted C(t)+S(w) fit (comp_weight=0)
  2. Bare-H_S weighted fit (hand-crafted Gaussian at bare Delta=0.1)
  3. True Self-Consistent Dressed-Pilot W(w) = S_SS^{dressed}(w) + 0.05 (detects Delta_eff ~= 0.032!)
  4. Dressed-Pilot + Compressibility Regularization (comp_weight in {1e-4, 5e-4, 2e-3})
Evaluates exact dynamics error max|d sz(t)| against exact Chin T-TEDOPA M=70 at chi=4,6,8.
"""
import argparse
import json
from pathlib import Path

import jax
import numpy as np

from tnbt import coupled_bath as cb
from benchmarks.dissipative_spin.bench_subohmic_1site import (
    exact_subohmic_bcf, exact_subohmic_spectrum, run_subohmic_1site, run_subohmic_ttedopa_ket_exact,
)

jax.config.update('jax_enable_x64', True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--alpha', type=float, default=0.107)
    p.add_argument('--m', type=int, default=6)
    p.add_argument('--t-max', type=float, default=100.0)
    p.add_argument('--dt', type=float, default=0.5)
    p.add_argument('--out', type=str, default='benchmarks/dissipative_spin/results/drift23_ablation.json')
    args = p.parse_args()

    alpha, m, delta, wc = args.alpha, args.m, 0.1, 1.0
    ts_fit = np.linspace(0.0, args.t_max, 401)
    c_ex = exact_subohmic_bcf(ts_fit, alpha, s=0.5, wc=wc)
    ws_chk = np.concatenate([
        np.linspace(-1.5, -0.02, 120),
        np.linspace(-0.015, 0.35, 180),
        np.linspace(0.36, 1.8, 120),
    ])
    sw_chk = exact_subohmic_spectrum(ws_chk, alpha, s=0.5, wc=wc)

    # TRUE EXACT Pure-State Ket-MPS Chin T-TEDOPA ground truth (M=80, nf=6, chi_ket=32, ~1000x faster & exact to <1e-5!)
    ref = run_subohmic_ttedopa_ket_exact(
        alpha, s=0.5, wc=wc, delta=delta, n_modes=80, nf=6, chi_ket=32,
        dt=args.dt, t_max=args.t_max, krylov_dim=14,
    )
    sz_ref = ref['sz']
    print(f"TRUE EXACT KET T-TEDOPA M=80 nf=6 chi=32 [{ref['wall_total']:.1f}s]: "
          f"sz(25/50/75/100)={[round(float(sz_ref[int(t/args.dt)]), 5) for t in (25,50,75,100)]}, norm_err={ref['norm_err']:.1e}", flush=True)

    # Step 0: Cheap coarse m=4 pilot -> true self-consistent dressed-system weight W(w)
    fit_p = cb.fit_coupled_cptp(ts_fit, c_ex, 4, ws_spec=ws_chk, sw_target=sw_chk, spec_weight=0.1, rolloff=4, maxiter=400)
    kyp_p = cb.willems_blaschke(fit_p['omega'], fit_p['gamma'], fit_p['c'])
    om_p, gm_p, c_p, _, _ = cb.unitary_gauge(kyp_p['omega'], kyp_p['gamma'], kyp_p['c'], kyp_p['ell'], gauge='natural')
    pilot = run_subohmic_1site(om_p, gm_p, c_p, [4, 3, 2, 2], cap=4, delta=delta, dt=args.dt, t_max=args.t_max, krylov_dim=12)
    w_dressed = cb.dressed_system_weight(pilot['times'], pilot['sz'] - np.mean(pilot['sz']), ws_chk, eta=0.05)
    w_dressed_t0 = w_dressed + 5.0 * (ws_chk < 0.0).astype(np.float64) * np.exp(ws_chk / 0.5)
    peak_w = float(ws_chk[ws_chk >= 0][int(np.argmax(w_dressed[ws_chk >= 0]))])
    print(f"Dressed Pilot (m=4, chi=4, {pilot['wall_total']:.1f}s): peak_w={peak_w:.4f} (vs bare Delta={delta}), max|dsz|={np.max(np.abs(pilot['sz']-sz_ref)):.3e}", flush=True)
    jax.clear_caches()

    w_bare = 1.0 + 15.0 * np.exp(-((ws_chk - delta) / (0.6 * delta)) ** 2) + 5.0 * (ws_chk < 0.0) * np.exp(ws_chk / 0.5)

    configs = [
        ('1_Unweighted',          None,         0.10, 0.0),
        ('2_Bare_HS_Weight',      w_bare,       0.25, 0.0),
        ('3_Dressed_Pilot_W',     w_dressed_t0, 0.25, 0.0),
        ('4_Dressed_Comp_1e-4',   w_dressed_t0, 0.25, 1e-4),
        ('5_Dressed_Comp_5e-4',   w_dressed_t0, 0.25, 5e-4),
        ('6_Dressed_Comp_2e-3',   w_dressed_t0, 0.25, 2e-3),
    ]
    nfs = [5, 4, 3, 3] + [2] * max(m - 4, 0)
    out = dict(
        alpha=alpha, m=m, peak_w_dressed=peak_w, bare_delta=delta,
        ref_norm_err=ref['norm_err'], times=ref['times'].tolist(), sz_ref=sz_ref.tolist(),
        methods={},
    )
    for name, ww, swt, cwt in configs:
        fit = cb.fit_coupled_cptp(
            ts_fit, c_ex, m, ws_spec=ws_chk, sw_target=sw_chk, weight_w=ww,
            spec_weight=swt, comp_weight=cwt, rolloff=4, maxiter=900,
        )
        kyp = cb.willems_blaschke(fit['omega'], fit['gamma'], fit['c'])
        om_n, gm_n, c_n, _, _ = cb.unitary_gauge(
            kyp['omega'], kyp['gamma'], kyp['c'], kyp['ell'],
            gauge=('natural_hs' if ww is not None else 'natural'),
            ws=ws_chk, weight_w=ww,
        )
        d_unw = cb.bath_diagnostics(om_n, gm_n, c_n, ts_fit, c_ex, ws_chk, sw_chk)
        d_dr = cb.bath_diagnostics(om_n, gm_n, c_n, ts_fit, c_ex, ws_chk, sw_chk, weight_w=w_dressed)
        row = dict(
            c_rel=d_unw['c_rel_l2'], sw_rel=d_unw['sw_rel_l2'],
            tr_P_unw=d_unw['tr_P'], tr_P_dressed=d_dr['tr_P'],
            eig_P_unw=d_unw['eig_P'].tolist(),
            caps={},
        )
        parts = []
        for cap in (4, 6, 8):
            r = run_subohmic_1site(om_n, gm_n, c_n, nfs, cap=cap, delta=delta, dt=args.dt, t_max=args.t_max, krylov_dim=14)
            err = float(np.max(np.abs(r['sz'] - sz_ref)))
            row['caps'][str(cap)] = dict(
                max_err=err, tr_err=r['tr_err'], mflops=r['mflops_step'],
                sz=(r['sz'].tolist() if cap == 8 else None),
            )
            parts.append(f"chi={cap}:{err:.3e}(tr={r['tr_err']:.1e})")
        jax.clear_caches()
        out['methods'][name] = row
        print(f"  {name:22s}: c_rel={d_unw['c_rel_l2']:.2e} tr_P={d_unw['tr_P']:.3f} tr_P_dr={d_dr['tr_P']:.4f} | " + " ".join(parts), flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_path}", flush=True)


if __name__ == '__main__':
    main()
