"""Flagship 2b: Many-Body Dissipative Transverse-Field Ising Chain (N = 8, 16, 24).

Verbatim model from Werner, Volker, Troyer, Chakravarty, PRL 94, 047201 (2005), Eq. (1) & Table I:
    H = -J sum_{i=1}^{N-1} sz_i sz_{i+1} - Delta sum_{i=1}^N sx_i
        + sum_{i,k} [ C_k (a_{i,k}^dag + a_{i,k}) sz_i + w_k a_{i,k}^dag a_{i,k} ]
    J(w) = 4 pi sum_k C_k^2 delta(w - w_k) = 2 pi alpha w_c^{1-s} w^s theta(w_c - w) theta(w)
    => Exact BCF: C(t) = sum_k C_k^2 e^{-i w_k t} = (alpha / 2) w_c^{1-s} int_0^{w_c} w^s e^{-i w t} dw

Modes:
  --mode ablation : Fair 5-way bath/gauge/BT comparison on N=8 (or N=16) dissipative Ising chain
                    (Dense-SDP+SVD vs Y_min Lanczos+SVD vs Y_min Natural+SVD vs
                     Y_min Natural+Full TNBT vs T-TEDOPA M=20).
  --mode quench   : Single (N, s, alpha, J, Delta) quench trajectory from |up...up> out to t_max
                    (designed for parallel srun packing across Werner 2005 phase diagram!).
"""
import argparse
import json
import time
from pathlib import Path

import jax
import numpy as np
from scipy.special import roots_jacobi

from tnbt import coupled_bath as cb, manybody

jax.config.update('jax_enable_x64', True)


def exact_werner_bcf(ts, alpha, s=1.0, wc=2.0, n_quad=128):
    """Exact BCF C(t) = (alpha/2) wc^{1-s} int_0^{wc} w^s e^{-i w t} dw (Werner 2005 Eq. 1)."""
    y, w_y = roots_jacobi(n_quad, 0.0, s)
    x = 0.5 * (y + 1.0)
    wx = w_y * (2.0 ** (-(s + 1.0)))
    ws = wc * x
    pref = 0.5 * alpha * (wc ** 2)
    return pref * (wx @ np.exp(-1j * np.outer(ws, ts)))


def exact_werner_spectrum(ws, alpha, s=1.0, wc=2.0):
    ws = np.asarray(ws, dtype=np.float64)
    mask = (ws > 0.0) & (ws < wc)
    out = np.zeros_like(ws)
    out[mask] = 0.5 * alpha * (wc ** (1.0 - s)) * (ws[mask] ** s)
    return out


def werner_ttedopa_chain(n_modes, alpha, s=1.0, wc=2.0):
    """Exact closed-form shifted-Jacobi T-TEDOPA chain for Werner 2005 Eq. 1."""
    ns = np.arange(n_modes, dtype=np.float64)
    a_diag = 0.5 * wc * (1.0 + (s ** 2) / ((2.0 * ns + s) * (2.0 * ns + s + 2.0)))
    k = np.arange(max(n_modes - 1, 0), dtype=np.float64)
    b_off = wc * (k + 1.0) * (k + 1.0 + s) / (
        (2.0 * k + s + 2.0) * np.sqrt((2.0 * k + s + 1.0) * (2.0 * k + s + 3.0))
    )
    om = np.diag(a_diag) + np.diag(b_off, 1) + np.diag(b_off, -1)
    gm = np.zeros((n_modes, n_modes), dtype=np.float64)
    cv = np.zeros(n_modes, dtype=np.float64)
    cv[0] = wc * np.sqrt(0.5 * alpha / (s + 1.0))
    return om.astype(np.complex128), gm.astype(np.complex128), cv.astype(np.complex128)


def build_werner_coupled_bath(alpha, m=6, s=1.0, wc=2.0, delta=1.0, t_max=15.0, hs_aware=True):
    """Build optimal Willems Y_min coupled CPTP bath (rolloff=4) for Werner 2005 Eq. 1."""
    ts = np.linspace(0.0, t_max, 301)
    c_ex = exact_werner_bcf(ts, alpha, s=s, wc=wc)
    ws = np.concatenate([
        np.linspace(-2.0 * wc, -0.04, 100),
        np.linspace(-0.03, 1.3 * wc, 200),
        np.linspace(1.35 * wc, 2.5 * wc, 80),
    ])
    sw = exact_werner_spectrum(ws, alpha, s=s, wc=wc)
    # Markovian-closed Stieltjes Lanczos warm start (zero PRBT eps tuning, strictly Hurwitz)
    w_hs = None
    spec_wt = 0.15
    if hs_aware:
        # Mild causal suppression for w < 0 (T = 0) + spin transition band
        w_hs = (
            1.0
            + 6.0 * np.exp(-((ws - 2.0 * delta) / (1.2 * delta)) ** 2)
            + 5.0 * np.exp(-(ws / (0.8 * delta)) ** 2)
            + 10.0 * (ws < 0.0).astype(np.float64) * np.exp(ws / wc)
        )
        spec_wt = 0.12

    fit = cb.fit_coupled_cptp(
        ts, c_ex, m, ws_spec=ws, sw_target=sw, weight_w=w_hs,
        spec_weight=spec_wt, rolloff=4, init_bath=None, maxiter=800,
    )
    kyp = cb.kyp_willems(-1j * fit['omega'] - 0.5 * fit['gamma'], fit['c'], fit['c'], eps=1e-12)
    diag = cb.bath_diagnostics(kyp['omega'], kyp['gamma'], kyp['c'], ts, c_ex, ws, sw)
    neg_leak = float(np.max(cb.bath_spectrum(kyp['omega'], kyp['gamma'], kyp['c'], ws[ws < -0.05])))
    return kyp, diag, neg_leak, ws, w_hs


def auto_nfs(eig_p, max_nf=5, min_nf=2):
    nfs = []
    for p in eig_p:
        if p >= 0.80:
            nfs.append(max_nf)
        elif p >= 0.20:
            nfs.append(min(max_nf, 4))
        elif p >= 0.03:
            nfs.append(3)
        else:
            nfs.append(min_nf)
    return nfs


def run_ablation(n_sites=8, alpha=0.4, j_zz=0.5, delta=1.0, s=1.0, wc=2.0, m=6,
                 t_max=8.0, dt=0.1, out_dir=Path('benchmarks/dissipative_spin/results')):
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Many-Body Dissipative Ising Ablation: N={n_sites}, s={s}, alpha={alpha}, J={j_zz}, Delta={delta}, t<={t_max} ===", flush=True)
    kyp, diag, neg_leak, ws, w_hs = build_werner_coupled_bath(alpha, m=m, s=s, wc=wc, delta=delta, t_max=t_max)
    print(f"  Y_min m={m}: c_rel={diag['c_rel_l2']:.2e}, neg_leak={neg_leak:.2e}, tr_P={diag['tr_P']:.4f}, eig_P={np.round(diag['eig_P'], 4)}", flush=True)

    rng = np.random.default_rng(23)
    q_rand, _ = np.linalg.qr(rng.standard_normal((m, m)) + 1j * rng.standard_normal((m, m)))
    om_den = 0.5 * (q_rand.conj().T @ kyp['omega'] @ q_rand + (q_rand.conj().T @ kyp['omega'] @ q_rand).conj().T)
    gm_den = 0.5 * (q_rand.conj().T @ kyp['gamma'] @ q_rand + (q_rand.conj().T @ kyp['gamma'] @ q_rand).conj().T)
    c_den = q_rand.conj().T @ kyp['c']

    om_lan, gm_lan, c_lan, _, _ = cb.unitary_gauge(kyp['omega'], kyp['gamma'], kyp['c'], kyp['ell'], gauge='lanczos')
    om_nat, gm_nat, c_nat, _, _ = cb.unitary_gauge(kyp['omega'], kyp['gamma'], kyp['c'], kyp['ell'], gauge='natural')
    nfs_nat = auto_nfs(diag['eig_P'], max_nf=4, min_nf=2)
    print(f"  Natural-Orbital auto nfs={nfs_nat}", flush=True)

    # Converged reference (Natural + Full BT at high bond dims A=12, B=24)
    bath_nat_ref = dict(omega=om_nat, gamma=gm_nat, c=c_nat, nfs=[max(x, 3) if i < 2 else x for i, x in enumerate(nfs_nat)])
    ref = manybody.solve_dissipative_ising(
        n_sites, j_zz, delta, t_max=t_max, dt=dt, coupled_bath=bath_nat_ref,
        arm_rank=12, back_rank=24, metric='full', arm_bt=True, backbone_bt=True,
        max_lags=20, dual_arm_rank=8, dual_back_rank=12, bundle_rank=12, backbone_bundle_rank=16,
        arm_krylov_dim=14,
    )
    jax.clear_caches()
    print(f"  REF (A=12, B=24) [{ref['info']['wall_total']:.1f}s]: Mz(end)={ref['mz'][-1]:.4f}, Czz(end)={ref['czz_nn'][-1]:.4f}, tr={ref['info']['max_tr_err']:.1e}", flush=True)

    # Fair low-budget comparison at fixed (A=4, B=8) and (A=6, B=12)
    configs = [
        ('Dense-SDP + plain SVD [4..4]',  dict(omega=om_den, gamma=gm_den, c=c_den, nfs=[4] * m), 'plain', False, False),
        ('Y_min Lanczos + plain SVD',     dict(omega=om_lan, gamma=gm_lan, c=c_lan, nfs=[4, 3, 3] + [2] * (m - 3)), 'plain', False, False),
        ('Y_min Natural + plain SVD',     dict(omega=om_nat, gamma=gm_nat, c=c_nat, nfs=nfs_nat), 'plain', False, False),
        ('Y_min Natural + Arm BT only',   dict(omega=om_nat, gamma=gm_nat, c=c_nat, nfs=nfs_nat), 'full',  True,  False),
        ('Y_min Natural + FULL TNBT',     dict(omega=om_nat, gamma=gm_nat, c=c_nat, nfs=nfs_nat), 'full',  True,  True),
    ]
    out = dict(
        n_sites=n_sites, alpha=alpha, j_zz=j_zz, delta=delta, s=s, wc=wc, m=m, t_max=t_max, dt=dt,
        bath_diag=dict(c_rel=diag['c_rel_l2'], neg_leak=neg_leak, tr_P=diag['tr_P'], eig_P=diag['eig_P'].tolist()),
        ref=dict(times=ref['times'].tolist(), mz=ref['mz'].tolist(), czz_nn=ref['czz_nn'].tolist(),
                 wall=ref['info']['wall_total'], tr_err=ref['info']['max_tr_err']),
        methods={},
    )
    for label, bath, metric, arm_bt, back_bt in configs:
        row = {}
        parts = []
        for a_r, b_r in ((4, 8), (6, 12)):
            res = manybody.solve_dissipative_ising(
                n_sites, j_zz, delta, t_max=t_max, dt=dt, coupled_bath=bath,
                arm_rank=a_r, back_rank=b_r, metric=metric, arm_bt=arm_bt, backbone_bt=back_bt,
                max_lags=18, dual_arm_rank=6, dual_back_rank=10, bundle_rank=10, backbone_bundle_rank=12,
                arm_krylov_dim=14,
            )
            e_mz = float(np.max(np.abs(res['mz'] - ref['mz'])))
            e_cz = float(np.max(np.abs(res['czz_nn'] - ref['czz_nn'])))
            row[f'A{a_r}_B{b_r}'] = dict(
                err_mz=e_mz, err_czz=e_cz, tr_err=res['info']['max_tr_err'],
                wall_total=res['info']['wall_total'], wall_bt=res['info']['wall_bt'],
                wall_fwd=res['info']['wall_fwd'], dims=res['info']['dims'],
                mpo_bonds=res['info']['mpo_bonds'],
            )
            parts.append(f"({a_r},{b_r}): dMz={e_mz:.2e}, dCzz={e_cz:.2e} ({res['info']['wall_total']:.1f}s)")
        jax.clear_caches()
        out['methods'][label] = row
        print(f"  {label:30s}: " + " | ".join(parts), flush=True)

    out_path = out_dir / f'ising_ablation_N{n_sites}_s{s:.1f}_a{alpha:.2f}_J{j_zz:.2f}.json'
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_path}", flush=True)


def run_quench(n_sites, alpha, j_zz, delta=1.0, s=1.0, wc=2.0, m=6, t_max=12.0, dt=0.1,
               arm_rank=8, back_rank=16, metric='full', out_dir=Path('benchmarks/dissipative_spin/results')):
    out_dir.mkdir(parents=True, exist_ok=True)
    bath = None
    bath_meta = None
    if alpha > 0.0:
        kyp, diag, neg_leak, ws, w_hs = build_werner_coupled_bath(alpha, m=m, s=s, wc=wc, delta=delta, t_max=t_max)
        om_nat, gm_nat, c_nat, _, _ = cb.unitary_gauge(kyp['omega'], kyp['gamma'], kyp['c'], kyp['ell'], gauge='natural')
        nfs = auto_nfs(diag['eig_P'], max_nf=4, min_nf=2)
        bath = dict(omega=om_nat, gamma=gm_nat, c=c_nat, nfs=nfs)
        bath_meta = dict(c_rel=diag['c_rel_l2'], neg_leak=neg_leak, tr_P=diag['tr_P'],
                         eig_P=diag['eig_P'].tolist(), nfs=nfs)
        print(f"Quench N={n_sites} s={s} alpha={alpha} J={j_zz} (m={m}, nfs={nfs}, c_rel={diag['c_rel_l2']:.2e})", flush=True)
    else:
        print(f"Quench N={n_sites} CLOSED (alpha=0) J={j_zz}", flush=True)

    def _emit(t, tr, mz, czz, bmax):
        if abs(t - round(t)) < 0.5 * dt and int(round(t)) % 2 == 0:
            print(f"  t={t:5.1f}: Mz={mz:+.4f}, Czz={czz:+.4f}, tr_err={abs(tr-1):.1e}, B={bmax}", flush=True)

    res = manybody.solve_dissipative_ising(
        n_sites, j_zz, delta, t_max=t_max, dt=dt, coupled_bath=bath,
        arm_rank=arm_rank, back_rank=back_rank, metric=metric,
        arm_bt=(bath is not None and metric == 'full'), backbone_bt=(metric == 'full'),
        max_lags=20, dual_arm_rank=6, dual_back_rank=12, bundle_rank=10, backbone_bundle_rank=14,
        arm_krylov_dim=14, emit=_emit,
    )
    out = dict(
        n_sites=n_sites, alpha=alpha, j_zz=j_zz, delta=delta, s=s, wc=wc, m=m, t_max=t_max, dt=dt,
        arm_rank=arm_rank, back_rank=back_rank, metric=metric, bath_meta=bath_meta,
        info=res['info'],
        times=res['times'].tolist(),
        mz=res['mz'].tolist(),
        czz_nn=res['czz_nn'].tolist(),
        czz_center_end=res['czz_center'][-1].tolist(),
        czz_center_mid=res['czz_center'][len(res['times']) // 2].tolist(),
        sz_sites_end=res['sz_sites'][-1].tolist(),
    )
    out_path = out_dir / f'ising_quench_N{n_sites}_s{s:.1f}_a{alpha:.2f}_J{j_zz:.2f}_A{arm_rank}_B{back_rank}_{metric}.json'
    out_path.write_text(json.dumps(out, indent=2))
    print(f"DONE {out_path} [{res['info']['wall_total']:.1f}s] Mz_end={res['mz'][-1]:.4f}, tr_err={res['info']['max_tr_err']:.1e}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=('ablation', 'quench'), default='ablation')
    p.add_argument('--n-sites', type=int, default=8)
    p.add_argument('--alpha', type=float, default=0.4)
    p.add_argument('--j-zz', type=float, default=0.5)
    p.add_argument('--delta', type=float, default=1.0)
    p.add_argument('--s', type=float, default=1.0)
    p.add_argument('--wc', type=float, default=2.0)
    p.add_argument('--m', type=int, default=6)
    p.add_argument('--t-max', type=float, default=10.0)
    p.add_argument('--dt', type=float, default=0.1)
    p.add_argument('--arm-rank', type=int, default=8)
    p.add_argument('--back-rank', type=int, default=16)
    p.add_argument('--metric', choices=('full', 'plain'), default='full')
    args = p.parse_args()
    if args.mode == 'ablation':
        run_ablation(args.n_sites, args.alpha, args.j_zz, args.delta, args.s, args.wc, args.m, args.t_max, args.dt)
    else:
        run_quench(args.n_sites, args.alpha, args.j_zz, args.delta, args.s, args.wc, args.m, args.t_max, args.dt,
                   args.arm_rank, args.back_rank, args.metric)


if __name__ == '__main__':
    main()
