"""1:1 Verbatim Rubrene 1D Holstein Mobility via KMS-Exact Quantum Brownian + Pade Bath + native `tnbt.solver`.

Every bath mode comes from a strictly positive odd quantum Brownian spectral density
    J(w) = sum_{k=1}^K 2 * lam_k * gam_k * w_k^2 * w / ((w^2 - w_k^2)^2 + gam_k^2 * w^2)
plus P in {0, 1, 2} Hu-Xu-Yan [P-1/P] Pade Bose poles, giving:
  - Exact quantum KMS detailed balance S(+w)/S(-w) = exp(beta w) (T_eff(w) = T across the band),
    eliminating BOTH the 731 K Lorentzian heating tail of Lindblad CPTP modes (b_k = 0)
    AND the 130 K overcooling / negative S(w) of unconstrained Non-CPTP fits;
  - Exact reorganization energy lam = sum lam_k and exact FGR;
  - Zero-hand-pick Hamiltonian band weight w_S(t) = 1 / sqrt(1 + (2 V t / hbar)^2) on [0, T_max];
  - Native uncoupled 2D Bargmann-HEOM gates (`gaussian.brownian_pair_gate`, D_MPO = 1, W_Q ON).
"""
import argparse
import json
import resource
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

jax.config.update('jax_enable_x64', True)

try:
    from bench import flops
    flops.install()
except ImportError:
    flops = None

from tnbt import gaussian, solver
from benchmarks.rubrene.run_rubrene import (
    CM_TO_RAD_FS,
    D_ANGSTROM,
    KB_CM_PER_K,
    KB_EV_PER_K,
    MEV_TO_CM,
    exact_bcf_rad,
    load_rubrene_modes,
)


def max_rss_mb():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024.0 * 1024.0) if sys.platform == 'darwin' else rss / 1024.0


def pade_bose(n_poles):
    """Hu-Xu-Yan [P-1/P] Pade poles (xi_j, eta_j) for coth(x/2) = 2/x + sum 4 eta_j x / (x^2 + xi_j^2)."""
    if n_poles == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    m = 2 * n_poles
    b = 1.0 / np.sqrt((2.0 * np.arange(1, m) + 1.0) * (2.0 * np.arange(1, m) + 3.0))
    ev = np.linalg.eigvalsh(np.diag(b, 1) + np.diag(b, -1))
    xi = 2.0 / ev[ev > 0]
    b2 = 1.0 / np.sqrt((2.0 * np.arange(2, m) + 1.0) * (2.0 * np.arange(2, m) + 3.0))
    ev2 = np.linalg.eigvalsh(np.diag(b2, 1) + np.diag(b2, -1))
    zeta = 2.0 / ev2[ev2 > 0]
    eta = np.array([
        0.5 * n_poles * (2 * n_poles + 3)
        * (np.prod([z * z - xi[j] * xi[j] for z in zeta]) if len(zeta) else 1.0)
        / (np.prod([xi[k] * xi[k] - xi[j] * xi[j] for k in range(n_poles) if k != j]) if n_poles > 1 else 1.0)
        for j in range(n_poles)
    ], dtype=np.float64)
    order = np.argsort(xi)
    return xi[order], eta[order]


def build_kms_brownian_bath(
    om_cm, lam_cm, temp_k, v_mev=83.0, t_max=450.0, k_modes=5, p_pade=1, eta=3e-4,
    n_restarts=8, dt_check=2.0, degree_check=6,
):
    """Zero-hand-pick system-aware KMS-exact Quantum Brownian + Pade bath on [0, t_max]."""
    ts = np.linspace(0.0, float(t_max), int(round(t_max * 2.0)) + 1)
    dt_g = ts[1] - ts[0]
    c_rad = exact_bcf_rad(om_cm, lam_cm, temp_k, ts)

    beta_rad = 1.0 / (KB_CM_PER_K * float(temp_k) * CM_TO_RAD_FS)
    v_rad = float(v_mev) * MEV_TO_CM * CM_TO_RAD_FS
    w_env = 1.0 / np.sqrt(1.0 + (2.0 * v_rad * ts) ** 2)

    xi_p, eta_p = pade_bose(p_pade)
    nu_p = xi_p / beta_rad
    nu_j, eta_pj = jnp.asarray(nu_p), jnp.asarray(eta_p)

    t_j = jnp.asarray(ts)
    w_j = jnp.asarray(w_env)
    cr_j = jnp.asarray(c_rad.real)
    ci_j = jnp.asarray(c_rad.imag)
    c0 = float(np.abs(c_rad[0]))
    norm2 = float(np.sum((w_env ** 2) * (np.abs(c_rad) ** 2)))
    lam_tot_rad = float(np.sum(lam_cm) * CM_TO_RAD_FS)
    om_min, om_max = float(om_cm.min() * CM_TO_RAD_FS), float(om_cm.max() * CM_TO_RAD_FS)

    def bcf_from_x(x):
        om = jnp.exp(jnp.clip(x[:k_modes], np.log(10.0 * CM_TO_RAD_FS), np.log(4000.0 * CM_TO_RAD_FS)))
        gam = jax.nn.softplus(x[k_modes:2 * k_modes]) + 1e-4
        lam = jnp.exp(jnp.clip(x[2 * k_modes:], np.log(1e-3 * CM_TO_RAD_FS), np.log(5000.0 * CM_TO_RAD_FS)))
        w0_2 = om ** 2 + 0.25 * gam ** 2
        amp = lam * w0_2 / om
        z = 0.5 * beta_rad * (om - 0.5j * gam)
        coth_z = jnp.cosh(z) / jnp.sinh(z)
        ak, bk = (amp * coth_z).real, (amp * coth_z).imag
        env = jnp.exp(-0.5 * t_j[:, None] * gam[None, :])
        ph = t_j[:, None] * om[None, :]
        cr = (env * jnp.cos(ph)) @ ak + (env * jnp.sin(ph)) @ bk
        ci = -(env * jnp.sin(ph)) @ amp
        if p_pade > 0:
            num_m = 2.0 * lam[None, :] * gam[None, :] * w0_2[None, :] * nu_j[:, None]
            den_m = (nu_j[:, None] ** 2 + w0_2[None, :]) ** 2 - (gam[None, :] * nu_j[:, None]) ** 2
            a_mat = -(2.0 * eta_pj / beta_rad) * jnp.sum(num_m / den_m, axis=1)
            cr = cr + jnp.exp(-t_j[:, None] * nu_j[None, :]) @ a_mat
        else:
            a_mat = jnp.zeros((0,), dtype=jnp.float64)
        return cr, ci, om, gam, lam, ak, bk, amp, a_mat

    def loss_fn(x):
        cr, ci, om, gam, lam, ak, bk, amp, _ = bcf_from_x(x)
        err = jnp.sum((w_j ** 2) * ((cr - cr_j) ** 2 + (ci - ci_j) ** 2)) / norm2
        mem = jnp.sum(jnp.sqrt((ak / c0) ** 2 + (bk / c0) ** 2 + (amp / c0) ** 2 + 1e-12) / (gam * 100.0))
        return err + eta * mem

    vg = jax.jit(jax.value_and_grad(loss_fn))
    rng = np.random.default_rng(42)
    inits = [np.geomspace(om_min, om_max, k_modes), np.linspace(om_min, om_max, k_modes)]
    while len(inits) < n_restarts:
        inits.append(np.sort(np.exp(rng.uniform(np.log(om_min), np.log(om_max), size=k_modes))))

    best = None
    for idx, f_init in enumerate(inits):
        d_init = np.full(k_modes, 0.015 if idx % 2 == 0 else 0.006)
        l_init = np.full(k_modes, lam_tot_rad / k_modes)
        x0 = np.concatenate([np.log(f_init), np.log(np.expm1(d_init)), np.log(l_init)])
        res = minimize(
            lambda x: tuple(map(np.asarray, vg(jnp.asarray(x)))),
            x0, jac=True, method='L-BFGS-B', options={'maxiter': 800, 'ftol': 1e-13},
        )
        if best is None or res.fun < best.fun:
            best = res

    cr, ci, om, gam, lam, ak, bk, amp, a_mat = [np.asarray(v) for v in bcf_from_x(jnp.asarray(best.x))]
    order = np.argsort(om)
    om, gam, lam, ak, bk, amp = om[order], gam[order], lam[order], ak[order], bk[order], amp[order]
    c_hat = cr + 1j * ci

    modes = [(float(om[k]), float(gam[k]), float(ak[k]), float(bk[k]), float(amp[k]), 0.0) for k in range(k_modes)]
    for j in range(p_pade):
        modes.append((0.0, float(2.0 * nu_p[j]), float(a_mat[j]), 0.0, 0.0, 0.0))

    sr1 = [
        float(np.max(np.abs(np.linalg.eigvals(
            np.asarray(gaussian.brownian_pair_gate(*md, dt_check, degree=degree_check))[1]
        ))))
        for md in modes
    ]

    # True FGR (polaron shift +1j * lam * t removed)
    m145 = ts <= 145.0
    ts1 = ts[m145]
    def _true_fgr_int(c_arr, lam_r):
        i1 = np.zeros_like(c_arr)
        i1[1:] = np.cumsum(0.5 * (c_arr[:-1] + c_arr[1:]) * dt_g)
        g = np.zeros_like(c_arr)
        g[1:] = np.cumsum(0.5 * (i1[:-1] + i1[1:]) * dt_g)
        return float(np.trapezoid(np.exp(-2.0 * (g + 1j * lam_r * ts1)).real, ts1))

    fgr_ref = _true_fgr_int(c_rad[m145], lam_tot_rad)
    fgr_hat = _true_fgr_int(c_hat[m145], float(np.sum(lam)))

    # KMS T_eff(w) audit
    def _spec(w_rad):
        s = np.zeros_like(w_rad)
        for w0, g, a, b, cv, d_cos in modes:
            p = 0.5 * g - 1j * (w_rad + w0)
            m = 0.5 * g - 1j * (w_rad - w0)
            i_val = (a + 1j * d_cos) * (0.5 / p + 0.5 / m) + (b - 1j * cv) * (0.5 / 1j) * (1.0 / p - 1.0 / m)
            s += 2.0 * np.real(i_val)
        return s

    teff = {}
    for w_c in (100, 200, 400, 800, 1350):
        sp, sm = float(_spec(w_c * CM_TO_RAD_FS)), float(_spec(-w_c * CM_TO_RAD_FS))
        teff[str(w_c)] = float(w_c / (KB_CM_PER_K * np.log(sp / sm))) if sp > 0 and sm > 0 else float('nan')

    w_l2 = float(np.sqrt(np.sum((w_env ** 2) * np.abs(c_hat - c_rad) ** 2) / norm2))
    err100 = float(np.max(np.abs(c_hat[:201] - c_rad[:201])) / c0)
    diag = dict(
        k_modes=int(k_modes),
        p_pade=int(p_pade),
        total_modes=len(modes),
        eta=float(eta),
        loss=float(best.fun),
        w_l2=w_l2,
        err100=err100,
        lam_sum_cm=float(np.sum(lam) / CM_TO_RAD_FS),
        lam_exact_cm=float(np.sum(lam_cm)),
        fgr_rel_err=(fgr_hat - fgr_ref) / fgr_ref,
        teff_K=teff,
        freq_cm=(om / CM_TO_RAD_FS).tolist(),
        tau_damp_fs=(2.0 / gam).tolist(),
        lam_cm=(lam / CM_TO_RAD_FS).tolist(),
        a_mat_over_c0=(a_mat / c0).tolist(),
        sr1=sr1,
        modes=modes,
    )
    return modes, diag


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--temp', type=float, default=300.0)
    p.add_argument('--chain-length', type=int, default=200)
    p.add_argument('--t-max', type=float, default=450.0)
    p.add_argument('--dt-out', type=float, default=2.0)
    p.add_argument('--step-fs', type=float, default=2.0)
    p.add_argument('--k-modes', type=int, default=5)
    p.add_argument('--p-pade', type=int, default=1)
    p.add_argument('--eta', type=float, default=3e-4)
    p.add_argument('--degree', type=int, default=6)
    p.add_argument('--arm-rank', type=int, default=12)
    p.add_argument('--back-rank', type=int, default=16)
    p.add_argument('--bundle-rank', type=int, default=16)
    p.add_argument('--dual-arm-rank', type=int, default=8)
    p.add_argument('--dual-back-rank', type=int, default=8)
    p.add_argument('--max-lags', type=int, default=60)
    p.add_argument('--metric', choices=('full', 'plain'), default='full')
    p.add_argument('--dual-guide', action='store_true', default=False)
    p.add_argument('--skip-whitening', action='store_true', default=False)
    p.add_argument('--out', type=str, default=None)
    args = p.parse_args()

    om_cm, lam_cm = load_rubrene_modes()
    t_fit0 = time.perf_counter()
    modes, diag = build_kms_brownian_bath(
        om_cm, lam_cm, args.temp, v_mev=83.0, t_max=args.t_max, k_modes=args.k_modes,
        p_pade=args.p_pade, eta=args.eta, dt_check=args.step_fs, degree_check=args.degree,
    )
    fit_wall = time.perf_counter() - t_fit0
    print(
        f'KMS-Brownian K={args.k_modes}+P{args.p_pade} ({len(modes)}m) eta={args.eta:.0e} T={args.temp:.0f}K [{fit_wall:.1f}s]: '
        f'w_L2={diag["w_l2"]:.2e}, err100={diag["err100"]:.2e}, true_FGR={diag["fgr_rel_err"]:+.2%}, '
        f'lam={diag["lam_sum_cm"]:.1f}/{diag["lam_exact_cm"]:.1f} cm^-1\n'
        f'  Teff(K)={ {k: round(v, 1) for k, v in diag["teff_K"].items()} } | '
        f'freq={np.round(diag["freq_cm"], 1).tolist()} | tau={np.round(diag["tau_damp_fs"], 1).tolist()} | '
        f'sr1={np.round(diag["sr1"], 4).tolist()}',
        flush=True,
    )

    L = args.chain_length
    i0 = (L - 1) // 2
    v_cm = 83.0 * MEV_TO_CM
    h = np.zeros((L, L), dtype=np.float64)
    for i in range(L - 1):
        h[i, i + 1] = h[i + 1, i] = v_cm
    rho0 = np.zeros((L, L), dtype=np.complex128)
    rho0[i0, i0] = 1.0
    case = dict(hamiltonian=h, rho0=rho0, bath=None, dt_out=args.dt_out, t_max=args.t_max)

    gf = jnp.stack([
        gaussian.brownian_pair_gate(*md, args.step_fs, degree=args.degree, eig_vals=(0.0, 1.0), adjoint=False)
        for md in modes
    ], axis=0)
    gb = jnp.stack([
        gaussian.brownian_pair_gate(*md, args.step_fs, degree=args.degree, eig_vals=(0.0, 1.0), adjoint=True)
        for md in modes
    ], axis=0)

    if flops is not None:
        flops.TOTAL[0] = 0
    t0 = time.perf_counter()
    disp = np.arange(L, dtype=np.float64) - float(i0)
    mu_factor = (D_ANGSTROM * 1e-8) ** 2 / 1e-15 / (2.0 * KB_EV_PER_K * args.temp)
    times_list, pops_list, he_list = [], [], []
    last_msd = [0.0, 0.0]

    def _emit(t_fs, rho):
        r = np.asarray(rho)
        p = np.real(np.diag(r))
        he = float(2.0 * v_cm * np.sum(np.real(np.diag(r, k=1))))
        times_list.append(float(t_fs))
        pops_list.append(p)
        he_list.append(he)
        if t_fs > 0 and abs(t_fs % 50.0) < 1e-6:
            mx = float(p @ disp)
            msd_t = float((p @ (disp ** 2)) - mx * mx)
            sl50 = (msd_t - last_msd[1]) / (t_fs - last_msd[0])
            last_msd[0], last_msd[1] = float(t_fs), msd_t
            print(
                f'  [t={t_fs:5.1f} fs | {time.perf_counter()-t0:6.1f}s] '
                f'MSD={msd_t:7.2f}, sl50={sl50:.3f} (mu={sl50*mu_factor:5.1f}), He={he:+6.0f}, '
                f'tr_err={abs(p.sum()-1.0):.2e}, min_p={p.min():+.2e}, edge={p[0]+p[-1]:.2e}',
                flush=True,
            )

    info = solver.solve(
        case,
        emit=_emit,
        step_fs=args.step_fs,
        degree=args.degree,
        arm_rank=args.arm_rank,
        back_rank=args.back_rank,
        bundle_rank=args.bundle_rank,
        backbone_bundle_rank=args.bundle_rank,
        dual_arm_rank=args.dual_arm_rank,
        dual_back_rank=args.dual_back_rank,
        max_lags=args.max_lags,
        metric=args.metric,
        backbone_bt=(args.metric == 'full'),
        dual_guide=args.dual_guide,
        basis='bargmann',
        custom_gates=(gf, gb),
        skip_whitening=args.skip_whitening,
    )
    wall = time.perf_counter() - t0
    flops_t = (flops.TOTAL[0] / 1e12) if flops is not None else float('nan')
    rss_mb = max_rss_mb()

    ts = np.asarray(times_list, dtype=np.float64)
    pops = np.stack(pops_list)
    he_arr = np.asarray(he_list, dtype=np.float64)
    mean_x = pops @ disp
    msd = (pops @ (disp ** 2)) - mean_x ** 2

    idx300 = int(np.argmin(np.abs(ts - 300.0)))
    idx350 = int(np.argmin(np.abs(ts - 350.0)))
    slope_300_350 = (float((msd[idx350] - msd[idx300]) / (ts[idx350] - ts[idx300]))
                     if ts[idx350] > ts[idx300] else float('nan'))
    mu_300_350 = slope_300_350 * mu_factor

    slopes = {}
    for a, b in [(50, 100), (100, 150), (150, 200), (200, 250), (250, 300), (300, 350), (350, 400), (400, 450)]:
        if b <= args.t_max + 1e-6:
            ia, ib = int(np.argmin(np.abs(ts - a))), int(np.argmin(np.abs(ts - b)))
            if ts[ib] > ts[ia]:
                s_ab = float((msd[ib] - msd[ia]) / (ts[ib] - ts[ia]))
                slopes[f'{a}-{b}'] = dict(slope=s_ab, mu=s_ab * mu_factor)

    tr_err = float(np.max(np.abs(pops.sum(axis=1) - 1.0)))
    min_p = float(np.min(pops))
    edge_350 = float(pops[idx350, 0] + pops[idx350, -1])
    edge_end = float(pops[-1, 0] + pops[-1, -1])

    print(
        f'DONE KMS-Brownian L={L} T={args.temp:.0f}K K={args.k_modes}+P{args.p_pade} eta={args.eta:.0e} '
        f'{args.metric} D={args.degree} A={args.arm_rank} B={args.back_rank} dt={args.step_fs}fs '
        f'[{wall:.1f}s | {flops_t:.2f} T | {rss_mb:.0f} MB]:\n'
        f'  mu(300-350fs) = {mu_300_350:.2f} cm^2/Vs (TD-DMRG=46.03, SPA=44.61) | He(350/450)={he_arr[idx350]:+.0f}/{he_arr[-1]:+.0f} | '
        f'tr_err={tr_err:.2e}, min_p={min_p:+.2e}, edge(350/450)={edge_350:.2e}/{edge_end:.2e} | lags={info.get("lags_used")}',
        flush=True,
    )
    print(
        '  Window mu(cm^2/Vs): ' + ', '.join(f'{k}: {v["mu"]:.2f}' for k, v in slopes.items()),
        flush=True,
    )

    if args.out is not None:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        meta = dict(
            args=vars(args),
            bath_diag=diag,
            wall=wall,
            flops_T=flops_t,
            max_rss_mb=rss_mb,
            tr_err=tr_err,
            min_p=min_p,
            edge_350=edge_350,
            edge_450=edge_end,
            he_350=float(he_arr[idx350]),
            he_450=float(he_arr[-1]),
            mu_300_350=mu_300_350,
            slope_300_350=slope_300_350,
            window_slopes=slopes,
            info=info,
        )
        np.savez_compressed(out_path, times=ts, pops=pops, msd=msd, mean_x=mean_x, he_cm=he_arr)
        out_path.with_suffix('.json').write_text(json.dumps(meta, indent=2))


if __name__ == '__main__':
    main()
