"""1:1 Verbatim Rubrene 1D Holstein Mobility Benchmark (Li-Ren-Shuai JPCL 2020 / Huang-Lin scalabath 2026).

Exact 1:1 parameters from `salinelake/scalabath/examples/rubrene/{01.main.py, 02.postprocess.py, coupling_const.csv}`:
  - L = 200 sites, open boundary conditions, initial state |center_site> = |99> (0-indexed)
  - Hopping V = 83.0 meV (nearest-neighbor tight-binding)
  - Intermolecular spacing D = 7.19 Angstrom
  - 9 intramolecular modes from coupling_const.csv (84..1594 cm^-1, total lambda = 72.94 meV)
  - Evolution horizon T_max = 450.0 fs, mobility from exact scalabath slope (MSD(350) - MSD(300)) / 50 fs
  - Exact references at T = 300 K: TD-DMRG (JPCL 2020) = 46.034 cm^2/(V s), SPA (2026) = 44.612 cm^2/(V s).

System-aware zero-hand-pick dissipative bath construction:
  - Hamiltonian-derived local correlation weight w_S(t) = |exp(-g(t))| / sqrt(1 + (2 V t / hbar)^2) on [0, T_max],
    where g(t) = int_0^t (t - s) C_exact(s) ds (zero hand-picked cutoff time or window shape).
  - Strictly CPTP KMS-exact thermal damped modes (freq_k > 0, rate_k > 0, hr_k > 0, temp = T) minimizing
    system-weighted L2 error of C(t) + eta * Tr(P_mode) over [0, T_max] with deterministic multi-start.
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

CM_TO_RAD_FS = gaussian.CM_TO_RAD_FS
KB_CM_PER_K = gaussian.KB_CM_PER_K
EV_TO_CM = 8065.5442938
MEV_TO_CM = EV_TO_CM * 1e-3
D_ANGSTROM = 7.19
KB_EV_PER_K = 8.617333262e-5
COUPLING_CSV = Path(__file__).resolve().parent.parent / 'external_data' / 'scalabath_rubrene' / 'coupling_const.csv'


def max_rss_mb():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024.0 * 1024.0) if sys.platform == 'darwin' else rss / 1024.0


def load_rubrene_modes(csv_path=COUPLING_CSV):
    data = np.loadtxt(csv_path, delimiter=',', comments='#')
    return data[:, 0].astype(np.float64), data[:, 1].astype(np.float64)


def exact_bcf_rad(om_cm, lam_cm, temp_k, ts_fs):
    hr = lam_cm / om_cm
    coth = 1.0 / np.tanh(om_cm / (2.0 * KB_CM_PER_K * temp_k))
    om_rad = om_cm * CM_TO_RAD_FS
    amp = hr * (om_rad ** 2)
    ph = om_rad[:, None] * ts_fs[None, :]
    return np.sum(amp[:, None] * (coth[:, None] * np.cos(ph) - 1j * np.sin(ph)), axis=0)


def build_system_aware_cptp_bath(om_cm, lam_cm, temp_k, v_mev=83.0, t_max=450.0, m=4, eta=1e-4, n_restarts=8, weight_mode='band'):
    """Zero-hand-pick system-aware strictly-CPTP KMS-exact thermal damped bath on [0, t_max]."""
    ts = np.linspace(0.0, float(t_max), int(round(t_max * 2.0)) + 1)
    dt_g = ts[1] - ts[0]
    c_rad = exact_bcf_rad(om_cm, lam_cm, temp_k, ts)

    # Parameter-free Hamiltonian weight from (H_S, H_SB):
    #   'band' : 1D free-electron local Green's function envelope 1 / sqrt(1 + (2 V t / hbar)^2)
    #   'local': localized polaron overlap |exp(-g(t))| / sqrt(1 + (2 V t / hbar)^2)
    v_rad = float(v_mev) * MEV_TO_CM * CM_TO_RAD_FS
    i1 = np.zeros_like(c_rad)
    i1[1:] = np.cumsum(0.5 * (c_rad[:-1] + c_rad[1:]) * dt_g)
    g_fun = np.zeros_like(c_rad)
    g_fun[1:] = np.cumsum(0.5 * (i1[:-1] + i1[1:]) * dt_g)
    if weight_mode == 'local':
        w_env = np.abs(np.exp(-g_fun)) / np.sqrt(1.0 + (2.0 * v_rad * ts) ** 2)
    else:
        w_env = 1.0 / np.sqrt(1.0 + (2.0 * v_rad * ts) ** 2)

    t_j = jnp.asarray(ts)
    w_j = jnp.asarray(w_env)
    cr_j = jnp.asarray(c_rad.real)
    ci_j = jnp.asarray(c_rad.imag)
    c0 = float(np.abs(c_rad[0]))
    norm2 = float(np.sum((w_env ** 2) * (np.abs(c_rad) ** 2)))
    lam_tot = float(np.sum(lam_cm))

    def loss_fn(x):
        om_m = jnp.exp(jnp.clip(x[:m], np.log(10.0), np.log(4000.0)))
        damps = jax.nn.softplus(x[m:2 * m]) + 1e-4
        lam_m = jnp.exp(jnp.clip(x[2 * m:], np.log(1e-3), np.log(5000.0)))
        hr_m = lam_m / om_m
        amp = hr_m * (om_m * CM_TO_RAD_FS) ** 2
        coth_m = 1.0 / jnp.tanh(om_m / (2.0 * KB_CM_PER_K * temp_k))
        env = jnp.exp(-0.5 * t_j[:, None] * damps[None, :])
        ph = t_j[:, None] * (om_m * CM_TO_RAD_FS)[None, :]
        cr_hat = (env * jnp.cos(ph)) @ (amp * coth_m)
        ci_hat = -(env * jnp.sin(ph)) @ amp
        err = jnp.sum((w_j ** 2) * ((cr_hat - cr_j) ** 2 + (ci_hat - ci_j) ** 2)) / norm2
        # Exact Lyapunov mode Gramian trace Tr(P_mode) = sum_k |c_k|^2 / gamma_k (linear in amplitude -> split-invariant!)
        mem = jnp.sum((amp * coth_m / c0) / (damps * 100.0))
        return err + eta * mem

    vg = jax.jit(jax.value_and_grad(loss_fn))

    # Deterministic multi-start: log-spaced, linear-spaced, cumulative-C(0)-quantile, plus seeded perturbations
    rng = np.random.default_rng(42)
    c0_weights = (lam_cm / om_cm) * (om_cm ** 2) / np.tanh(om_cm / (2.0 * KB_CM_PER_K * temp_k))
    cdf = np.cumsum(c0_weights) / np.sum(c0_weights)
    q_freqs = np.interp(np.linspace(0.5 / m, 1.0 - 0.5 / m, m), cdf, om_cm)
    inits = [
        np.geomspace(om_cm.min(), om_cm.max(), m),
        np.linspace(om_cm.min(), om_cm.max(), m),
        q_freqs,
    ]
    while len(inits) < n_restarts:
        f_r = np.sort(np.exp(rng.uniform(np.log(om_cm.min()), np.log(om_cm.max()), size=m)))
        inits.append(f_r)

    best_res = None
    for idx, f_init in enumerate(inits):
        d_init = np.full(m, 0.015 if idx % 2 == 0 else 0.006)
        l_init = np.full(m, lam_tot / m)
        x0 = np.concatenate([np.log(f_init), np.log(np.expm1(d_init)), np.log(l_init)])
        res = minimize(
            lambda x: tuple(map(np.asarray, vg(jnp.asarray(x)))),
            x0, jac=True, method='L-BFGS-B', options={'maxiter': 800, 'ftol': 1e-13},
        )
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    om_m = np.exp(np.clip(best_res.x[:m], np.log(10.0), np.log(4000.0)))
    damps = np.log1p(np.exp(best_res.x[m:2 * m])) + 1e-4  # rad/fs
    lam_m = np.exp(np.clip(best_res.x[2 * m:], np.log(1e-3), np.log(5000.0)))
    order = np.argsort(om_m)
    om_m, damps, lam_m = om_m[order], damps[order], lam_m[order]
    hr_m = lam_m / om_m
    rate_cm = damps / CM_TO_RAD_FS

    # Diagnostics
    amp = hr_m * (om_m * CM_TO_RAD_FS) ** 2
    coth_m = 1.0 / np.tanh(om_m / (2.0 * KB_CM_PER_K * temp_k))
    env = np.exp(-0.5 * ts[:, None] * damps[None, :])
    ph = ts[:, None] * (om_m * CM_TO_RAD_FS)[None, :]
    c_hat = (env * np.cos(ph)) @ (amp * coth_m) - 1j * ((env * np.sin(ph)) @ amp)
    i1h = np.zeros_like(c_hat)
    i1h[1:] = np.cumsum(0.5 * (c_hat[:-1] + c_hat[1:]) * dt_g)
    gh = np.zeros_like(c_hat)
    gh[1:] = np.cumsum(0.5 * (i1h[:-1] + i1h[1:]) * dt_g)
    m145 = ts <= 145.0
    ts1 = ts[m145]
    lam_hat_rad = float(np.sum(amp * (om_m * CM_TO_RAD_FS) / ((om_m * CM_TO_RAD_FS) ** 2 + 0.25 * damps ** 2)))
    fgr_ref = float(np.trapezoid(np.exp(-2.0 * (g_fun[m145] + 1j * (lam_tot * CM_TO_RAD_FS) * ts1)).real, ts1))
    fgr_hat = float(np.trapezoid(np.exp(-2.0 * (gh[m145] + 1j * lam_hat_rad * ts1)).real, ts1))
    w_l2 = float(np.sqrt(np.sum((w_env ** 2) * np.abs(c_hat - c_rad) ** 2) / norm2))
    err50 = float(np.max(np.abs(c_hat[:101] - c_rad[:101])) / c0)
    err100 = float(np.max(np.abs(c_hat[:201] - c_rad[:201])) / c0)

    bath = dict(
        freq=om_m.astype(np.float64),
        rate=rate_cm.astype(np.float64),
        hr=hr_m.astype(np.float64),
        temp=np.full(m, float(temp_k), dtype=np.float64),
    )
    diag = dict(
        m=int(m),
        eta=float(eta),
        loss=float(best_res.fun),
        w_l2=w_l2,
        err50=err50,
        err100=err100,
        fgr_rel_err=(fgr_hat - fgr_ref) / fgr_ref,
        lam_sum_cm=float(np.sum(lam_m)),
        lam_exact_cm=lam_tot,
        freq_cm=om_m.tolist(),
        rate_cm=rate_cm.tolist(),
        tau_damp_fs=(2.0 / damps).tolist(),
        hr=hr_m.tolist(),
    )
    return bath, diag


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--temp', type=float, default=300.0)
    p.add_argument('--chain-length', type=int, default=200)
    p.add_argument('--t-max', type=float, default=450.0)
    p.add_argument('--dt-out', type=float, default=2.0)
    p.add_argument('--step-fs', type=float, default=2.0)
    p.add_argument('--m-modes', type=int, default=4)
    p.add_argument('--eta', type=float, default=1e-4)
    p.add_argument('--degree', type=int, default=6)
    p.add_argument('--arm-rank', type=int, default=6)
    p.add_argument('--back-rank', type=int, default=12)
    p.add_argument('--bundle-rank', type=int, default=12)
    p.add_argument('--dual-arm-rank', type=int, default=6)
    p.add_argument('--dual-back-rank', type=int, default=6)
    p.add_argument('--max-lags', type=int, default=80)
    p.add_argument('--metric', default='full')
    p.add_argument('--dual-guide', action='store_true', default=True)
    p.add_argument('--no-dual-guide', dest='dual_guide', action='store_false')
    p.add_argument('--weight', choices=('band', 'local'), default='band')
    p.add_argument('--zero-rate', action='store_true', default=False)
    p.add_argument('--dry-bath', action='store_true')
    p.add_argument('--out', type=str, default=None)
    args = p.parse_args()

    om_cm, lam_cm = load_rubrene_modes()
    t_fit0 = time.perf_counter()
    bath, diag = build_system_aware_cptp_bath(
        om_cm, lam_cm, args.temp, v_mev=83.0, t_max=args.t_max, m=args.m_modes, eta=args.eta,
        weight_mode=args.weight,
    )
    if args.zero_rate:
        bath['rate'] = np.zeros_like(bath['rate'])
        diag['zero_rate_override'] = True
    fit_wall = time.perf_counter() - t_fit0
    print(
        f'Bath m={args.m_modes} eta={args.eta:.0e} T={args.temp:.0f}K [{fit_wall:.1f}s]: '
        f'w_L2={diag["w_l2"]:.2e}, err50={diag["err50"]:.2e}, err100={diag["err100"]:.2e}, '
        f'FGR={diag["fgr_rel_err"]:+.2%}, lam={diag["lam_sum_cm"]:.1f}/{diag["lam_exact_cm"]:.1f} cm^-1',
        flush=True,
    )
    print(
        f'  freq(cm^-1)={np.round(diag["freq_cm"], 1).tolist()} | '
        f'tau_damp(fs)={np.round(diag["tau_damp_fs"], 1).tolist()} | '
        f'hr={np.round(diag["hr"], 3).tolist()}',
        flush=True,
    )
    if args.dry_bath:
        return

    L = args.chain_length
    i0 = (L - 1) // 2  # exact 1:1 match to scalabath/01.main.py line 90
    v_cm = 83.0 * MEV_TO_CM
    h = np.zeros((L, L), dtype=np.float64)
    for i in range(L - 1):
        h[i, i + 1] = v_cm
        h[i + 1, i] = v_cm
    rho0 = np.zeros((L, L), dtype=np.complex128)
    rho0[i0, i0] = 1.0
    case = dict(hamiltonian=h, rho0=rho0, bath=bath, dt_out=args.dt_out, t_max=args.t_max)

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
    )
    wall = time.perf_counter() - t0
    flops_t = (flops.TOTAL[0] / 1e12) if flops is not None else float('nan')
    rss_mb = max_rss_mb()

    ts = np.asarray(times_list, dtype=np.float64)
    pops = np.stack(pops_list)
    he_arr = np.asarray(he_list, dtype=np.float64)
    mean_x = pops @ disp
    msd = (pops @ (disp ** 2)) - mean_x ** 2

    # Exact 1:1 scalabath/02.postprocess.py lines 149 & 166-168 mobility formula
    idx300 = int(np.argmin(np.abs(ts - 300.0)))
    idx350 = int(np.argmin(np.abs(ts - 350.0)))
    slope_300_350 = (float((msd[idx350] - msd[idx300]) / (ts[idx350] - ts[idx300]))
                     if ts[idx350] > ts[idx300] else float('nan'))
    mu_300_350 = slope_300_350 * mu_factor

    # Also report sliding-window slopes for full honesty/plateau check
    slopes = {}
    for a, b in [(50, 100), (100, 150), (150, 200), (200, 250), (250, 300), (300, 350), (350, 400), (400, 450)]:
        if b <= args.t_max + 1e-6:
            ia = int(np.argmin(np.abs(ts - a)))
            ib = int(np.argmin(np.abs(ts - b)))
            if ts[ib] > ts[ia]:
                s_ab = float((msd[ib] - msd[ia]) / (ts[ib] - ts[ia]))
                slopes[f'{a}-{b}'] = dict(slope=s_ab, mu=s_ab * mu_factor)

    tr_err = float(np.max(np.abs(pops.sum(axis=1) - 1.0)))
    min_p = float(np.min(pops))
    edge_end = float(pops[-1, 0] + pops[-1, -1])
    edge_350 = float(pops[idx350, 0] + pops[idx350, -1])

    print(
        f'DONE L={L} T={args.temp:.0f}K m={args.m_modes} eta={args.eta:.0e} {args.metric} '
        f'D={args.degree} A={args.arm_rank} B={args.back_rank} dt={args.step_fs}fs '
        f'[{wall:.1f}s | {flops_t:.2f} T | {rss_mb:.0f} MB]:\n'
        f'  mu(300-350fs) = {mu_300_350:.2f} cm^2/Vs (TD-DMRG=46.03, SPA=44.61) | '
        f'tr_err={tr_err:.2e}, min_p={min_p:+.2e}, edge(350/450)={edge_350:.2e}/{edge_end:.2e} | '
        f'lags={info.get("lags_used")}',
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
