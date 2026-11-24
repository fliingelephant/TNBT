"""1:1 Verbatim Rubrene 1D Holstein Mobility via Non-CPTP Paired Bargmann-HEOM + native `tnbt.solver`.

Uses the exact same 1:1 scalabath/JPCL2020 Rubrene parameters as `run_rubrene.py`
(L = 200, V = 83 meV, D = 7.19 A, T_max = 450 fs, slope on 300-350 fs),
and the exact same single-exciton `tnbt.solver.solve` (`comb` + `dual_guide` + `protect_trace`),
dropping ONLY the unnecessary CPTP constraint on the classical auxiliary bath E':
  - Fits real conjugate-paired Hurwitz modes C_R(t) = sum e^{-g_k t/2}(a_k cos w_k t + b_k sin w_k t),
    C_I(t) = sum e^{-g_k t/2}(-c_k sin w_k t) minimizing system-weighted L2 error (zero-hand-pick
    Hamiltonian weight w_S(t) = |exp(-g(t))| / sqrt(1 + (2 V t)^2)) + split-invariant linear memory
    cost sum sqrt(a^2+b^2+c^2) / g_k.
  - Realizes each mode as ONE uncoupled 2D Bargmann-HEOM gate (`gaussian.brownian_pair_gate`, D_MPO=1,
    exact Hermiticity, exact e_0 trace, exact adjoint=True) passed via `custom_gates`.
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
    KB_EV_PER_K,
    MEV_TO_CM,
    exact_bcf_rad,
    load_rubrene_modes,
)


def max_rss_mb():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024.0 * 1024.0) if sys.platform == 'darwin' else rss / 1024.0


def build_system_aware_noncptp_bath(
    om_cm, lam_cm, temp_k, v_mev=83.0, t_max=450.0, m=3, eta=5e-4, n_restarts=8, dt_check=2.0, degree_check=6,
    weight_mode='band',
):
    """Zero-hand-pick system-aware Non-CPTP paired Bargmann-HEOM bath on [0, t_max]."""
    ts = np.linspace(0.0, float(t_max), int(round(t_max * 2.0)) + 1)
    dt_g = ts[1] - ts[0]
    c_rad = exact_bcf_rad(om_cm, lam_cm, temp_k, ts)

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

    def solve_lin(freqs, damps):
        env = jnp.exp(-0.5 * t_j[:, None] * damps[None, :])
        ph = t_j[:, None] * freqs[None, :]
        cc, ss = env * jnp.cos(ph), env * jnp.sin(ph)
        xr = jnp.concatenate([cc, ss], axis=1) * w_j[:, None]
        xi = (-ss) * w_j[:, None]
        reg = jnp.concatenate([eta / (damps * 100.0), eta / (damps * 100.0)]) + 1e-12
        ab = jnp.linalg.solve((xr.T @ xr) / norm2 + jnp.diag(reg) / (c0 ** 2), (xr.T @ (cr_j * w_j)) / norm2)
        c_v = jnp.linalg.solve(
            (xi.T @ xi) / norm2 + jnp.diag(eta / (damps * 100.0) + 1e-12) / (c0 ** 2),
            (xi.T @ (ci_j * w_j)) / norm2,
        )
        return ab[:m], ab[m:], c_v, cc, ss

    def loss_fn(x):
        freqs = jnp.abs(x[:m])
        damps = jax.nn.softplus(x[m:]) + 1e-4
        a, b, c_v, cc, ss = solve_lin(freqs, damps)
        err = jnp.sum((w_j ** 2) * ((cc @ a + ss @ b - cr_j) ** 2 + (-ss @ c_v - ci_j) ** 2)) / norm2
        mem = jnp.sum(jnp.sqrt((a / c0) ** 2 + (b / c0) ** 2 + (c_v / c0) ** 2 + 1e-12) / (damps * 100.0))
        return err + eta * mem

    vg = jax.jit(jax.value_and_grad(loss_fn))

    rng = np.random.default_rng(42)
    inits = [
        np.geomspace(om_cm.min(), om_cm.max(), m) * CM_TO_RAD_FS,
        np.linspace(om_cm.min(), om_cm.max(), m) * CM_TO_RAD_FS,
    ]
    while len(inits) < n_restarts:
        inits.append(np.sort(np.exp(rng.uniform(np.log(om_cm.min()), np.log(om_cm.max()), size=m))) * CM_TO_RAD_FS)

    candidates = []
    for idx, f_init in enumerate(inits):
        d_init = np.full(m, 0.02 if idx % 2 == 0 else 0.008)
        x0 = np.concatenate([f_init, np.log(np.expm1(d_init))])
        res = minimize(
            lambda x: tuple(map(np.asarray, vg(jnp.asarray(x)))),
            x0, jac=True, method='L-BFGS-B', options={'maxiter': 700, 'ftol': 1e-13},
        )
        freqs = np.abs(res.x[:m])
        damps = np.log1p(np.exp(res.x[m:])) + 1e-4
        a, b, c_v, cc, ss = [np.asarray(v) for v in solve_lin(jnp.asarray(freqs), jnp.asarray(damps))]
        sr1s = [
            float(np.max(np.abs(np.linalg.eigvals(
                np.asarray(gaussian.brownian_pair_gate(freqs[k], damps[k], a[k], b[k], c_v[k], 0.0, dt_check, degree=degree_check))[1]
            ))))
            for k in range(m)
        ]
        candidates.append((max(sr1s) <= 1.0 + 1e-9, float(res.fun), freqs, damps, a, b, c_v, sr1s))

    contractive = [c for c in candidates if c[0]]
    best = min(contractive, key=lambda c: c[1]) if contractive else min(candidates, key=lambda c: max(c[7]))
    _, loss_val, freqs, damps, a, b, c_v, sr1s = best
    order = np.argsort(freqs)
    freqs, damps, a, b, c_v = freqs[order], damps[order], a[order], b[order], c_v[order]
    sr1s = [sr1s[i] for i in order]

    env = np.exp(-0.5 * ts[:, None] * damps[None, :])
    ph = ts[:, None] * freqs[None, :]
    c_hat = (env * np.cos(ph)) @ a + (env * np.sin(ph)) @ b + 1j * (-(env * np.sin(ph)) @ c_v)
    i1h = np.zeros_like(c_hat)
    i1h[1:] = np.cumsum(0.5 * (c_hat[:-1] + c_hat[1:]) * dt_g)
    gh = np.zeros_like(c_hat)
    gh[1:] = np.cumsum(0.5 * (i1h[:-1] + i1h[1:]) * dt_g)
    m145 = ts <= 145.0
    fgr_ref = float(np.trapezoid(np.exp(-2.0 * g_fun[m145]).real, ts[m145]))
    fgr_hat = float(np.trapezoid(np.exp(-2.0 * gh[m145]).real, ts[m145]))
    w_l2 = float(np.sqrt(np.sum((w_env ** 2) * np.abs(c_hat - c_rad) ** 2) / norm2))
    err50 = float(np.max(np.abs(c_hat[:101] - c_rad[:101])) / c0)

    modes = [(float(freqs[k]), float(damps[k]), float(a[k]), float(b[k]), float(c_v[k]), 0.0) for k in range(m)]
    diag = dict(
        m=int(m),
        eta=float(eta),
        loss=loss_val,
        w_l2=w_l2,
        err50=err50,
        fgr_rel_err=(fgr_hat - fgr_ref) / fgr_ref,
        freq_cm=(freqs / CM_TO_RAD_FS).tolist(),
        tau_damp_fs=(2.0 / damps).tolist(),
        sr1=sr1s,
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
    p.add_argument('--m-modes', type=int, default=3)
    p.add_argument('--eta', type=float, default=5e-4)
    p.add_argument('--degree', type=int, default=6)
    p.add_argument('--arm-rank', type=int, default=6)
    p.add_argument('--back-rank', type=int, default=12)
    p.add_argument('--bundle-rank', type=int, default=12)
    p.add_argument('--dual-arm-rank', type=int, default=6)
    p.add_argument('--dual-back-rank', type=int, default=6)
    p.add_argument('--max-lags', type=int, default=80)
    p.add_argument('--metric', choices=('full', 'plain'), default='full')
    p.add_argument('--dual-guide', action='store_true', default=True)
    p.add_argument('--no-dual-guide', dest='dual_guide', action='store_false')
    p.add_argument('--weight', choices=('band', 'local'), default='band')
    p.add_argument('--skip-whitening', action='store_true', default=False)
    p.add_argument('--self-test', action='store_true')
    p.add_argument('--out', type=str, default=None)
    args = p.parse_args()

    if args.self_test:
        L = 9
        i0 = 4
        v_cm = 83.0 * MEV_TO_CM
        h = np.zeros((L, L))
        for i in range(L - 1):
            h[i, i + 1] = h[i + 1, i] = v_cm
        rho0 = np.zeros((L, L), dtype=np.complex128)
        rho0[i0, i0] = 1.0
        om = np.array([250.0, 1200.0])
        rate = np.array([30.0, 40.0])
        hr = np.array([0.4, 0.15])
        temp = np.array([300.0, 300.0])
        bath = dict(freq=om, rate=rate, hr=hr, temp=temp)
        case = dict(hamiltonian=h, rho0=rho0, bath=bath, dt_out=2.0, t_max=10.0)
        _, rhos_ref, _ = solver.solve(
            case, step_fs=2.0, degree=6, arm_rank=12, back_rank=12,
            metric='full', backbone_bt=True, dual_guide=True, skip_whitening=True,
        )
        coth = 1.0 / np.tanh(om / (2.0 * gaussian.KB_CM_PER_K * temp))
        amp = hr * (om * CM_TO_RAD_FS) ** 2
        gf = jnp.stack([
            gaussian.brownian_pair_gate(om[k] * CM_TO_RAD_FS, rate[k] * CM_TO_RAD_FS, amp[k] * coth[k], 0.0, amp[k], 0.0, 2.0, degree=6, adjoint=False)
            for k in range(2)
        ], axis=0)
        gb = jnp.stack([
            gaussian.brownian_pair_gate(om[k] * CM_TO_RAD_FS, rate[k] * CM_TO_RAD_FS, amp[k] * coth[k], 0.0, amp[k], 0.0, 2.0, degree=6, adjoint=True)
            for k in range(2)
        ], axis=0)
        _, rhos_got, _ = solver.solve(
            case, step_fs=2.0, degree=6, arm_rank=12, back_rank=12,
            metric='full', backbone_bt=True, dual_guide=True,
            custom_gates=(gf, gb), skip_whitening=True,
        )
        err = float(np.max(np.abs(rhos_got - rhos_ref)))
        print(f'SELF-TEST 16-digit full-BT identity check (L=9, 5 steps): max|rho_diff| = {err:.3e}')
        assert err < 1e-13, f'Identity mismatch {err}'
        return

    om_cm, lam_cm = load_rubrene_modes()
    t_fit0 = time.perf_counter()
    modes, diag = build_system_aware_noncptp_bath(
        om_cm, lam_cm, args.temp, v_mev=83.0, t_max=args.t_max, m=args.m_modes, eta=args.eta,
        dt_check=args.step_fs, degree_check=args.degree, weight_mode=args.weight,
    )
    fit_wall = time.perf_counter() - t_fit0
    print(
        f'NonCPTP Bath m={args.m_modes} eta={args.eta:.0e} T={args.temp:.0f}K [{fit_wall:.1f}s]: '
        f'w_L2={diag["w_l2"]:.2e}, err50={diag["err50"]:.2e}, FGR={diag["fgr_rel_err"]:+.2%}, '
        f'freq_cm={np.round(diag["freq_cm"], 1).tolist()}, tau_fs={np.round(diag["tau_damp_fs"], 1).tolist()}, '
        f'sr1={np.round(diag["sr1"], 4).tolist()}',
        flush=True,
    )

    L = args.chain_length
    i0 = (L - 1) // 2
    v_cm = 83.0 * MEV_TO_CM
    h = np.zeros((L, L), dtype=np.float64)
    for i in range(L - 1):
        h[i, i + 1] = v_cm
        h[i + 1, i] = v_cm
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
    times_list, pops_list = [], []

    last_msd = [0.0, 0.0]

    def _emit(t_fs, rho):
        p = np.real(np.diag(np.asarray(rho)))
        times_list.append(float(t_fs))
        pops_list.append(p)
        if t_fs > 0 and abs(t_fs % 50.0) < 1e-6:
            mx = float(p @ disp)
            msd_t = float((p @ (disp ** 2)) - mx * mx)
            sl50 = (msd_t - last_msd[1]) / (t_fs - last_msd[0])
            last_msd[0], last_msd[1] = float(t_fs), msd_t
            print(
                f'  [t={t_fs:5.1f} fs | {time.perf_counter()-t0:6.1f}s] '
                f'MSD={msd_t:7.2f}, sl50={sl50:.3f} (mu={sl50*mu_factor:5.1f}), '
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
            ia = int(np.argmin(np.abs(ts - a)))
            ib = int(np.argmin(np.abs(ts - b)))
            if ts[ib] > ts[ia]:
                s_ab = float((msd[ib] - msd[ia]) / (ts[ib] - ts[ia]))
                slopes[f'{a}-{b}'] = dict(slope=s_ab, mu=s_ab * mu_factor)

    tr_err = float(np.max(np.abs(pops.sum(axis=1) - 1.0)))
    min_p = float(np.min(pops))
    edge_350 = float(pops[idx350, 0] + pops[idx350, -1])
    edge_end = float(pops[-1, 0] + pops[-1, -1])

    print(
        f'DONE NonCPTP L={L} T={args.temp:.0f}K m={args.m_modes} eta={args.eta:.0e} {args.metric} '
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
            mu_300_350=mu_300_350,
            slope_300_350=slope_300_350,
            window_slopes=slopes,
            info=info,
        )
        np.savez_compressed(out_path, times=ts, pops=pops, msd=msd, mean_x=mean_x)
        out_path.with_suffix('.json').write_text(json.dumps(meta, indent=2))


if __name__ == '__main__':
    main()
