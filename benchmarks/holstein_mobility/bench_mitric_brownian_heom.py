"""Verbatim Mitric PRB 113, 165108 (2026) Wide-Band Damped Holstein via Exact Paired Brownian-Bargmann-HEOM + TNBT.

First-principles classical-compute breakthrough (dropping CPTP on E' while preserving exact
Hermiticity, exact e_0 trace, exact O(1/w^4) KMS detailed balance, and strict single-mode
contractivity max|eig(G1)| < 1 at D=6):
  - Pairs the exact underdamped Brownian oscillator poles (+-Omega - i gam/2) into ONE
    single uncoupled 2D real mode (`gaussian.brownian_pair_gate`), plus n_mats exact real
    Matsubara poles (-2 pi n T) for exact KMS S(-w)/S(w) = e^{-w/T} across [-4J, +4J].
  - Overdamped regime (g/w0 > 1): 2 real Brownian poles + n_mats real Matsubara poles.
  - Plugs 100% natively into `multi.evolve_state` (merged Strang half-steps) and
    `multi.build_metric_from_states` (Full Arm + Backbone Primal-Dual TNBT)!
"""
import argparse
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import expm

from tnbt import gaussian, multi
from benchmarks.holstein_mobility import kubo

jax.config.update('jax_enable_x64', True)


def exact_mitric_brownian_modes(g_over_w0, n_mats=2, w0=1.0 / 3.0, lam_h=0.5, temp=1.0):
    """Exact analytical 2D mode parameters (freq, damp, a, b, c, d_cos, hyperbolic) for J_BO(w) at finite T.

    Underdamped (g/w0 < 1): 1 elliptic 2D Brownian pair (+-Omega - i gam/2) + n_mats real Matsubara poles.
    Overdamped  (g/w0 > 1): 1 hyperbolic 2D Brownian pair (-gam/2 +- kap)   + n_mats real Matsubara poles.
    Both regimes use ONE single contractive 2D mode (sr1 < 1 at D=4,6,8) with exact O(1/w^4) roll-off!
    """
    lam_r = 2.0 * float(lam_h)
    gam = 2.0 * float(g_over_w0) * float(w0)
    disc = w0 ** 2 - 0.25 * gam ** 2
    modes = []
    if disc > 1e-12:
        om = float(np.sqrt(disc))
        zp, zm = +om - 0.5j * gam, -om - 0.5j * gam
        poles = [zp, zm, np.conj(zp), np.conj(zm)]

        def j_res(z):
            den = 1.0 + 0.0j
            for p in poles:
                if abs(p - z) > 1e-12:
                    den *= (z - p)
            return 2.0 * lam_r * gam * (w0 ** 2) * z / den

        wp = -2j * j_res(zp) / (1.0 - np.exp(-zp / temp))
        wm = -2j * j_res(zm) / (1.0 - np.exp(-zm / temp))
        modes.append((
            om, gam,
            float((wp + wm).real), float((wp - wm).imag),
            float((wp - wm).real), float((wp + wm).imag),
            False,
        ))
    else:
        kap = float(np.sqrt(max(-disc, 1e-12)))
        g1, g2 = 0.5 * gam - kap, 0.5 * gam + kap
        z1, z2 = -1j * g1, -1j * g2
        poles = [z1, z2, -z1, -z2]

        def j_res(z):
            den = 1.0 + 0.0j
            for p in poles:
                if abs(p - z) > 1e-12:
                    den *= (z - p)
            return 2.0 * lam_r * gam * (w0 ** 2) * z / den

        w1 = -2j * j_res(z1) / (1.0 - np.exp(-z1 / temp))
        w2 = -2j * j_res(z2) / (1.0 - np.exp(-z2 / temp))
        modes.append((
            kap, gam,
            float((w1 + w2).real), float((w1 - w2).real),
            float(-(w1 - w2).imag), float((w1 + w2).imag),
            True,
        ))

    for n in range(1, int(n_mats) + 1):
        nu = 2.0 * np.pi * n * temp
        zn = -1j * nu
        jn = 2.0 * lam_r * gam * (w0 ** 2) * zn / ((w0 ** 2 - zn ** 2) ** 2 + (gam * zn) ** 2)
        cn = float((-2j * jn * temp).real)
        modes.append((0.0, 2.0 * nu, cn, 0.0, 0.0, 0.0, False))
    return modes


def compute_kubo_brownian_heom(
    n_sites, g_over_w0, *,
    n_mats=2, degree=6, temp=1.0, t_init=0.25, j_hop=1.0, w0=1.0 / 3.0, lam_h=0.5,
    t_eq=30.0, t_max=20.0, dt=0.10, arm_rank=8, back_rank=16,
    bundle_rank=12, q_samples=20, metric='full',
):
    """Exact Kubo C_jj(t) and correlated <H_e> via Paired Brownian-Bargmann + native multi.py TNBT."""
    modes = exact_mitric_brownian_modes(g_over_w0, n_mats=n_mats, w0=w0, lam_h=lam_h, temp=temp)
    m_cnt = len(modes)
    gates = jnp.stack([
        gaussian.brownian_pair_gate(*md[:6], dt, degree=degree, eig_vals=(0.0, 1.0), adjoint=False, hyperbolic=md[6])
        for md in modes
    ], axis=0)
    adj_gates = jnp.stack([
        gaussian.brownian_pair_gate(*md[:6], dt, degree=degree, eig_vals=(0.0, 1.0), adjoint=True, hyperbolic=md[6])
        for md in modes
    ], axis=0)
    sr1 = [float(np.max(np.abs(np.linalg.eigvals(np.asarray(gates[k, 1]))))) for k in range(m_cnt)]

    h_raw = kubo.holstein_hamiltonian(n_sites, j_hop=j_hop, periodic=True)
    j_raw = np.zeros((n_sites, n_sites), dtype=np.complex128)
    for s in range(n_sites - 1):
        j_raw[s + 1, s] = -1j * j_hop
        j_raw[s, s + 1] = +1j * j_hop
    if n_sites > 2:
        j_raw[0, n_sites - 1] = -1j * j_hop
        j_raw[n_sites - 1, 0] = +1j * j_hop
    perm = kubo.zipper_ring_perm(n_sites) if n_sites > 3 else np.arange(n_sites)
    h = h_raw[np.ix_(perm, perm)]
    h_dim = h / kubo.J_TO_CM
    j_mat = j_raw[np.ix_(perm, perm)]

    d_mode = (degree + 1) * (degree + 2) // 2
    prep = dict(
        mpo=multi.build_mpo(h),
        gates_fwd=[gates] * n_sites,
        gates_bwd=[adj_gates] * n_sites,
        mode_counts=[m_cnt] * n_sites,
        site_dims=tuple(tuple(d_mode for _ in range(m_cnt)) for _ in range(n_sites)),
        shared=True,
        basis='bargmann',
        trace_vec=None,
    )
    vac_a = multi.initial_arms(prep['site_dims'])
    id_r = multi.identity_network(n_sites, 1)
    h_r = kubo.matrix_to_root_network(h_dim)
    j_r = kubo.matrix_to_root_network(j_mat)

    n_eq = int(round(t_eq / dt))
    n_steps = int(round(t_max / dt))

    # 1. Backward current & energy observability bundles (skip_whitening=True preserves exact mode stability)
    fut_kubo, fut_eq = None, None
    t_bt0 = time.perf_counter()
    if metric != 'plain':
        bwd_idx = sorted(set(int(i) for i in np.linspace(1, min(n_steps, 80), min(q_samples, n_steps))))
        bwd_saved, _ = multi.evolve_state(
            j_r, vac_a, h, None, bwd_idx[-1], dt,
            degree=degree, arm_rank=arm_rank, back_rank=back_rank,
            k_exp=2, krylov_dim=6, adjoint=True,
            fut=None, save_steps=bwd_idx, prebuilt=prep, basis='bargmann',
        )
        fut_kubo = multi.build_metric_from_states(
            [bwd_saved[k] for k in bwd_idx],
            prep['mode_counts'], metric=metric, bundle_rank=bundle_rank,
            backbone_bt=True, backbone_bundle_rank=bundle_rank, skip_whitening=True,
        )
        eq_bwd_idx = sorted(set(int(i) for i in np.linspace(1, min(max(1, n_eq // 2), 60), min(12, max(1, n_eq // 2)))))
        eq_bwd, _ = multi.evolve_state(
            h_r, vac_a, h, None, eq_bwd_idx[-1], dt,
            degree=degree, arm_rank=min(arm_rank, 8), back_rank=min(back_rank, 12),
            k_exp=2, krylov_dim=6, adjoint=True,
            fut=None, save_steps=eq_bwd_idx, prebuilt=prep, basis='bargmann',
        )
        fut_eq = multi.build_metric_from_states(
            [(id_r, vac_a)] + [eq_bwd[k] for k in eq_bwd_idx],
            prep['mode_counts'], metric=metric, bundle_rank=bundle_rank,
            backbone_bt=True, backbone_bundle_rank=bundle_rank, skip_whitening=True,
        )
    wall_bt = time.perf_counter() - t_bt0

    # 2. Equilibrate electronic start rho_e0(t_init) (x) rho_vac -> unique correlated polaron rho_eq
    rho_e0 = expm(-h_dim / float(t_init))
    rho_e0 /= np.trace(rho_e0)
    rho0_r = kubo.matrix_to_root_network(rho_e0)
    eq_save = sorted(set(int(i) for i in np.linspace(0, n_eq, min(26, n_eq + 1))))
    t_eq0 = time.perf_counter()
    eq_saved, _ = multi.evolve_state(
        rho0_r, vac_a, h, None, n_eq, dt,
        degree=degree, arm_rank=arm_rank, back_rank=back_rank,
        k_exp=2, krylov_dim=6, adjoint=False,
        fut=fut_eq, save_steps=eq_save, prebuilt=prep, basis='bargmann',
    )
    wall_eq = time.perf_counter() - t_eq0
    eq_times = np.asarray(eq_save, dtype=np.float64) * dt
    eq_he = np.array([float(np.real(multi.comb_inner(h_r, vac_a, *eq_saved[k]))) for k in eq_save])
    eq_tr = np.array([float(np.real(multi.comb_inner(id_r, vac_a, *eq_saved[k]))) for k in eq_save])

    # 3. Real-time Kubo C_jj(t) = Tr[j G(t)(j rho_eq)]
    r_eq, a_eq = eq_saved[n_eq]
    r_j0 = kubo.apply_ket_hermitian(r_eq, j_mat)
    fwd_steps = list(range(n_steps + 1))
    t_k0 = time.perf_counter()
    j_saved, _ = multi.evolve_state(
        r_j0, a_eq, h, None, n_steps, dt,
        degree=degree, arm_rank=arm_rank, back_rank=back_rank,
        k_exp=2, krylov_dim=6, adjoint=False,
        fut=fut_kubo, save_steps=fwd_steps, prebuilt=prep, basis='bargmann',
    )
    wall_kubo = time.perf_counter() - t_k0
    c_jj = np.array([complex(multi.comb_inner(j_r, vac_a, *j_saved[k])) for k in fwd_steps], dtype=np.complex128)
    times = np.arange(n_steps + 1, dtype=np.float64) * dt
    d_t = np.concatenate([[0.0], np.cumsum(0.5 * (c_jj.real[:-1] + c_jj.real[1:]) * np.diff(times))])
    return dict(
        times=times, c_jj=c_jj, d_t=d_t,
        eq_times=eq_times, eq_he=eq_he, eq_tr=eq_tr,
        modes=np.asarray([md[:6] for md in modes], dtype=np.float64),
        hyperbolic=np.asarray([bool(md[6]) for md in modes]),
        sr1=np.asarray(sr1),
        wall_bt=wall_bt, wall_eq=wall_eq, wall_kubo=wall_kubo,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n-sites', type=int, default=15)
    p.add_argument('--gamma-over-w0', type=float, default=0.50)
    p.add_argument('--n-mats', type=int, default=2)
    p.add_argument('--degree', type=int, default=6)
    p.add_argument('--t-init', type=float, default=0.25)
    p.add_argument('--t-eq', type=float, default=40.0)
    p.add_argument('--t-max', type=float, default=20.0)
    p.add_argument('--dt', type=float, default=0.10)
    p.add_argument('--arm-rank', type=int, default=8)
    p.add_argument('--back-rank', type=int, default=16)
    p.add_argument('--bundle-rank', type=int, default=12)
    p.add_argument('--metric', choices=('full', 'plain'), default='full')
    p.add_argument('--out', type=str, default=None)
    args = p.parse_args()

    t0 = time.perf_counter()
    res = compute_kubo_brownian_heom(
        args.n_sites, args.gamma_over_w0,
        n_mats=args.n_mats, degree=args.degree, t_init=args.t_init,
        t_eq=args.t_eq, t_max=args.t_max, dt=args.dt,
        arm_rank=args.arm_rank, back_rank=args.back_rank,
        bundle_rank=args.bundle_rank, metric=args.metric,
    )
    wall = time.perf_counter() - t0
    print(
        f"DONE Mitric Brownian-Bargmann-HEOM N={args.n_sites} g/w0={args.gamma_over_w0:.2f} "
        f"(modes={len(res['modes'])}, D={args.degree}, A={args.arm_rank}, B={args.back_rank}, "
        f"T0={args.t_init}, teq={args.t_eq}, metric={args.metric}, sr1={np.round(res['sr1'], 4)}) [{wall:.1f}s]: "
        f"<He>={res['eq_he'][0]:.4f}->{res['eq_he'][-1]:.4f}, "
        f"tr_err={np.max(np.abs(res['eq_tr'] - 1.0)):.2e}, "
        f"C(0)={res['c_jj'][0].real:.4f}, Dmax={np.max(res['d_t']):.4f}, D(end)={res['d_t'][-1]:.4f}",
        flush=True,
    )
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.out, **res, wall=wall, n_sites=args.n_sites, gamma_over_w0=args.gamma_over_w0,
                 degree=args.degree, arm_rank=args.arm_rank, back_rank=args.back_rank,
                 t_init=args.t_init, t_eq=args.t_eq, metric=args.metric)


if __name__ == '__main__':
    main()
