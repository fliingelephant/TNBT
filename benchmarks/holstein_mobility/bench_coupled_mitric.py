"""Unified All-Temperature Coupled Gaussian WH Benchmark on Mitric PRB 2026 Damped Holstein.

Uses ONE unified finite-T strictly-CPTP O(1/w^4) coupled Gaussian Lindblad bath
(Omega, Gamma_dn, Gamma_up, c) in the Thermal Natural-Orbital unitary gauge and the
unified thermal Hilbert-Schmidt Wigner-Hermite (`basis='wh'`) coupled-arm engine:
  - ZERO T=0 / finite-T split and ZERO classical / quantum split.
  - Exact multiplicative KMS detailed balance S(-w)/S(w) = e^{-w/T} across the entire
    electronic bandwidth [-4J, +4J] (fixing the 1/w^2 KMS heating of uncoupled baths).
  - Genuine dissipation into a T=1.0 thermal reservoir (fixing the energy-conservation
    polaron heating of finite undamped discrete baths, relaxing <H_e> to exact PIMC!).
"""
import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import expm

from tnbt import coupled_arm as ca, coupled_bath as cb, multi
from benchmarks.holstein_mobility import kubo

jax.config.update('jax_enable_x64', True)


def build_mitric_unified_bath(gamma_over_w0, m=4, w0=1.0 / 3.0, lam_h=0.5, temp=1.0,
                              t_max=20.0, rolloff=4, r_net=2, r_up=2, kms_weight=0.05,
                              comp_weight=1e-4, n_restarts=2, match_disorder_variance=True, maxiter=800):
    """Build ONE unified finite-T strictly-CPTP coupled bath (Omega, Gamma_dn, Gamma_up, c)."""
    lam_r = 2.0 * lam_h
    g0_sq = lam_r * w0
    gam = 2.0 * gamma_over_w0 * w0
    u_int = np.linspace(-6.0, 6.5, 32001)
    ws = 0.2 * w0 * np.sinh(u_int)
    ws = ws[(ws >= -12.0) & (ws <= 14.0)]
    jw = 2.0 * lam_r * gam * (w0 ** 2) * ws / ((w0 ** 2 - ws ** 2) ** 2 + (gam * ws) ** 2)
    x = ws / temp
    sw = np.where(
        np.abs(x) < 1e-6,
        (2.0 * lam_r * gam / (w0 ** 2)) * temp / np.pi,
        (jw / np.pi) / np.where(np.abs(x) < 1e-6, 1.0, 1.0 - np.exp(-x)),
    )
    if match_disorder_variance:
        c0_target = float(g0_sq / np.tanh(0.5 * w0 / temp))
        sw *= c0_target / float(np.trapezoid(sw, ws))

    ts = np.linspace(0.0, t_max, 201)
    c_ex = np.trapezoid(sw[:, None] * np.exp(-1j * ws[:, None] * ts[None, :]), ws, axis=0)
    ws_chk = np.linspace(-4.5, 4.5, 451)
    sw_chk = np.interp(ws_chk, ws, sw)

    fit = cb.fit_unified_thermal_cptp(
        ts, c_ex, m, ws_spec=ws_chk, sw_target=sw_chk, temp=temp,
        spec_weight=0.5, kms_weight=kms_weight, kms_wmax=4.0, comp_weight=comp_weight,
        rolloff=rolloff, r_net=r_net, r_up=r_up, maxiter=maxiter, n_restarts=n_restarts,
    )
    c_fit = cb.unified_thermal_bcf(fit['omega'], fit['gamma_dn'], fit['gamma_up'], fit['c'], ts)
    sw_fit = cb.unified_thermal_spectrum(fit['omega'], fit['gamma_dn'], fit['gamma_up'], fit['c'], ws_chk)
    c_rel = float(np.linalg.norm(c_fit - c_ex) / np.linalg.norm(c_ex))
    sw_rel = float(np.linalg.norm(sw_fit - sw_chk) / np.linalg.norm(sw_chk))
    w_t = np.array([0.5, 1.0, 2.0, 3.0, 4.0])
    sp = cb.unified_thermal_spectrum(fit['omega'], fit['gamma_dn'], fit['gamma_up'], fit['c'], w_t)
    sm = cb.unified_thermal_spectrum(fit['omega'], fit['gamma_dn'], fit['gamma_up'], fit['c'], -w_t)
    kms_ratios = (sm / np.maximum(sp, 1e-30)) / np.exp(-w_t / temp)
    p_mode, _ = cb.mode_gramians(fit['omega'], fit['gamma_dn'] - fit['gamma_up'], fit['c'])
    fit['c_rel'] = c_rel
    fit['sw_rel'] = sw_rel
    fit['kms_ratios'] = kms_ratios
    fit['eig_P'] = np.real(np.diag(p_mode))
    return fit


def _coupled_arm_trace_inner(bra_roots, ket_roots, ket_arms, t_vecs):
    """Exact Tr(O^H Tr_bath(rho)) when bath arms are coupled MPS tuples with trace vectors `t_vecs`."""
    n = len(ket_roots)
    env = {(0, 0): jnp.ones((1, 1), dtype=jnp.complex128)}
    for s in range(n):
        # Contract ket_arms[s] with t_vecs from right to left -> vector v_tr (a_0,)
        v = jnp.ones((1,), dtype=jnp.float64)
        for j in range(len(t_vecs) - 1, -1, -1):
            v = jnp.einsum('apb,p,b->a', ket_arms[s][j], t_vecs[j], v)
        nxt = {}
        for (l, r), k_core in ket_roots[s].items():
            if l not in env or (l, r) not in bra_roots[s]:
                continue
            b_core = bra_roots[s][l, r][:, 0, :]  # (bl_b, br_b)
            k_tr = jnp.einsum('aib,i->ab', k_core, v.astype(jnp.complex128))
            val = jnp.einsum('bd,ba,ac->dc', b_core.conj(), env[l], k_tr)
            nxt[r] = nxt[r] + val if r in nxt else val
        env = nxt
    return sum(v[0, 0] for v in env.values()) if env else jnp.asarray(0.0 + 0.0j)


def compute_kubo_coupled(
    n_sites, omega, gamma_dn, gamma_up, c_vec, degrees, n_bars, *,
    temp=1.0, j_hop=1.0, periodic=True, basis='wh',
    t_eq=10.0, t_max=10.0, dt=0.2, arm_rank=8, back_rank=16, krylov_dim=12,
):
    """Exact Kubo C_jj(t) and correlated <H_e> for a 1D Holstein ring with unified coupled WH bath."""
    h_raw = kubo.holstein_hamiltonian(n_sites, j_hop=j_hop, periodic=periodic)
    j_raw = np.zeros((n_sites, n_sites), dtype=np.complex128)
    for s in range(n_sites - 1):
        j_raw[s + 1, s] = -1j * j_hop
        j_raw[s, s + 1] = +1j * j_hop
    if periodic and n_sites > 2:
        j_raw[0, n_sites - 1] = -1j * j_hop
        j_raw[n_sites - 1, 0] = +1j * j_hop
    perm = kubo.zipper_ring_perm(n_sites) if (periodic and n_sites > 3) else np.arange(n_sites)
    h = h_raw[np.ix_(perm, perm)]
    h_dimless = h / kubo.J_TO_CM
    j_mat = j_raw[np.ix_(perm, perm)]

    mpo = multi.build_mpo(h)
    built = ca.build_coupled_mpos(
        omega, gamma_dn, c_vec, degrees, eig_vals=(0.0, 1.0),
        gamma_up=gamma_up, basis=basis, n_bars=n_bars,
    )
    id_r = multi.identity_network(n_sites, 1)
    h_op_r = kubo.matrix_to_root_network(h_dimless)
    j_op_r = kubo.matrix_to_root_network(j_mat)

    def evolve_coupled(roots0, arms0, n_steps, record_fn):
        roots = multi.canonicalize(multi.ensure_sectors(roots0))
        arms = list(arms0)
        out = [record_fn(roots, arms)]
        for _ in range(n_steps):
            roots = multi.apply_tdvp(roots, mpo, 0.5 * dt, 0, back_rank, k_exp=2, krylov_dim=6)
            # Precompute exact right trace environments of id_r for global Tr(rho) pinning in L->R TDVP2!
            r_env = [None] * n_sites
            r_env[-1] = {(1, 1): jnp.ones((1,), dtype=jnp.complex128)}
            for s in range(n_sites - 1, 0, -1):
                nxt = {}
                for (l, r), core in roots[s].items():
                    if r in r_env[s] and (l, r) in id_r[s]:
                        # id_r[s][l, r] is (1, 1, 1) with entry 1.0
                        vec = core[:, 0, :] @ r_env[s][r]
                        nxt[l] = nxt[l] + vec if l in nxt else vec
                r_env[s - 1] = nxt
            l_env = {(0, 0): jnp.ones((1,), dtype=jnp.complex128)}
            for s in range(n_sites):
                if s:
                    roots[s - 1], roots[s] = multi.shift_right(roots[s - 1], roots[s])
                    nxt_l = {}
                    for (l, r), core in roots[s - 1].items():
                        if l in l_env and (l, r) in id_r[s - 1]:
                            vec = l_env[l] @ core[:, 0, :]
                            nxt_l[r] = nxt_l[r] + vec if r in nxt_l else vec
                    l_env = nxt_l
                charges = tuple(sorted({multi._local_charge(l, r) for l, r in roots[s]}))
                factors, centers = multi.enter_arm(roots[s], charges)
                # Build exact single-vector global trace functional on each charge's factor rows!
                root_t_lefts = []
                for ch in charges:
                    keys_ch = sorted(k for k in roots[s] if multi._local_charge(*k) == ch)
                    tl_acc = None
                    for k in keys_ch:
                        l_q, r_q = k
                        if k in id_r[s] and l_q in l_env and r_q in r_env[s]:
                            lr_vec = jnp.outer(l_env[l_q], r_env[s][r_q]).reshape(-1)
                            proj = factors[k].T @ lr_vec
                            tl_acc = proj if tl_acc is None else (tl_acc + proj)
                    root_t_lefts.append(tl_acc)
                centers, arms[s], _ = ca.advance_coupled_arm(
                    centers, arms[s], built['mpos'], built['t_vecs'], charges, dt,
                    cap=arm_rank, tdvp_cap=arm_rank, krylov_dim=krylov_dim,
                    root_t_lefts=tuple(root_t_lefts),
                )
                roots[s] = multi.leave_arm(roots[s], factors, centers, charges)
            roots = multi.apply_tdvp(roots, mpo, 0.5 * dt, n_sites - 1, back_rank, k_exp=2, krylov_dim=6)
            out.append(record_fn(roots, arms))
        return roots, arms, out

    rho_e0 = expm(-h_dimless / float(temp))
    rho_e0 /= np.trace(rho_e0)
    rho0_r = kubo.matrix_to_root_network(rho_e0)
    vac_arms = [tuple(v[None, :, None] for v in built['v_vac']) for _ in range(n_sites)]

    n_eq = int(round(t_eq / dt))
    r_eq, a_eq, eq_rec = evolve_coupled(
        rho0_r, vac_arms, n_eq,
        lambda r, a: (
            float(np.real(_coupled_arm_trace_inner(h_op_r, r, a, built['t_vecs']))),
            float(np.real(_coupled_arm_trace_inner(id_r, r, a, built['t_vecs']))),
        ),
    )
    eq_he = np.array([x[0] for x in eq_rec])
    eq_tr = np.array([x[1] for x in eq_rec])

    r_j0 = kubo.apply_ket_hermitian(r_eq, j_mat)
    n_steps = int(round(t_max / dt))
    _, _, cjj_rec = evolve_coupled(
        r_j0, a_eq, n_steps,
        lambda r, a: complex(_coupled_arm_trace_inner(j_op_r, r, a, built['t_vecs'])),
    )
    c_jj = np.asarray(cjj_rec, dtype=np.complex128)
    times = np.arange(n_steps + 1, dtype=np.float64) * dt
    d_t = np.concatenate([[0.0], np.cumsum(0.5 * (c_jj.real[:-1] + c_jj.real[1:]) * np.diff(times))])
    return dict(times=times, c_jj=c_jj, d_t=d_t, eq_he=eq_he, eq_tr=eq_tr)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n-sites', type=int, default=4)
    p.add_argument('--gamma-over-w0', type=float, default=0.50)
    p.add_argument('--m', type=int, default=4)
    p.add_argument('--rolloff', type=int, default=4)
    p.add_argument('--degrees', type=str, default=None, help='Comma-separated even WH degrees, e.g. 8,4,2,2')
    p.add_argument('--max-deg', type=int, default=8)
    p.add_argument('--comp-weight', type=float, default=1e-4)
    p.add_argument('--t-eq', type=float, default=12.0)
    p.add_argument('--t-max', type=float, default=12.0)
    p.add_argument('--dt', type=float, default=0.10)
    p.add_argument('--arm-rank', type=int, default=8)
    p.add_argument('--back-rank', type=int, default=16)
    p.add_argument('--krylov-dim', type=int, default=14)
    p.add_argument('--out', type=str, default=None)
    args = p.parse_args()

    b = build_mitric_unified_bath(
        args.gamma_over_w0, m=args.m, t_max=max(args.t_eq, args.t_max, 20.0),
        rolloff=args.rolloff, comp_weight=args.comp_weight, n_restarts=2, maxiter=900,
    )
    if args.degrees is not None:
        degrees = [int(x) for x in args.degrees.split(',')]
    else:
        # Adaptive even WH degrees chosen directly from total mode occupancy (n_bar_j + P_jj)
        degrees = []
        for nb, pj in zip(b['n_bars'], b['eig_P']):
            occ = float(nb + pj)
            if occ >= 2.0:
                degrees.append(min(args.max_deg, 8))
            elif occ >= 0.4:
                degrees.append(min(args.max_deg, 6))
            elif occ >= 0.05:
                degrees.append(4)
            else:
                degrees.append(2)
    print(f"=== Mitric Unified Finite-T Coupled WH (N={args.n_sites}, g/w0={args.gamma_over_w0}, m={args.m}, O(1/w^{args.rolloff})) ===", flush=True)
    print(f"  c_rel={b['c_rel']:.2e}, sw_rel={b['sw_rel']:.2e}, KMS(0.5..4)={np.round(b['kms_ratios'], 3)}, "
          f"n_bars={np.round(b['n_bars'], 3)}, eig_P={np.round(b['eig_P'], 3)}, degrees={degrees}", flush=True)
    t0 = time.perf_counter()
    res = compute_kubo_coupled(
        args.n_sites, b['omega'], b['gamma_dn'], b['gamma_up'], b['c'], degrees, b['n_bars'],
        t_eq=args.t_eq, t_max=args.t_max, dt=args.dt,
        arm_rank=args.arm_rank, back_rank=args.back_rank, krylov_dim=args.krylov_dim,
    )
    wall = time.perf_counter() - t0
    print(f"  Unified WH {degrees} [{wall:.1f}s]: "
          f"He={res['eq_he'][0]:.4f}->{res['eq_he'][-1]:.4f}, "
          f"tr_err={np.max(np.abs(res['eq_tr']-1)):.2e}, "
          f"C(0)={res['c_jj'][0].real:.4f}, D(end)={res['d_t'][-1]:.4f}", flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.out, times=res['times'], c_jj=res['c_jj'], d_t=res['d_t'],
                 eq_he=res['eq_he'], eq_tr=res['eq_tr'], n_bars=b['n_bars'], eig_P=b['eig_P'],
                 degrees=np.asarray(degrees), kms_ratios=b['kms_ratios'],
                 c_rel=b['c_rel'], sw_rel=b['sw_rel'], wall=wall)


if __name__ == '__main__':
    main()
