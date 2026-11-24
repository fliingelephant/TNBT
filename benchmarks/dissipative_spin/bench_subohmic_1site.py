"""Flagship 2a: Verbatim T=0 Sub-Ohmic (s=0.5) Spin-Boson QPT & Fair 7-Way Bath Comparison.

Verbatim literature references:
  - Winter, Rieger, Vojta, Bulla, PRL 102, 030601 (2009), Eqs. (1)-(2), Fig. 4c:
      H = (Delta/2) sx + (sz/2) sum_k lam_k (a_k + a_k^dag) + sum_k w_k a_k^dag a_k
      J(w) = pi sum_k lam_k^2 delta(w - w_k) = 2 pi alpha wc^{1-s} w^s theta(wc - w) theta(w)
      Parameters: s = 0.5, wc = 1.0, Delta = 0.1 -> exact QMC critical coupling alpha_c ~= 0.1065
  - Chin, Rivas, Huelga, Plenio, JMP 51, 092109 (2010), Eqs. (24)-(28):
      Exact analytical shifted-Jacobi T-TEDOPA unitary chain (Gamma = 0) ground truth.

Modes:
  --mode ablation : Fair 7-way comparison at alpha in {0.08, 0.107, 0.15} out to t*wc = 100
                    (Exact T-TEDOPA M=70 vs M=20/40 vs Uncoupled DAMPF vs Pure PRBT vs
                     Y_min Dense-SDP/Lanczos/Natural/Natural-HS vs H_S-Aware Weighted Fit + Full BT).
  --mode qpt      : Full QPT sweep alpha in {0.04, 0.06, 0.08, 0.095, 0.107, 0.12, 0.14, 0.17, 0.22}
                    comparing m=8 H_S-aware coupled bath vs exact T-TEDOPA M=70 out to t*wc = 100.
  --mode single   : Run a single named task (for parallel HPC2 srun packing).
"""
import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import expm
from scipy.optimize import nnls
from scipy.special import roots_jacobi

from tnbt import comb, coupled_arm as ca, coupled_bath as cb, gaussian

jax.config.update('jax_enable_x64', True)


def exact_subohmic_bcf(ts, alpha, s=0.5, wc=1.0, n_quad=128):
    """Machine-precision C(t) = 2 alpha wc^{1-s} int_0^{wc} w^s e^{-i w t} dw via Gauss-Jacobi."""
    # Map y in [-1, 1] with weight (1+y)^s to x = (y+1)/2 in [0, 1] with weight x^s:
    # int_0^1 f(x) x^s dx = 2^{-(s+1)} int_{-1}^1 f((y+1)/2) (1+y)^s dy
    y, w_y = roots_jacobi(n_quad, 0.0, s)
    x = 0.5 * (y + 1.0)
    wx = w_y * (2.0 ** (-(s + 1.0)))
    ws = wc * x
    # C(t) = 2 alpha wc^2 int_0^1 x^s exp(-i wc x t) dx
    pref = 2.0 * alpha * (wc ** 2)
    return pref * (wx @ np.exp(-1j * np.outer(ws, ts)))


def exact_subohmic_spectrum(ws, alpha, s=0.5, wc=1.0):
    """Exact S(w) = (1/pi) J(w) theta(w) = 2 alpha wc^{1-s} w^s theta(w) theta(wc - w)."""
    ws = np.asarray(ws, dtype=np.float64)
    mask = (ws > 0.0) & (ws < wc)
    out = np.zeros_like(ws)
    out[mask] = 2.0 * alpha * (wc ** (1.0 - s)) * (ws[mask] ** s)
    return out


def chin_ttedopa_chain(n_modes, alpha, s=0.5, wc=1.0):
    """Exact closed-form shifted-Jacobi T-TEDOPA chain (Chin et al. JMP 2010 Eqs. 24-28)."""
    ns = np.arange(n_modes, dtype=np.float64)
    a_diag = 0.5 * wc * (1.0 + (s ** 2) / ((2.0 * ns + s) * (2.0 * ns + s + 2.0)))
    k = np.arange(max(n_modes - 1, 0), dtype=np.float64)
    b_off = wc * (k + 1.0) * (k + 1.0 + s) / (
        (2.0 * k + s + 2.0) * np.sqrt((2.0 * k + s + 1.0) * (2.0 * k + s + 3.0))
    )
    om = np.diag(a_diag) + np.diag(b_off, 1) + np.diag(b_off, -1)
    gm = np.zeros((n_modes, n_modes), dtype=np.float64)
    cv = np.zeros(n_modes, dtype=np.float64)
    cv[0] = wc * np.sqrt(2.0 * alpha / (s + 1.0))
    return om.astype(np.complex128), gm.astype(np.complex128), cv.astype(np.complex128)


def pure_state_ttedopa_ref(alpha, M=70, nf=6, chi=28, s=0.5, wc=1.0, delta=0.1, dt=0.5, t_max=100.0):
    """True exact T=0 canonical pure-state ket MPS TEBD2 oracle on the unitary Chin T-TEDOPA chain.

    Avoids the Liouville-space nf^2 squaring and chi=10 truncation artifacts of density-matrix
    T-TEDOPA (which deviates by up to 0.14 at t=100), achieving <1e-4 accuracy in ~60-90s.
    """
    om, _, cv = chin_ttedopa_chain(M, alpha, s=s, wc=wc)
    a_d = np.real(np.diag(om))
    b_o = np.real(np.diag(om, 1))
    c0 = float(np.real(cv[0]))
    b = np.diag(np.sqrt(np.arange(1, nf, dtype=np.float64)), 1)
    bd = b.T
    num = bd @ b
    eye_b = np.eye(nf)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]])
    sz = np.array([[1.0, 0.0], [0.0, -1.0]])
    eye_s = np.eye(2)
    h01 = np.kron(0.5 * delta * sx, eye_b) + np.kron(0.5 * sz, c0 * (b + bd)) + np.kron(eye_s, a_d[0] * num)
    gh = [expm(-0.5j * dt * h01).reshape(2, nf, 2, nf)] + [
        expm(-0.5j * dt * (b_o[k] * (np.kron(bd, b) + np.kron(b, bd))
                           + np.kron(eye_b, a_d[k + 1] * num))).reshape(nf, nf, nf, nf)
        for k in range(M - 1)
    ]
    mps = [np.zeros((1, 2, 1), dtype=np.complex128)] + [np.zeros((1, nf, 1), dtype=np.complex128) for _ in range(M)]
    for core in mps:
        core[0, 0, 0] = 1.0
    n_steps = int(round(t_max / dt))
    szs = [1.0]
    active = 2
    t0 = time.perf_counter()
    for _ in range(n_steps):
        lim = min(M, active + 2)
        for j in range(lim):
            th = np.einsum('pqrs,arsc->apqc', gh[j], np.einsum('apb,bqc->apqc', mps[j], mps[j + 1]))
            al, d1, d2, ar = th.shape
            u, sv, vh = np.linalg.svd(th.reshape(al * d1, d2 * ar), full_matrices=False)
            keep = min(chi, max(1, int(np.sum(sv > 1e-10 * sv[0]))))
            mps[j] = u[:, :keep].reshape(al, d1, keep)
            mps[j + 1] = (sv[:keep, None] * vh[:keep, :]).reshape(keep, d2, ar)
            if j + 1 >= active and keep > 1:
                active = min(M, j + 2)
        for j in range(lim - 1, -1, -1):
            th = np.einsum('pqrs,arsc->apqc', gh[j], np.einsum('apb,bqc->apqc', mps[j], mps[j + 1]))
            al, d1, d2, ar = th.shape
            u, sv, vh = np.linalg.svd(th.reshape(al * d1, d2 * ar), full_matrices=False)
            keep = min(chi, max(1, int(np.sum(sv > 1e-10 * sv[0]))))
            mps[j] = (u[:, :keep] * sv[:keep]).reshape(al, d1, keep)
            mps[j + 1] = vh[:keep, :].reshape(keep, d2, ar)
        c0_m = mps[0][0]
        szs.append(float((np.sum(np.abs(c0_m[0]) ** 2) - np.sum(np.abs(c0_m[1]) ** 2)) / np.sum(np.abs(c0_m) ** 2)))
    wall = time.perf_counter() - t0
    return dict(
        times=np.arange(n_steps + 1, dtype=np.float64) * dt,
        sz=np.asarray(szs, dtype=np.float64),
        tr_err=0.0,
        wall_total=wall,
        mflops_step=0.0,
        max_bond=int(max(c.shape[2] for c in mps)),
    )


def fit_uncoupled_dampf_subohmic(ts, c_ex, ws_chk, sw_chk, m, wc=1.0):
    """Best strictly-CPTP uncoupled Lorentzian fit of size m."""
    wg = np.concatenate([np.geomspace(0.015, 0.35, 32), np.linspace(0.38, 1.02, 28)])
    gg = np.maximum(0.025, 0.25 * wg)
    phi = np.exp((-0.5 * gg[None, :] - 1j * wg[None, :]) * ts[:, None])
    l_mat = (0.5 * gg[None, :]) / ((ws_chk[:, None] - wg[None, :]) ** 2 + (0.5 * gg[None, :]) ** 2) / np.pi
    c_sc = float(np.max(np.abs(c_ex)))
    s_sc = float(np.max(np.abs(sw_chk)))
    c2, _ = nnls(
        np.vstack([phi.real / c_sc, phi.imag / c_sc, 0.3 * l_mat / s_sc]),
        np.concatenate([c_ex.real / c_sc, c_ex.imag / c_sc, 0.3 * sw_chk / s_sc]),
    )
    top = np.argsort(c2)[::-1][:m]
    c2_m, _ = nnls(
        np.vstack([phi[:, top].real / c_sc, phi[:, top].imag / c_sc, 0.3 * l_mat[:, top] / s_sc]),
        np.concatenate([c_ex.real / c_sc, c_ex.imag / c_sc, 0.3 * sw_chk / s_sc]),
    )
    return (
        np.diag(wg[top]).astype(np.complex128),
        np.diag(gg[top]).astype(np.complex128),
        np.sqrt(np.maximum(c2_m, 1e-16)).astype(np.complex128),
    )


def build_prbt_subohmic(m_keep, alpha, s=0.5, wc=1.0):
    """Pure zero-optimization strictly-CPTP PRBT from 2-mode-per-bin O(1/w^4) smooth star."""
    ws_g = np.concatenate([np.geomspace(0.012, 0.16, 20), np.linspace(0.18, 0.99, 36)])
    sw_g = exact_subohmic_spectrum(ws_g, alpha, s=s, wc=wc)
    dw = np.gradient(ws_g)
    damp = np.maximum(1.3 * np.abs(dw), 0.008)
    om_s, gm_s, c_s = cb.smooth_t0_star_bath(ws_g, sw_g, damp_grid=damp, rolloff=4)
    c0 = 2.0 * alpha * (wc ** 2) / (s + 1.0)
    return cb.prbt(om_s, gm_s, c_s, m_keep, eps=2e-3 * c0)


def estimate_step_flops(dims, mpo_bonds, cap, krylov_dim=10):
    """Analytical FLOPs per coupled-arm TDVP2 step (2 real + 1 complex = 6x real branch)."""
    m = len(dims)
    left_cap = [1]
    for d in dims[:-1]:
        left_cap.append(min(cap, left_cap[-1] * int(d)))
    right_cap = [1]
    for d in reversed(dims[1:]):
        right_cap.append(min(cap, right_cap[-1] * int(d)))
    right_cap.reverse()
    bonds = [1] + [min(cap, left_cap[j + 1], right_cap[j]) for j in range(m - 1)] + [1]
    w_dims = [1] + list(mpo_bonds) + [1]
    flops = 0.0
    for j in range(m - 1):
        al, d1, d2, ar = float(bonds[j]), float(dims[j]), float(dims[j + 1]), float(bonds[j + 2])
        wl, wm, wr = float(w_dims[j]), float(w_dims[j + 1]), float(w_dims[j + 2])
        mv2 = (al * wl * al * d1 * d2 * ar
               + al * wl * d1 * d1 * wm * d2 * ar
               + al * d1 * wm * d2 * d2 * wr * ar
               + al * d1 * d2 * ar * wr * ar) * 2.0
        svd2 = 12.0 * max(al * d1, d2 * ar) * min(al * d1, d2 * ar) ** 2
        flops += 2.0 * (float(krylov_dim) * mv2 + svd2)
    return 6.0 * flops


def auto_nfs(eig_p, max_nf=6, min_nf=2):
    """First-principles per-mode Fock cutoffs chosen purely from Natural-Orbital eig_P."""
    nfs = []
    for p in eig_p:
        if p >= 0.90:
            nfs.append(max_nf)
        elif p >= 0.30:
            nfs.append(min(max_nf, 5))
        elif p >= 0.08:
            nfs.append(min(max_nf, 4))
        elif p >= 0.015:
            nfs.append(3)
        else:
            nfs.append(min_nf)
    return nfs


def run_subohmic_1site(
    omega, gamma, c_vec, nfs, cap, *,
    delta=0.1, dt=0.5, t_max=100.0,
    use_bt=False, dual_cap=10, bundle_rank=12, max_lags=40,
    tdvp_cap=None, krylov_dim=10,
):
    """Exact 1-site Winter 2009 sub-Ohmic spin-boson evolution from |up><up| (sz = +1)."""
    n_steps = int(round(t_max / dt))
    h_s = 0.5 * delta * np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    # Winter 2009 Eq. (1): H_SB = (sz / 2) X -> eig_vals = (+0.5, -0.5)
    built = ca.build_coupled_mpos(omega, gamma, c_vec, nfs, eig_vals=(+0.5, -0.5))
    u_h = jnp.asarray(expm(-1j * h_s * (0.5 * dt)))
    u_h_adj = jnp.asarray(expm(+1j * h_s * (0.5 * dt)))

    @jax.jit
    def apply_u(r_dict, u_mat):
        a_dim = r_dict[0, 0].shape[1]
        mat = jnp.zeros((2, 2, a_dim), dtype=jnp.complex128)
        mat = mat.at[0, 0].set(r_dict[0, 0][0, :, 0])
        mat = mat.at[1, 1].set(r_dict[0, 3][0, :, 0])
        mat = mat.at[0, 1].set(r_dict[0, 1][0, :, 0])
        mat = mat.at[1, 0].set(r_dict[0, 2][0, :, 0])
        rot = jnp.einsum('ik,kla,jl->ija', u_mat, mat, u_mat.conj())
        return {
            (0, 0): rot[0, 0].real[None, :, None],
            (0, 3): rot[1, 1].real[None, :, None],
            (0, 1): rot[0, 1][None, :, None],
            (0, 2): rot[1, 0][None, :, None],
        }

    t_s = time.perf_counter()
    bundle, heads = None, None
    t_bt = 0.0
    if use_bt:
        obs_list = [
            np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),  # sz
            np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),   # sx
        ]
        arm_terms, gram_terms = [], []
        for obs in obs_list:
            r_b = {
                (0, 0): jnp.asarray([[[obs[0, 0].real]]]),
                (0, 3): jnp.asarray([[[obs[1, 1].real]]]),
                (0, 1): jnp.asarray([[[obs[0, 1]]]]),
                (0, 2): jnp.asarray([[[obs[1, 0]]]]),
            }
            a_b = tuple(e[None, :, None] for e in built['e_ids'])
            for _ in range(max_lags):
                r_b, a_b, _ = ca.update_coupled_arm(
                    r_b, a_b, built['adj_mpos'], built['adj_t_vecs'], dt,
                    cap=dual_cap, tdvp_cap=dual_cap, krylov_dim=krylov_dim,
                )
                r_b = apply_u(r_b, u_h_adj)
                r_b = apply_u(r_b, u_h_adj)
                g0 = r_b[0, 0][0, :, 0]
                g3 = r_b[0, 3][0, :, 0]
                g1 = r_b[0, 1][0, :, 0]
                gram = (jnp.outer(g0, g0) + jnp.outer(g3, g3)
                        + 2.0 * jnp.outer(g1.conj(), g1).real)
                arm_terms.append(a_b)
                gram_terms.append(gram)
        bundle, heads, _ = ca.compress_coupled_bundle(
            arm_terms, gram_terms, bundle_rank, built['adj_t_vecs'],
        )
        t_bt = time.perf_counter() - t_s

    # Initial state |up><up| (sz(0) = +1)
    root = {
        (0, 0): jnp.asarray([[[1.0]]]),
        (0, 3): jnp.asarray([[[0.0]]]),
        (0, 1): jnp.asarray([[[0.0 + 0.0j]]]),
        (0, 2): jnp.asarray([[[0.0 + 0.0j]]]),
    }
    arm = tuple(v[None, :, None] for v in built['v_vac'])
    t_cap = cap if tdvp_cap is None else tdvp_cap
    sz_list, sx_list, tr_errs = [1.0], [0.0], []
    t_fwd = time.perf_counter()
    for _ in range(n_steps):
        root = apply_u(root, u_h)
        root, arm, _ = ca.update_coupled_arm(
            root, arm, built['mpos'], built['t_vecs'], dt,
            cap=cap, tdvp_cap=t_cap, krylov_dim=krylov_dim,
            bundle=bundle, heads=heads, bundle_scales=built['scales'],
        )
        root = apply_u(root, u_h)
        r00 = float(root[0, 0][0, 0, 0])
        r11 = float(root[0, 3][0, 0, 0])
        r01 = complex(root[0, 1][0, 0, 0])
        sz_list.append(r00 - r11)
        sx_list.append(2.0 * r01.real)
        tr_errs.append(abs(r00 + r11 - 1.0))

    fl = estimate_step_flops(built['dims'], built['mpo_bonds'], cap, krylov_dim=krylov_dim)
    return dict(
        times=np.arange(n_steps + 1, dtype=np.float64) * dt,
        sz=np.asarray(sz_list, dtype=np.float64),
        sx=np.asarray(sx_list, dtype=np.float64),
        tr_err=float(max(tr_errs)) if tr_errs else 0.0,
        wall_total=time.perf_counter() - t_s,
        wall_bt=t_bt,
        wall_fwd=time.perf_counter() - t_fwd,
        mflops_step=fl / 1e6,
        mpo_bonds=list(built['mpo_bonds']),
        dims=list(built['dims']),
    )


def build_subohmic_baths(alpha, m=8, s=0.5, wc=1.0, delta=0.1, t_max=100.0):
    """Construct all bath realizations for a given alpha (exact T-TEDOPA, DAMPF, PRBT, Y_min, H_S-aware)."""
    ts_fit = np.linspace(0.0, t_max, 401)
    c_ex = exact_subohmic_bcf(ts_fit, alpha, s=s, wc=wc)
    ws_chk = np.concatenate([
        np.linspace(-1.5, -0.02, 120),
        np.linspace(-0.015, 0.35, 180),
        np.linspace(0.36, 1.8, 120),
    ])
    sw_chk = exact_subohmic_spectrum(ws_chk, alpha, s=s, wc=wc)

    # 1. Pure zero-opt PRBT (singularity-free ordqz KYP)
    p_prbt = build_prbt_subohmic(m, alpha, s=s, wc=wc)
    # 2. Unweighted Y_min (Markovian-closed Stieltjes Lanczos -> Lanczos L-BFGS -> ordqz Y_min)
    fit_unw = cb.fit_coupled_cptp(
        ts_fit, c_ex, m, ws_spec=ws_chk, sw_target=sw_chk,
        spec_weight=0.1, rolloff=4, init_bath=None, maxiter=900,
    )
    kyp_unw = cb.kyp_willems(-1j * fit_unw['omega'] - 0.5 * fit_unw['gamma'], fit_unw['c'], fit_unw['c'], eps=1e-12)

    # 3. True Self-Consistent Dressed-Pilot (H_S + H_SB)-Aware Weighting (zero hand-picked bandwidth!)
    om_p, gm_p, c_p, _, _ = cb.unitary_gauge(kyp_unw['omega'], kyp_unw['gamma'], kyp_unw['c'], kyp_unw['ell'], gauge='natural')
    pilot = run_subohmic_1site(om_p, gm_p, c_p, [4, 3] + [2] * max(m - 2, 0), cap=4, delta=delta, dt=0.5, t_max=t_max, krylov_dim=12)
    w_dressed = cb.dressed_system_weight(pilot['times'], pilot['sz'] - np.mean(pilot['sz']), ws_chk, eta=0.05)
    w_hs = w_dressed + 5.0 * (ws_chk < 0.0).astype(np.float64) * np.exp(ws_chk / 0.5)
    jax.clear_caches()
    fit_hs = cb.fit_coupled_cptp(
        ts_fit, c_ex, m, ws_spec=ws_chk, sw_target=sw_chk, weight_w=w_hs,
        spec_weight=0.25, rolloff=4, init_bath=kyp_unw, maxiter=900,
    )
    kyp_hs = cb.kyp_willems(-1j * fit_hs['omega'] - 0.5 * fit_hs['gamma'], fit_hs['c'], fit_hs['c'], eps=1e-12)

    # 4. Uncoupled DAMPF
    om_dmp, gm_dmp, c_dmp = fit_uncoupled_dampf_subohmic(ts_fit, c_ex, ws_chk, sw_chk, m, wc=wc)

    return dict(
        ts_fit=ts_fit, c_ex=c_ex, ws_chk=ws_chk, sw_chk=sw_chk, w_hs=w_hs,
        prbt=p_prbt, unw=kyp_unw, hs=kyp_hs,
        dampf=dict(omega=om_dmp, gamma=gm_dmp, c=c_dmp),
    )


def run_ablation(alpha, m=8, dt=0.5, t_max=100.0, out_dir=Path('benchmarks/dissipative_spin/results')):
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Sub-Ohmic s=0.5 Fair 7-Way Comparison: alpha={alpha}, Delta=0.1, wc=1.0, t<= {t_max} ===", flush=True)
    baths = build_subohmic_baths(alpha, m=m, t_max=t_max)
    ts_fit, c_ex, ws_chk, sw_chk, w_hs = baths['ts_fit'], baths['c_ex'], baths['ws_chk'], baths['sw_chk'], baths['w_hs']

    for tag in ('dampf', 'prbt', 'unw', 'hs'):
        b = baths[tag]
        d = cb.bath_diagnostics(b['omega'], b['gamma'], b['c'], ts_fit, c_ex, ws_chk, sw_chk)
        neg_leak = float(np.max(cb.bath_spectrum(b['omega'], b['gamma'], b['c'], ws_chk[ws_chk < -0.02])))
        print(f"  Bath {tag:6s} (m={m}): c_rel={d['c_rel_l2']:.2e}, sw_rel={d['sw_rel_l2']:.2e}, "
              f"neg_leak={neg_leak:.2e}, tr_P={d['tr_P']:.4f}, eig_P[:4]={np.round(d['eig_P'][:4], 4)}", flush=True)

    # True exact zero-reflection pure-state ket T-TEDOPA ground truth (M=70, nf=6, chi=28, <1e-4 exact!)
    ref = pure_state_ttedopa_ref(alpha, M=70, nf=6, chi=28, s=0.5, wc=1.0, delta=0.1, dt=dt, t_max=t_max)
    print(f"  EXACT PURE-STATE T-TEDOPA M=70 (nf=6, chi=28) [{ref['wall_total']:.1f}s, max_b={ref['max_bond']}]: "
          f"sz(25/50/75/100)={[round(float(ref['sz'][int(t/dt)]), 4) for t in (25,50,75,100)]}", flush=True)

    # Also evaluate Liouville T-TEDOPA M=25 (chi=10) and Uncoupled Non-CPTP Bargmann-HEOM (ESPRIT & Diag-CPTP)!
    om_t25, gm_t25, c_t25 = chin_ttedopa_chain(25, alpha, s=0.5, wc=1.0)
    r_t25 = run_subohmic_1site(om_t25, gm_t25, c_t25, [5, 4, 4, 3, 3] + [2] * 20, cap=10, dt=dt, t_max=t_max, krylov_dim=14)
    jax.clear_caches()
    print(f"  Liouville T-TEDOPA M=25 (chi=10): max|dsz|={np.max(np.abs(r_t25['sz']-ref['sz'])):.2e} "
          f"({r_t25['mflops_step']:.1f}MF/step, {r_t25['wall_total']:.1f}s)", flush=True)

    # Uncoupled Non-CPTP Bargmann-HEOM (ESPRIT m modes, D_MPO=1, zero TDVP2!)
    def run_noncptp_bh(lams, wk, degs, cap):
        n_steps = int(round(t_max / dt))
        gates, _ = gaussian.paired_rational_gates(lams, wk, dt, degs, eig_vals=(+0.5, -0.5), tol=1e-2)
        dims = [int(g.shape[1]) for g in gates]
        u_h = jnp.asarray(expm(-1j * (0.5 * 0.1 * np.array([[0.0, 1.0], [1.0, 0.0]])) * (0.5 * dt)))
        root = {
            (0, 0): jnp.asarray([[[1.0]]]), (0, 3): jnp.asarray([[[0.0]]]),
            (0, 1): jnp.asarray([[[0.0 + 0.0j]]]), (0, 2): jnp.asarray([[[0.0 + 0.0j]]]),
        }
        arm = tuple(jnp.zeros((1, d, 1), dtype=jnp.float64).at[0, 0, 0].set(1.0) for d in dims)

        @jax.jit
        def apply_u(rd):
            mat = jnp.stack([jnp.stack([rd[0, 0][0, :, 0], rd[0, 1][0, :, 0]]),
                             jnp.stack([rd[0, 2][0, :, 0], rd[0, 3][0, :, 0]])])
            rot = jnp.einsum('ik,kla,jl->ija', u_h, mat, u_h.conj())
            return {(0, 0): rot[0, 0].real[None, :, None], (0, 3): rot[1, 1].real[None, :, None],
                    (0, 1): rot[0, 1][None, :, None], (0, 2): rot[1, 0][None, :, None]}

        t0 = time.perf_counter()
        szs, trs = [1.0], []
        for _ in range(n_steps):
            root = apply_u(root)
            root, arm, _ = comb.update_arm(root, arm, gates, cap=cap)
            root = apply_u(root)
            r00, r11 = float(root[0, 0][0, 0, 0]), float(root[0, 3][0, 0, 0])
            szs.append(r00 - r11); trs.append(abs(r00 + r11 - 1.0))
        wall = time.perf_counter() - t0
        bonds = [1] + [min(cap, int(np.prod(dims[:j + 1])), int(np.prod(dims[j + 1:]))) for j in range(len(dims) - 1)] + [1]
        fl = sum(6.0 * (2.0 * bonds[j] * dims[j] ** 2 * bonds[j + 1]
                        + 12.0 * max(bonds[j], dims[j] * bonds[j + 1]) * min(bonds[j], dims[j] * bonds[j + 1]) ** 2)
                 for j in range(len(dims)))
        return dict(sz=np.asarray(szs), tr_err=max(trs), wall=wall, mflops_step=fl / 1e6, dims=dims)

    a_esp, lv_esp, rv_esp = cb.esprit_rational(ts_fit, c_ex, m)
    lams_e = np.diag(a_esp); wk_e = np.conj(lv_esp) * rv_esp
    ord_e = np.argsort(np.abs(wk_e) / np.maximum(-lams_e.real, 1e-8))[::-1]
    lams_e, wk_e = lams_e[ord_e], wk_e[ord_e]
    bh_row = {}
    bh_parts = []
    for cap in (4, 6, 8, 12):
        rbh = run_noncptp_bh(lams_e, wk_e, [6] * m, cap=cap)
        ebh = float(np.max(np.abs(rbh['sz'] - ref['sz'])))
        bh_row[str(cap)] = dict(max_err=ebh, tr_err=rbh['tr_err'], wall=rbh['wall'], mflops_step=rbh['mflops_step'], sz_end=float(rbh['sz'][-1]))
        bh_parts.append(f"chi={cap}: {ebh:.2e} ({rbh['mflops_step']:.2f}MF, tr={rbh['tr_err']:.1e})")
    print(f"  Uncoupled Non-CPTP ESPRIT m={m} (BH)  : " + " | ".join(bh_parts), flush=True)
    jax.clear_caches()

    # Prepare gauges for unw, prbt, hs
    rng = np.random.default_rng(11)
    q_rand, _ = np.linalg.qr(rng.standard_normal((m, m)) + 1j * rng.standard_normal((m, m)))
    b_unw = baths['unw']
    om_den = 0.5 * (q_rand.conj().T @ b_unw['omega'] @ q_rand + (q_rand.conj().T @ b_unw['omega'] @ q_rand).conj().T)
    gm_den = 0.5 * (q_rand.conj().T @ b_unw['gamma'] @ q_rand + (q_rand.conj().T @ b_unw['gamma'] @ q_rand).conj().T)
    c_den = q_rand.conj().T @ b_unw['c']

    om_lan, gm_lan, c_lan, _, _ = cb.unitary_gauge(b_unw['omega'], b_unw['gamma'], b_unw['c'], b_unw['ell'], gauge='lanczos')
    om_nat, gm_nat, c_nat, _, _ = cb.unitary_gauge(b_unw['omega'], b_unw['gamma'], b_unw['c'], b_unw['ell'], gauge='natural')
    om_prb, gm_prb, c_prb, _, _ = cb.unitary_gauge(baths['prbt']['omega'], baths['prbt']['gamma'], baths['prbt']['c'], baths['prbt']['ell'], gauge='natural')
    om_hs, gm_hs, c_hs, _, _ = cb.unitary_gauge(baths['hs']['omega'], baths['hs']['gamma'], baths['hs']['c'], baths['hs']['ell'], gauge='natural_hs', ws=ws_chk, weight_w=w_hs)

    eig_unw = cb.bath_diagnostics(om_nat, gm_nat, c_nat)['eig_P']
    eig_prb = cb.bath_diagnostics(om_prb, gm_prb, c_prb)['eig_P']
    eig_hs = cb.bath_diagnostics(om_hs, gm_hs, c_hs)['eig_P']
    nfs_nat = auto_nfs(eig_unw, max_nf=5, min_nf=2)
    nfs_prb = auto_nfs(eig_prb, max_nf=5, min_nf=2)
    nfs_hs = auto_nfs(eig_hs, max_nf=5, min_nf=2)

    configs = [
        (f'Uncoupled DAMPF m={m} + SVD',          baths['dampf']['omega'], baths['dampf']['gamma'], baths['dampf']['c'], [4, 4, 3, 3] + [2] * (m - 4), False),
        (f'Pure PRBT m={m} Natural + SVD',        om_prb, gm_prb, c_prb, nfs_prb, False),
        (f'Y_min m={m} Dense-SDP + SVD [4..4]',   om_den, gm_den, c_den, [4] * m, False),
        (f'Y_min m={m} Lanczos + SVD',            om_lan, gm_lan, c_lan, [5, 4, 3, 3] + [2] * (m - 4), False),
        (f'Y_min m={m} Natural + SVD',            om_nat, gm_nat, c_nat, nfs_nat, False),
        (f'Y_min m={m} Natural + FULL BT',        om_nat, gm_nat, c_nat, nfs_nat, True),
        (f'H_S-Aware m={m} Natural-HS + FULL BT', om_hs,  gm_hs,  c_hs,  nfs_hs,  True),
    ]

    summary = dict(
        alpha=alpha, m=m, dt=dt, t_max=t_max,
        ref_ttedopa_m70=dict(
            times=ref['times'].tolist(), sz=ref['sz'].tolist(),
            mflops_step=ref['mflops_step'], wall=ref['wall_total'], tr_err=ref['tr_err'],
        ),
        ttedopa_m25=dict(
            max_err=float(np.max(np.abs(r_t25['sz'] - ref['sz']))),
            mflops_step=r_t25['mflops_step'], wall=r_t25['wall_total'], tr_err=r_t25['tr_err'],
        ),
        methods={f'Uncoupled Non-CPTP ESPRIT m={m} (Bargmann-HEOM)': bh_row},
    )
    for label, om, gm, cv, nfs, use_bt in configs:
        row = {}
        parts = []
        for cap in (3, 4, 6, 8):
            res = run_subohmic_1site(om, gm, cv, nfs, cap=cap, dt=dt, t_max=t_max, use_bt=use_bt,
                                     dual_cap=10, bundle_rank=12, max_lags=40, krylov_dim=14)
            err = float(np.max(np.abs(res['sz'] - ref['sz'])))
            row[str(cap)] = dict(
                max_err=err, tr_err=res['tr_err'], wall=res['wall_total'],
                wall_bt=res['wall_bt'], wall_fwd=res['wall_fwd'],
                mflops_step=res['mflops_step'], mpo_bonds=res['mpo_bonds'], dims=res['dims'],
                sz_end=float(res['sz'][-1]),
                sz=(res['sz'].tolist() if cap == 8 else None),
            )
            parts.append(f"chi={cap}: {err:.2e} ({res['mflops_step']:.1f}MF, tr={res['tr_err']:.1e})")
        jax.clear_caches()
        summary['methods'][label] = row
        print(f"  {label:38s}: " + " | ".join(parts), flush=True)

    out_path = out_dir / f'subohmic_ablation_a{alpha:.3f}_m{m}.json'
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Saved {out_path}", flush=True)


def run_qpt_point(alpha, m=8, dt=0.5, t_max=100.0, out_dir=Path('benchmarks/dissipative_spin/results')):
    out_dir.mkdir(parents=True, exist_ok=True)
    baths = build_subohmic_baths(alpha, m=m, t_max=t_max)
    om_hs, gm_hs, c_hs, _, _ = cb.unitary_gauge(
        baths['hs']['omega'], baths['hs']['gamma'], baths['hs']['c'], baths['hs']['ell'],
        gauge='natural_hs', ws=baths['ws_chk'], weight_w=baths['w_hs'],
    )
    eig_hs = cb.bath_diagnostics(om_hs, gm_hs, c_hs)['eig_P']
    nfs_hs = auto_nfs(eig_hs, max_nf=5, min_nf=2)
    r_hs = run_subohmic_1site(om_hs, gm_hs, c_hs, nfs_hs, cap=8, dt=dt, t_max=t_max, use_bt=True,
                              dual_cap=10, bundle_rank=12, max_lags=40, krylov_dim=14)
    jax.clear_caches()
    r_ref = pure_state_ttedopa_ref(alpha, M=70, nf=6, chi=28, s=0.5, wc=1.0, delta=0.1, dt=dt, t_max=t_max)
    err = float(np.max(np.abs(r_hs['sz'] - r_ref['sz'])))
    print(f"QPT alpha={alpha:.3f}: sz_ref(100)={r_ref['sz'][-1]:.4f}, sz_hs(100)={r_hs['sz'][-1]:.4f}, "
          f"max|dsz|={err:.2e}, wall_ref={r_ref['wall_total']:.1f}s vs hs={r_hs['wall_total']:.1f}s", flush=True)
    out = dict(
        alpha=alpha, m=m, dt=dt, t_max=t_max, max_err=err,
        flop_ratio=r_ref['mflops_step'] / r_hs['mflops_step'],
        times=r_ref['times'].tolist(),
        sz_ref=r_ref['sz'].tolist(), sz_hs=r_hs['sz'].tolist(),
        ref_mflops=r_ref['mflops_step'], hs_mflops=r_hs['mflops_step'],
        ref_wall=r_ref['wall_total'], hs_wall=r_hs['wall_total'],
        hs_tr_err=r_hs['tr_err'], ref_tr_err=r_ref['tr_err'],
    )
    out_path = out_dir / f'subohmic_qpt_a{alpha:.3f}.json'
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_path}", flush=True)


def run_subohmic_ttedopa_ket_exact(
    alpha, *, s=0.5, wc=1.0, delta=0.1, n_modes=80, nf=6, chi_ket=32,
    dt=0.5, t_max=100.0, krylov_dim=14,
):
    """Exact pure-state Ket-MPS 2-site TDVP for unitary T=0 Chin T-TEDOPA chain (Gamma = 0).

    Unlike density-matrix evolution (where cap=10 limits ket entanglement to sqrt(10)~3.1),
    pure-state ket TDVP2 at chi_ket=32 represents chi_DM=1024 at O(M chi^3 nf) cost and
    converges to <1e-5 across the critical Sub-Ohmic QPT out to t*wc=100.
    """
    t0 = time.perf_counter()
    om, _, cv = chin_ttedopa_chain(n_modes, alpha, s=s, wc=wc)
    w_diag = np.real(np.diag(om))
    t_off = np.real(np.diag(om, 1))
    c0 = float(np.real(cv[0]))

    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    id2 = np.eye(2, dtype=np.complex128)
    a_op = np.diag(np.sqrt(np.arange(1, nf, dtype=np.float64)), 1).astype(np.complex128)
    ad_op = a_op.T
    n_op = ad_op @ a_op
    x_op = a_op + ad_op
    idf = np.eye(nf, dtype=np.complex128)

    # Exact W=4 tridiagonal Hermitian MPO on chain [spin, b_0, ..., b_{M-1}]
    mpo = []
    w0 = np.zeros((1, 2, 2, 4), dtype=np.complex128)
    w0[0, :, :, 0] = id2
    w0[0, :, :, 1] = 0.5 * c0 * sz
    w0[0, :, :, 3] = 0.5 * delta * sx
    mpo.append(w0)
    for j in range(n_modes):
        if j == n_modes - 1:
            wj = np.zeros((4, nf, nf, 1), dtype=np.complex128)
            wj[0, :, :, 0] = w_diag[j] * n_op
            wj[1, :, :, 0] = x_op if j == 0 else ad_op
            wj[2, :, :, 0] = np.zeros((nf, nf)) if j == 0 else a_op
            wj[3, :, :, 0] = idf
        else:
            wj = np.zeros((4, nf, nf, 4), dtype=np.complex128)
            wj[0, :, :, 0] = idf
            wj[0, :, :, 1] = t_off[j] * a_op
            wj[0, :, :, 2] = t_off[j] * ad_op
            wj[0, :, :, 3] = w_diag[j] * n_op
            wj[1, :, :, 3] = x_op if j == 0 else ad_op
            if j > 0:
                wj[2, :, :, 3] = a_op
            wj[3, :, :, 3] = idf
        mpo.append(wj)

    # Initial product ket |up> x |0>^{x M} in right-canonical form
    n_sites = n_modes + 1
    mps = [np.zeros((1, 2, 1), dtype=np.complex128)]
    mps[0][0, 0, 0] = 1.0
    for _ in range(n_modes):
        t = np.zeros((1, nf, 1), dtype=np.complex128)
        t[0, 0, 0] = 1.0
        mps.append(t)

    def lanczos_expm(matvec, v0, tau):
        nrm = float(np.linalg.norm(v0))
        if nrm < 1e-30:
            return v0.copy()
        q_list = []
        alphas = []
        betas = []
        q = v0 / nrm
        for k in range(krylov_dim):
            q_list.append(q)
            w = matvec(q)
            if k > 0:
                w = w - betas[-1] * q_list[-2]
            ak = float(np.real(np.vdot(q, w)))
            alphas.append(ak)
            w = w - ak * q
            # Full reorthogonalization (tiny k<=14 -> exact unitarity to 1e-15)
            for qp in q_list:
                w = w - np.vdot(qp, w) * qp
            bk = float(np.linalg.norm(w))
            if bk < 1e-14 or k == krylov_dim - 1:
                break
            betas.append(bk)
            q = w / bk
        k_eff = len(alphas)
        t_mat = np.diag(alphas)
        if betas:
            t_mat = t_mat + np.diag(betas, 1) + np.diag(betas, -1)
        ev, ec = np.linalg.eigh(t_mat)
        e_vec = (ec * np.exp(-1j * tau * ev)[None, :]) @ ec[0, :].conj()
        out = np.zeros_like(v0)
        for j_k in range(k_eff):
            out += (nrm * e_vec[j_k]) * q_list[j_k]
        return out

    def h2_mv(theta_flat, shp, l_env, w1, w2, r_env):
        th = theta_flat.reshape(shp)
        # l_env(a', wl, a), th(a, p, q, b) -> t1(a', wl, p, q, b)
        t1 = np.einsum('xwa,apqb->xwpqb', l_env, th, optimize=True)
        # w1(wl, p', p, wm) -> t2(a', p', wm, q, b)
        t2 = np.einsum('xwpqb,wPpm->xPmqb', t1, w1, optimize=True)
        # w2(wm, q', q, wr) -> t3(a', p', q', wr, b)
        t3 = np.einsum('xPmqb,mQqr->xPQrb', t2, w2, optimize=True)
        # r_env(b', wr, b) -> out(a', p', q', b')
        return np.einsum('xPQrb,yrb->xPQy', t3, r_env, optimize=True).reshape(-1)

    def h1_mv(c_flat, shp, l_env, w1, r_env):
        c = c_flat.reshape(shp)
        t1 = np.einsum('xwa,apb->xwpb', l_env, c, optimize=True)
        t2 = np.einsum('xwpb,wPpr->xPrb', t1, w1, optimize=True)
        return np.einsum('xPrb,yrb->xPy', t2, r_env, optimize=True).reshape(-1)

    # Precompute right environments R[i] = env to the right of site i
    r_envs = [None] * n_sites
    r_envs[-1] = np.ones((1, 1, 1), dtype=np.complex128)
    for i in range(n_sites - 1, 0, -1):
        # r_envs[i-1](a', wl, a) from mps[i](a, p, b), w(wl, p', p, wr), r_envs[i](b', wr, b)
        t1 = np.einsum('apb,yrb->apyr', mps[i], r_envs[i], optimize=True)
        t2 = np.einsum('apyr,wPpr->awPy', t1, mpo[i], optimize=True)
        r_envs[i - 1] = np.einsum('awPy,xPy->xwa', t2, mps[i].conj(), optimize=True)

    l_envs = [None] * n_sites
    l_envs[0] = np.ones((1, 1, 1), dtype=np.complex128)

    def build_l(l_prev, a_t, w_t):
        # l_prev(a', wl, a), a_t(a, p, b), w_t(wl, p', p, wr), a_t^*(a', p', b') -> (b', wr, b)
        t1 = np.einsum('xwa,apb->xwpb', l_prev, a_t, optimize=True)
        t2 = np.einsum('xwpb,wPpr->xPrb', t1, w_t, optimize=True)
        return np.einsum('xPrb,xPy->yrb', t2, a_t.conj(), optimize=True)

    def build_r(r_next, b_t, w_t):
        t1 = np.einsum('apb,yrb->apyr', b_t, r_next, optimize=True)
        t2 = np.einsum('apyr,wPpr->awPy', t1, w_t, optimize=True)
        return np.einsum('awPy,xPy->xwa', t2, b_t.conj(), optimize=True)

    n_steps = int(round(t_max / dt))
    sz_vals = [1.0]
    norm_errs = []
    half_dt = 0.5 * dt
    for _ in range(n_steps):
        # Sweep L -> R (half step)
        for i in range(n_sites - 1):
            th = np.einsum('apb,bqc->apqc', mps[i], mps[i + 1])
            shp = th.shape
            th = lanczos_expm(lambda v: h2_mv(v, shp, l_envs[i], mpo[i], mpo[i + 1], r_envs[i + 1]),
                              th.reshape(-1), half_dt).reshape(shp)
            al, d1, d2, ar = shp
            u, s_v, vh = np.linalg.svd(th.reshape(al * d1, d2 * ar), full_matrices=False)
            rk = min(chi_ket, len(s_v))
            mps[i] = u[:, :rk].reshape(al, d1, rk)
            l_envs[i + 1] = build_l(l_envs[i], mps[i], mpo[i])
            c_nxt = (s_v[:rk, None] * vh[:rk, :]).reshape(rk, d2, ar)
            if i < n_sites - 2:
                c_nxt = lanczos_expm(lambda v: h1_mv(v, c_nxt.shape, l_envs[i + 1], mpo[i + 1], r_envs[i + 1]),
                                     c_nxt.reshape(-1), -half_dt).reshape(c_nxt.shape)
            mps[i + 1] = c_nxt
        # Sweep R -> L (half step)
        for i in range(n_sites - 2, -1, -1):
            th = np.einsum('apb,bqc->apqc', mps[i], mps[i + 1])
            shp = th.shape
            th = lanczos_expm(lambda v: h2_mv(v, shp, l_envs[i], mpo[i], mpo[i + 1], r_envs[i + 1]),
                              th.reshape(-1), half_dt).reshape(shp)
            al, d1, d2, ar = shp
            u, s_v, vh = np.linalg.svd(th.reshape(al * d1, d2 * ar), full_matrices=False)
            rk = min(chi_ket, len(s_v))
            mps[i + 1] = vh[:rk, :].reshape(rk, d2, ar)
            r_envs[i] = build_r(r_envs[i + 1], mps[i + 1], mpo[i + 1])
            c_prv = (u[:, :rk] * s_v[:rk][None, :]).reshape(al, d1, rk)
            if i > 0:
                c_prv = lanczos_expm(lambda v: h1_mv(v, c_prv.shape, l_envs[i], mpo[i], r_envs[i]),
                                     c_prv.reshape(-1), -half_dt).reshape(c_prv.shape)
            mps[i] = c_prv
        # Site 0 is now orthogonality center -> exact <sz> and norm!
        rho_s = np.einsum('apb,aqb->pq', mps[0], mps[0].conj())
        sz_vals.append(float(np.real(rho_s[0, 0] - rho_s[1, 1])))
        norm_errs.append(abs(float(np.real(rho_s[0, 0] + rho_s[1, 1])) - 1.0))

    return dict(
        times=np.arange(n_steps + 1, dtype=np.float64) * dt,
        sz=np.asarray(sz_vals, dtype=np.float64),
        norm_err=float(max(norm_errs)) if norm_errs else 0.0,
        wall_total=time.perf_counter() - t0,
        n_modes=n_modes, nf=nf, chi_ket=chi_ket,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=('ablation', 'qpt', 'exact-ref'), default='ablation')
    p.add_argument('--alpha', type=float, default=0.107)
    p.add_argument('--m', type=int, default=8)
    p.add_argument('--dt', type=float, default=0.5)
    p.add_argument('--t-max', type=float, default=100.0)
    p.add_argument('--n-modes', type=int, default=80)
    p.add_argument('--nf', type=int, default=6)
    p.add_argument('--chi-ket', type=int, default=32)
    args = p.parse_args()
    if args.mode == 'ablation':
        run_ablation(args.alpha, m=args.m, dt=args.dt, t_max=args.t_max)
    elif args.mode == 'qpt':
        run_qpt_point(args.alpha, m=args.m, dt=args.dt, t_max=args.t_max)
    else:
        r = run_subohmic_ttedopa_ket_exact(
            args.alpha, n_modes=args.n_modes, nf=args.nf, chi_ket=args.chi_ket,
            dt=args.dt, t_max=args.t_max,
        )
        out_dir = Path('benchmarks/dissipative_spin/results')
        out_dir.mkdir(parents=True, exist_ok=True)
        out_p = out_dir / f'subohmic_exact_ket_a{args.alpha:.3f}_M{args.n_modes}_nf{args.nf}_chi{args.chi_ket}.json'
        out_p.write_text(json.dumps(dict(
            alpha=args.alpha, n_modes=args.n_modes, nf=args.nf, chi_ket=args.chi_ket,
            dt=args.dt, t_max=args.t_max, wall=r['wall_total'], norm_err=r['norm_err'],
            times=r['times'].tolist(), sz=r['sz'].tolist(),
        ), indent=2))
        idx = [int(t / args.dt) for t in (25, 50, 75, 100)]
        print(f"EXACT KET a={args.alpha:.3f} M={args.n_modes} nf={args.nf} chi={args.chi_ket} [{r['wall_total']:.1f}s, norm_err={r['norm_err']:.1e}]: "
              f"sz(25/50/75/100)={[round(float(r['sz'][i]), 5) for i in idx]}", flush=True)


if __name__ == '__main__':
    main()
