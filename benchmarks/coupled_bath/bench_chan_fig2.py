"""Fair 8-way benchmark on verbatim Huang-Park-Chan-Lin (arXiv:2506.10308, PRL 2026) Fig. 2.

Compares identical-C(t) strictly-CPTP m=4 coupled realizations across:
  - Raw dense SDP-like gauge + plain SVD (matching 2506.10308 Sec. S4 TD-DMRG)
  - Willems Y_max vs Y_min
  - Unitary gauges: Lanczos chain, Local-Dissipation, Natural-Orbital (diag P_mode),
    (H_S + H_SB)-Aware Natural-Orbital (diag P_mode^{(H_S)}), Balanced-U (P^{1/2} Q P^{1/2})
  - Plain SVD vs Full Balanced Truncation (P <-> Q observability bundle)
"""
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import expm

from tnbt import coupled_arm as ca, coupled_bath as cb

jax.config.update('jax_enable_x64', True)

HBAR_MEV_PS = 0.6582119514
MEV_TO_INVPS = 1.0 / HBAR_MEV_PS


def run_spin_boson_1site(
    omega, gamma, c_vec, nfs, cap, *,
    we=0.58, dt_ps=0.25, t_max_ps=40.0,
    use_bt=False, dual_cap=12, bundle_rank=16, max_lags=40,
    tdvp_cap=None, krylov_dim=10,
):
    """Exact 1-site spin-boson evolution in rotated basis (H_S = we/2 sx, S = sz, rho0 = |+><+|)."""
    dt = dt_ps * MEV_TO_INVPS
    n_steps = int(round(t_max_ps / dt_ps))
    h_s = 0.5 * we * np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    rho0 = 0.5 * np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.complex128)
    built = ca.build_coupled_mpos(omega, gamma, c_vec, nfs, eig_vals=(+1.0, -1.0))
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
        # Backward observability evolution of traceless target O = sigma_x (since n0 = (1 + <sigma_x>)/2)
        # and sigma_z (full 1-site 2-design basis!)
        obs_list = [
            np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
            np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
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
            for lag in range(max_lags):
                r_b, a_b, _ = ca.update_coupled_arm(
                    r_b, a_b, built['adj_mpos'], built['adj_t_vecs'], dt,
                    cap=dual_cap, tdvp_cap=dual_cap, krylov_dim=krylov_dim,
                )
                r_b = apply_u(r_b, u_h_adj)
                r_b = apply_u(r_b, u_h_adj)
                # Root Gram matrix G[i, j] = Re sum_{k,l} Z[k,l,i]^* Z[k,l,j]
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

    root = {
        (0, 0): jnp.asarray([[[rho0[0, 0].real]]]),
        (0, 3): jnp.asarray([[[rho0[1, 1].real]]]),
        (0, 1): jnp.asarray([[[rho0[0, 1]]]]),
        (0, 2): jnp.asarray([[[rho0[1, 0]]]]),
    }
    arm = tuple(v[None, :, None] for v in built['v_vac'])
    t_cap = cap if tdvp_cap is None else tdvp_cap
    n0_list = [1.0]
    tr_errs = []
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
        n0_list.append(0.5 * (r00 + r11) + r01.real)
        tr_errs.append(abs(r00 + r11 - 1.0))
    return dict(
        n0=np.asarray(n0_list),
        tr_err=max(tr_errs),
        wall_total=time.perf_counter() - t_s,
        wall_bt=t_bt,
        wall_fwd=time.perf_counter() - t_fwd,
        mpo_bonds=built['mpo_bonds'],
        dims=built['dims'],
    )


def estimate_step_flops(dims, mpo_bonds, cap, krylov_dim=10):
    """Exact analytical FLOPs per coupled-arm TDVP2 step (3 channels: 2 real + 1 complex = 4x real)."""
    m = len(dims)
    bonds = [1] + [min(cap, int(np.prod(dims[:j + 1])), int(np.prod(dims[j + 1:]))) for j in range(m - 1)] + [1]
    w_dims = [1] + list(mpo_bonds) + [1]
    flops = 0.0
    # 2 sweeps (LR + RL), each touches m-1 two-site Krylovs + m-2 one-site Krylovs + SVD
    for j in range(m - 1):
        al, d1, d2, ar = bonds[j], dims[j], dims[j + 1], bonds[j + 2]
        wl, wm, wr = w_dims[j], w_dims[j + 1], w_dims[j + 2]
        # 2-site matvec (4 contractions) x krylov_dim x 2 sweeps
        mv2 = (al * wl * al * d1 * d2 * ar
               + al * wl * d1 * d1 * wm * d2 * ar
               + al * d1 * wm * d2 * d2 * wr * ar
               + al * d1 * d2 * ar * wr * ar) * 2.0
        svd2 = 12.0 * max(al * d1, d2 * ar) * min(al * d1, d2 * ar) ** 2
        flops += 2.0 * (krylov_dim * mv2 + svd2)
    # Real ch0 + real ch3 + complex ch1 (4x real) = 6x single real branch
    return 6.0 * flops


def build_ttedopa_chain(ws, jw, n_modes):
    """Exact unitary orthogonal-polynomial T-TEDOPA chain (Gamma = 0) via Stieltjes Lanczos."""
    # Discretize measure dmu(w) = (jw / pi) dw on ws (positive frequencies, T=0):
    # C(t) = int (jw/pi) e^{-i w t} dw = c0^2 e_0^T exp(-i Omega t) e_0
    # Note: in Chan Fig 2, C(t) = int jw e^{-i w t} dw (jw ALREADY includes 1/pi!).
    dw = np.gradient(ws)
    weights = np.maximum(jw * dw, 0.0)
    c0_sq = float(np.sum(weights))
    # Modified Stieltjes / Lanczos recursion for monic orthogonal polynomials
    a_diag = np.zeros(n_modes, dtype=np.float64)
    b_off = np.zeros(max(n_modes - 1, 0), dtype=np.float64)
    p_prev = np.zeros_like(ws)
    p_cur = np.ones_like(ws) / np.sqrt(c0_sq)
    for k in range(n_modes):
        wp = ws * p_cur
        ak = float(np.sum(weights * p_cur * wp))
        a_diag[k] = ak
        if k < n_modes - 1:
            r = wp - ak * p_cur - (b_off[k - 1] * p_prev if k > 0 else 0.0)
            bk = float(np.sqrt(max(np.sum(weights * r * r), 0.0)))
            b_off[k] = bk
            p_prev = p_cur
            p_cur = r / max(bk, 1e-30)
    om = np.diag(a_diag) + np.diag(b_off, 1) + np.diag(b_off, -1)
    gm = np.zeros((n_modes, n_modes), dtype=np.float64)
    cv = np.zeros(n_modes, dtype=np.float64)
    cv[0] = np.sqrt(c0_sq)
    return om.astype(np.complex128), gm.astype(np.complex128), cv.astype(np.complex128)


def fit_uncoupled_dampf(ts, c_ex, ws_chk, sw_chk, m):
    """Best strictly-CPTP uncoupled (diagonal Omega, diagonal Gamma) Lorentzian fit of size m."""
    from scipy.optimize import nnls
    # Dense positive-frequency Lorentzian basis -> NNLS -> keep top m modes
    wg = np.concatenate([np.linspace(0.05, 1.5, 45), np.linspace(1.6, 5.0, 20)])
    gg = np.concatenate([np.full(45, 0.08), np.full(20, 0.4)])
    # Also add exact peak at wc=0.58 with multiple widths
    wg = np.concatenate([[0.58, 0.58, 0.58, 0.3, 0.85], wg])
    gg = np.concatenate([[0.05, 0.10, 0.20, 0.15, 0.25], gg])
    phi = np.exp((-0.5 * gg[None, :] - 1j * wg[None, :]) * ts[:, None])
    l_mat = (0.5 * gg[None, :]) / ((ws_chk[:, None] - wg[None, :]) ** 2 + (0.5 * gg[None, :]) ** 2) / np.pi
    c_sc = float(np.max(np.abs(c_ex)))
    s_sc = float(np.max(np.abs(sw_chk)))
    c2, _ = nnls(
        np.vstack([phi.real / c_sc, phi.imag / c_sc, 0.2 * l_mat / s_sc]),
        np.concatenate([c_ex.real / c_sc, c_ex.imag / c_sc, 0.2 * sw_chk / s_sc]),
    )
    top = np.argsort(c2)[::-1][:m]
    # Refit weights on selected m modes
    phi_m = phi[:, top]
    l_m = l_mat[:, top]
    c2_m, _ = nnls(
        np.vstack([phi_m.real / c_sc, phi_m.imag / c_sc, 0.2 * l_m / s_sc]),
        np.concatenate([c_ex.real / c_sc, c_ex.imag / c_sc, 0.2 * sw_chk / s_sc]),
    )
    om = np.diag(wg[top]).astype(np.complex128)
    gm = np.diag(gg[top]).astype(np.complex128)
    cv = np.sqrt(np.maximum(c2_m, 1e-16)).astype(np.complex128)
    return om, gm, cv


def main():
    wc, we, g, kap = 0.58, 0.58, 0.25, 0.1
    ws = np.linspace(0.0, 20.0, 40001)
    jw = (2.0 * g**2 * kap * wc * ws / np.pi) / ((wc**2 - ws**2)**2 + (kap * ws)**2)
    ts_ps = np.linspace(0.0, 40.0, 401)
    ts_mev = ts_ps * MEV_TO_INVPS
    c_ex = np.trapezoid(jw[:, None] * np.exp(-1j * ws[:, None] * ts_mev[None, :]), ws, axis=0)
    ws_chk = np.linspace(-3.0, 3.0, 601)
    sw_chk = np.where(ws_chk > 0.0, (2.0 * g**2 * kap * wc * ws_chk / np.pi) / ((wc**2 - ws_chk**2)**2 + (kap * ws_chk)**2), 0.0)

    fit4 = cb.fit_coupled_cptp(ts_mev, c_ex, 4, ws_spec=ws_chk, sw_target=sw_chk, spec_weight=0.05, rolloff=4, maxiter=800)
    kyp4 = cb.kyp_willems(-1j * fit4['omega'] - 0.5 * fit4['gamma'], fit4['c'], fit4['c'], eps=1e-10)
    om_min, gm_min, c_min, ell_min = kyp4['omega'], kyp4['gamma'], kyp4['c'], kyp4['ell']
    d4 = cb.bath_diagnostics(om_min, gm_min, c_min, ts_mev, c_ex, ws_chk, sw_chk)
    print(f"=== Verbatim arXiv:2506.10308 Fig. 2 (m=4 CPTP Y_min, rolloff=4) ===")
    print(f"  c_max={d4['c_max_err']:.2e}, c_rel={d4['c_rel_l2']:.2e}, n_tot={d4['n_tot']:.4f}, tr_P={d4['tr_P']:.4f}")
    print(f"  eig_P={np.round(d4['eig_P'], 5)}")

    # Unitary gauges on the IDENTICAL m=4 Y_min bath
    rng = np.random.default_rng(7)
    q_rand, _ = np.linalg.qr(rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4)))
    om_dense = 0.5 * (q_rand.conj().T @ om_min @ q_rand + (q_rand.conj().T @ om_min @ q_rand).conj().T)
    gm_dense = 0.5 * (q_rand.conj().T @ gm_min @ q_rand + (q_rand.conj().T @ gm_min @ q_rand).conj().T)
    c_dense = q_rand.conj().T @ c_min

    w_grid = np.linspace(-3.0, 3.0, 1201)
    w_hs = 0.05 + 1.0 / ((w_grid - we)**2 + 0.15**2) + 1.0 / ((w_grid + we)**2 + 0.15**2)
    om_nat, gm_nat, c_nat, _, _ = cb.unitary_gauge(om_min, gm_min, c_min, ell_min, gauge='natural')
    om_nhs, gm_nhs, c_nhs, _, _ = cb.unitary_gauge(om_min, gm_min, c_min, ell_min, gauge='natural_hs', ws=w_grid, weight_w=w_hs)
    om_lan, gm_lan, c_lan, _, _ = cb.unitary_gauge(om_min, gm_min, c_min, ell_min, gauge='lanczos')
    om_loc, gm_loc, c_loc, _, _ = cb.unitary_gauge(om_min, gm_min, c_min, ell_min, gauge='local_diss')
    om_bal, gm_bal, c_bal, _, _ = cb.unitary_gauge(om_min, gm_min, c_min, ell_min, gauge='balanced_u')
    om_ymx, gm_ymx, c_ymx, _, _ = cb.unitary_gauge(kyp4['omega_max'], kyp4['gamma_max'], kyp4['c_max'], kyp4['ell_max'], gauge='natural')

    # Paradigm baselines: Uncoupled DAMPF (m=4) & Unitary T-TEDOPA (M=20, cutoff [0, 3.0])
    om_dmp, gm_dmp, c_dmp = fit_uncoupled_dampf(ts_mev, c_ex, ws_chk, sw_chk, 4)
    d_dmp = cb.bath_diagnostics(om_dmp, gm_dmp, c_dmp, ts_mev, c_ex, ws_chk, sw_chk)
    print(f"  Uncoupled DAMPF (m=4): c_max={d_dmp['c_max_err']:.2e}, c_rel={d_dmp['c_rel_l2']:.2e}, sw_max_err={d_dmp['sw_max_err']:.2e}")
    ws_ted = np.linspace(0.0, 3.0, 12001)
    jw_ted = (2.0 * g**2 * kap * wc * ws_ted / np.pi) / ((wc**2 - ws_ted**2)**2 + (kap * ws_ted)**2)
    om_t20, gm_t20, c_t20 = build_ttedopa_chain(ws_ted, jw_ted, 20)
    d_t20 = cb.bath_diagnostics(om_t20, gm_t20 + 1e-12 * np.eye(20), c_t20, ts_mev, c_ex)
    print(f"  T-TEDOPA chain (M=20): c_max={d_t20['c_max_err']:.2e}, c_rel={d_t20['c_rel_l2']:.2e}")

    # Exact converged reference (Natural-Orbital [6,4,3,2] cap=24) + independent Lanczos cross-check
    ref = run_spin_boson_1site(om_nat, gm_nat, c_nat, [6, 4, 3, 2], cap=24, dt_ps=0.25)
    jax.clear_caches()
    chk = run_spin_boson_1site(om_lan, gm_lan, c_lan, [6, 4, 3, 3], cap=20, dt_ps=0.25)
    jax.clear_caches()
    print(f"Ref [6,4,3,2] cap=24 [{ref['wall_total']:.1f}s]: n0(10/20/30/40)={[round(float(ref['n0'][i]),4) for i in (40,80,120,160)]}, tr_err={ref['tr_err']:.2e}", flush=True)
    print(f"Cross-gauge exact check (Lanczos vs Natural): max|dn0| = {np.max(np.abs(chk['n0'] - ref['n0'])):.2e}", flush=True)

    # Also run T-TEDOPA M=20 exact (cap=8, nfs=[5,4,3,3]+[2]*16) & Uncoupled DAMPF m=4 (cap=8)
    r_dmp = run_spin_boson_1site(om_dmp, gm_dmp, c_dmp, [5, 4, 3, 3], cap=8, dt_ps=0.25)
    err_dmp = float(np.max(np.abs(r_dmp['n0'] - ref['n0'])))
    fl_dmp = estimate_step_flops(r_dmp['dims'], r_dmp['mpo_bonds'], 8)
    print(f"Uncoupled DAMPF m=4 (chi=8): max|dn0|={err_dmp:.2e}, tr={r_dmp['tr_err']:.1e}, MFLOPs/step={fl_dmp/1e6:.2f}", flush=True)
    jax.clear_caches()
    r_ted = run_spin_boson_1site(om_t20, gm_t20, c_t20, [5, 4, 3, 3] + [2] * 16, cap=8, dt_ps=0.25)
    err_ted = float(np.max(np.abs(r_ted['n0'] - ref['n0'])))
    fl_ted = estimate_step_flops(r_ted['dims'], r_ted['mpo_bonds'], 8)
    print(f"T-TEDOPA M=20 (chi=8):       max|dn0|={err_ted:.2e}, tr={r_ted['tr_err']:.1e}, MFLOPs/step={fl_ted/1e6:.2f}, wall={r_ted['wall_total']:.1f}s", flush=True)
    jax.clear_caches()

    configs = [
        ('Dense-SDP + SVD [4,4,4,4]',         om_dense, gm_dense, c_dense, [4, 4, 4, 4], False),
        ('Dense-SDP + SVD [5,5,5,5]',         om_dense, gm_dense, c_dense, [5, 5, 5, 5], False),
        ('Y_max Natural + SVD [6,3,2,2]',     om_ymx,   gm_ymx,   c_ymx,   [6, 3, 2, 2], False),
        ('Y_min Lanczos + SVD [6,4,3,2]',     om_lan,   gm_lan,   c_lan,   [6, 4, 3, 2], False),
        ('Y_min Local-Diss + SVD [6,4,3,2]',  om_loc,   gm_loc,   c_loc,   [6, 4, 3, 2], False),
        ('Y_min Natural + SVD [6,3,2,2]',     om_nat,   gm_nat,   c_nat,   [6, 3, 2, 2], False),
        ('Y_min Natural-HS + SVD [6,3,2,2]',  om_nhs,   gm_nhs,   c_nhs,   [6, 3, 2, 2], False),
        ('Y_min Balanced-U + SVD [6,3,2,2]',  om_bal,   gm_bal,   c_bal,   [6, 3, 2, 2], False),
        ('Y_min Natural + FULL BT [6,3,2,2]', om_nat,   gm_nat,   c_nat,   [6, 3, 2, 2], True),
        ('Y_min Lanczos + FULL BT [6,4,3,2]', om_lan,   gm_lan,   c_lan,   [6, 4, 3, 2], True),
    ]
    results = {
        '_meta': dict(
            ref_n0_10_20_30_40=[float(ref['n0'][i]) for i in (40, 80, 120, 160)],
            uncoupled_dampf_m4=dict(max_err=err_dmp, tr_err=r_dmp['tr_err'], mflops_step=fl_dmp / 1e6),
            ttedopa_m20=dict(max_err=err_ted, tr_err=r_ted['tr_err'], mflops_step=fl_ted / 1e6, wall=r_ted['wall_total']),
        )
    }
    print("\n=== FAIR 10-WAY BENCHMARK ON IDENTICAL m=4 BATH (max|n0(t) - n0_ref(t)| over 0..40 ps) ===")
    for label, om, gm, cv, nfs, use_bt in configs:
        row = {}
        parts = []
        for cap in (2, 3, 4, 6, 8):
            res = run_spin_boson_1site(om, gm, cv, nfs, cap=cap, dt_ps=0.25, use_bt=use_bt,
                                       dual_cap=10, bundle_rank=12, max_lags=30)
            err = float(np.max(np.abs(res['n0'] - ref['n0'])))
            fl = estimate_step_flops(res['dims'], res['mpo_bonds'], cap)
            row[str(cap)] = dict(
                max_err=err, tr_err=res['tr_err'], wall=res['wall_total'],
                wall_bt=res['wall_bt'], wall_fwd=res['wall_fwd'],
                mflops_step=fl / 1e6, mpo_bonds=list(res['mpo_bonds']), dims=list(res['dims']),
            )
            parts.append(f"chi={cap}: {err:.2e} ({fl/1e6:.1f}MF)")
            jax.clear_caches()
        results[label] = row
        print(f"  {label:35s} {str(list(res['mpo_bonds'])):10s}: " + " | ".join(parts), flush=True)
        jax.clear_caches()

    out_dir = Path('benchmarks/coupled_bath/results')
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'chan_fig2_fair_comparison.json').write_text(json.dumps(results, indent=2))
    print(f"\nSaved to {out_dir / 'chan_fig2_fair_comparison.json'}")


if __name__ == '__main__':
    main()
