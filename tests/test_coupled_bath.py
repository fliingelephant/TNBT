"""First-principles tests for optimal CPTP coupled baths, unified finite-T WH, and trace-exact TDVP2."""
import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import expm

from tnbt import comb, coupled_arm as ca, coupled_bath as cb, gaussian, manybody

jax.config.update('jax_enable_x64', True)


def test_cut_covector_rank_deficient_exact():
    """Householder-conjugated cut_covector is exact even at zero/deficient rank."""
    rng = np.random.default_rng(11)
    cases = [
        (jnp.zeros((3, 12)), jnp.zeros(12).at[0].set(1.0), None, 3),
        (jnp.zeros((4, 12)).at[0, 1].set(2.0), jnp.asarray(rng.standard_normal(12)),
         jnp.asarray(rng.standard_normal((5, 12))), 4),
        (jnp.zeros((4, 12), dtype=jnp.complex128).at[0, 2].set(1.5 + 0.7j),
         jnp.asarray(rng.standard_normal(12) + 1j * rng.standard_normal(12)),
         jnp.asarray(rng.standard_normal((5, 12)) + 1j * rng.standard_normal((5, 12))), 4),
    ]
    for mat, vec, wt, cap in cases:
        left, q = comb.cut_covector(mat, vec, cap=cap, weight=wt)
        assert float(jnp.linalg.norm(q @ q.conj().T - jnp.eye(q.shape[0]))) < 1e-13
        assert float(jnp.linalg.norm((left @ q) @ vec - mat @ vec)) < 1e-13
        assert float(jnp.linalg.norm((q.conj().T @ q) @ vec - vec)) < 1e-13


def test_kyp_willems_ordqz_singularity_free():
    """Van-Dooren balanced ordqz pencil solves KYP cleanly down to eps=1e-12."""
    ws = np.linspace(0.01, 2.0, 200)
    sw = 0.2 * np.sqrt(ws) * (ws < 1.0)
    b0 = cb.markov_lanczos_bath(ws, sw, 4)
    a = -1j * b0['omega'] - 0.5 * b0['gamma']
    kyp12 = cb.kyp_willems(a, b0['c'], b0['c'], eps=1e-12)
    assert kyp12['riccati_res'] < 1e-7
    # Exact KYP feedthrough gives ||c_r - c_l|| = sqrt(2*eps) * ||ell|| ~ O(sqrt(eps)),
    # while the exact KYP residual ||Y r - l - sqrt(2*eps) X^H ell^H|| is ~1e-13!
    assert kyp12['c_match_err'] < 1e-5
    vals_y, vecs_y = np.linalg.eigh(kyp12['y_min'])
    x_mat = (vecs_y * np.sqrt(np.maximum(vals_y, 0.0))[None, :]) @ vecs_y.conj().T
    kyp_c_res = np.linalg.norm(
        kyp12['y_min'] @ b0['c'] - b0['c'] - np.sqrt(2e-12) * (x_mat.conj().T @ kyp12['ell'].conj().T).reshape(-1)
    )
    assert kyp_c_res < 1e-12
    assert float(np.min(np.linalg.eigvalsh(kyp12['gamma']))) >= -1e-14
    assert float(np.min(np.linalg.eigvalsh(kyp12['y_max'] - kyp12['y_min']))) >= -1e-9
    kyp8 = cb.kyp_willems(a, b0['c'], b0['c'], eps=1e-8)
    assert kyp8['riccati_res'] < 1e-9
    assert kyp8['kyp_r12_res'] < 1e-12


def test_willems_blaschke_exact_zero_eps():
    """Exact eps=0 rank-1 Blaschke-Willems reflection preserves C(t), Yc=c, and O(1/w^4) to ~1e-15."""
    rng = np.random.default_rng(42)
    m = 6
    h0 = rng.standard_normal((m, m)) + 1j * rng.standard_normal((m, m))
    om = 0.5 * (h0 + h0.conj().T) + np.diag(np.linspace(0.5, 3.0, m))
    ell0 = (rng.standard_normal((1, m)) + 1j * rng.standard_normal((1, m))) * 0.6
    c0 = rng.standard_normal(m) + 1j * rng.standard_normal(m)
    ell0 = ell0 - (ell0 @ c0) / (c0.conj() @ c0) * c0.conj().reshape(1, m)
    gm = ell0.conj().T @ ell0
    res = cb.willems_blaschke(om, gm, c0, ell=ell0)
    assert res['riccati_res'] < 1e-13
    assert res['yc_res'] < 1e-13
    assert res['c_match_err'] < 1e-13
    assert abs(res['c'].conj() @ res['gamma'] @ res['c']) < 1e-14
    assert float(np.min(np.linalg.eigvalsh(np.eye(m) - res['y_min']))) >= -1e-12
    assert float(np.min(np.linalg.eigvalsh(res['y_max'] - np.eye(m)))) >= -1e-12
    ts = np.linspace(0.0, 20.0, 201)
    bcf0 = cb.bath_bcf(om, gm, c0, ts)
    bcf_min = cb.bath_bcf(res['omega'], res['gamma'], res['c'], ts)
    assert np.linalg.norm(bcf_min - bcf0) / np.linalg.norm(bcf0) < 1e-12
    assert cb.bath_diagnostics(res['omega'], res['gamma'], res['c'])['tr_P'] < cb.bath_diagnostics(om, gm, c0)['tr_P']


def test_unified_thermal_coupled_wh_exact():
    """Unified finite-T coupled WH MPO preserves trace & steady state to ~1e-15 and matches Fock."""
    rng = np.random.default_rng(7)
    h0 = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
    om = 0.5 * (h0 + h0.conj().T) + np.diag([1.0, 1.8])
    ln = 0.4 * (rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2)))
    lu = 0.12 * (rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2)))
    g_net = ln.conj().T @ ln + 0.5 * np.eye(2)
    g_up = lu.conj().T @ lu + 0.05 * np.eye(2)
    g_dn = g_net + g_up
    c_raw = np.array([0.25 + 0.1j, -0.15 + 0.1j])
    om_u, g_dn_u, g_up_u, c_u, n_bars, _ = cb.thermal_natural_gauge(om, g_dn, g_up, c_raw)

    b_wh = ca.build_coupled_mpos(
        om_u, g_dn_u, c_u, [6, 6], eig_vals=(0.0, 1.0), gamma_up=g_up_u, basis='wh', n_bars=n_bars,
    )
    b_fk = ca.build_coupled_mpos(
        om_u, g_dn_u, c_u, [10, 10], eig_vals=(0.0, 1.0), gamma_up=g_up_u, basis='fock',
    )
    # Exact trace annihilation and product-state steady state L_0 |e_0> == 0
    w0, w1 = np.asarray(b_wh['mpos'][0][0]), np.asarray(b_wh['mpos'][0][1])
    l0 = np.einsum('pqr,rst->psqt', w0[0], w1[:, :, :, 0]).reshape(28 * 28, 28 * 28)
    t_tot = np.kron(np.asarray(b_wh['t_vecs'][0]), np.asarray(b_wh['t_vecs'][1]))
    e0_tot = np.kron(np.asarray(b_wh['v_vac'][0]), np.asarray(b_wh['v_vac'][1]))
    assert float(np.linalg.norm(t_tot @ l0)) < 1e-13
    assert float(np.linalg.norm(l0 @ e0_tot)) < 1e-13

    # Evolve 1-site spin-boson and verify WH(D=6) matches Fock(nf=10)
    def run_1site(built, init_arm):
        dt = 0.15
        u_h = jnp.asarray(expm(-1j * np.array([[0.0, 0.5], [0.5, 0.0]]) * (0.5 * dt)))
        root = {
            (0, 0): jnp.asarray([[[1.0]]]), (0, 3): jnp.asarray([[[0.0]]]),
            (0, 1): jnp.asarray([[[0.0 + 0.0j]]]), (0, 2): jnp.asarray([[[0.0 + 0.0j]]]),
        }
        arm = init_arm
        szs, trs = [], []
        for _ in range(12):
            for _half in range(2):
                mat = jnp.stack([
                    jnp.stack([root[0, 0][0, :, 0], root[0, 1][0, :, 0]]),
                    jnp.stack([root[0, 2][0, :, 0], root[0, 3][0, :, 0]]),
                ])
                rot = jnp.einsum('ik,kla,jl->ija', u_h, mat, u_h.conj())
                root = {
                    (0, 0): rot[0, 0].real[None, :, None], (0, 3): rot[1, 1].real[None, :, None],
                    (0, 1): rot[0, 1][None, :, None], (0, 2): rot[1, 0][None, :, None],
                }
                if _half == 0:
                    root, arm, _ = ca.update_coupled_arm(
                        root, arm, built['mpos'], built['t_vecs'], dt, cap=12, tdvp_cap=12,
                    )
            r00, r11 = float(root[0, 0][0, 0, 0]), float(root[0, 3][0, 0, 0])
            szs.append(r00 - r11)
            trs.append(abs(r00 + r11 - 1.0))
        return np.array(szs), max(trs)

    fk_init = []
    for nb in n_bars:
        u_h = ca.fock_hermitian_basis(10)
        p_n = (nb / (nb + 1.0)) ** np.arange(10)
        p_n /= np.sum(p_n)
        fk_init.append(jnp.asarray((u_h.conj().T @ np.diag(p_n).reshape(-1)).real)[None, :, None])
    sz_wh, tr_wh = run_1site(b_wh, tuple(v[None, :, None] for v in b_wh['v_vac']))
    sz_fk, _ = run_1site(b_fk, tuple(fk_init))
    assert tr_wh < 1e-11
    assert float(np.max(np.abs(sz_wh - sz_fk))) < 1e-5


def test_manybody_ising_global_trace_exact():
    """Global backbone trace pinning keeps coupled-bath many-body Tr(rho) exact to ~1e-13."""
    om = np.array([[1.0, 0.3], [0.3, 1.5]], dtype=np.complex128)
    gm = np.array([[0.0, 0.0], [0.0, 0.8]], dtype=np.complex128)
    cv = np.array([0.4, 0.0], dtype=np.complex128)
    res = manybody.solve_dissipative_ising(
        4, 0.5, 1.0, 1.2, 0.2,
        coupled_bath=dict(omega=om, gamma=gm, c=cv, nfs=[3, 2]),
        arm_rank=4, back_rank=6, metric='plain', arm_krylov_dim=14,
    )
    assert res['info']['max_tr_err'] < 1e-12


def test_brownian_pair_gate_exact_and_contractive():
    """Paired 2D Bargmann-HEOM gate matches standard Bargmann, exact adjoint, exact trace, and O(1/w^4) contractivity."""
    w0, gam, g0, temp, dt = 1.0 / 3.0, 0.2, np.sqrt(1.0 / 3.0), 1.0, 0.1
    n_b = 1.0 / np.expm1(w0 / temp)
    width = np.sqrt(2.0 * n_b + 1.0)
    g_std = gaussian.mode_gates(jnp.asarray([[w0, gam, g0, width]]), dt / gaussian.CM_TO_RAD_FS, degree=6)[0]
    g_bp = gaussian.brownian_pair_gate(w0, gam, g0 ** 2 * (2.0 * n_b + 1.0), 0.0, g0 ** 2, 0.0, dt, degree=6)
    g_adj = gaussian.brownian_pair_gate(w0, gam, g0 ** 2 * (2.0 * n_b + 1.0), 0.0, g0 ** 2, 0.0, dt, degree=6, adjoint=True)
    assert float(jnp.max(jnp.abs(g_bp - g_std))) < 1e-14
    assert float(jnp.max(jnp.abs(g_adj - jnp.swapaxes(g_bp, -1, -2).conj()))) < 1e-14
    # Exact e_0 trace preservation on q=0,3
    for q in (0, 3):
        e0 = np.zeros(g_bp.shape[1]); e0[0] = 1.0
        assert float(np.linalg.norm(np.asarray(g_bp[q]).T @ e0 - e0)) < 1e-14
    # Exact O(1/w^4) underdamped AND overdamped Mitric Brownian pairs are strictly contractive even at D=4!
    g_mit = np.asarray(gaussian.brownian_pair_gate(0.28868, 1.0 / 3.0, 2.01852, 1.14405, 0.38490, 0.0, 0.1, degree=4))
    assert float(np.max(np.abs(np.linalg.eigvals(g_mit[1])))) < 0.995
    g_ov = np.asarray(gaussian.brownian_pair_gate(
        0.45826, 1.13333, 2.01889, 2.44986, 0.24246, 0.0, 0.1, degree=4, hyperbolic=True,
    ))
    g_ov_adj = np.asarray(gaussian.brownian_pair_gate(
        0.45826, 1.13333, 2.01889, 2.44986, 0.24246, 0.0, 0.1, degree=4, adjoint=True, hyperbolic=True,
    ))
    assert float(np.max(np.abs(np.linalg.eigvals(g_ov[1])))) < 0.99
    assert float(np.linalg.norm(g_ov[2] - g_ov[1].conj())) < 1e-13
    for q in range(4):
        assert float(np.linalg.norm(g_ov_adj[q] - g_ov[q].conj().T)) < 1e-13
