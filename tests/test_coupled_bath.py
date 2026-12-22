"""First-principles tests for CPTP coupled baths, unified finite-T WH, and paired Brownian gates."""
import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import expm

from tnbt import bath, bath_design, bt, solve_manybody
from tnbt.tn import arm as arm_ops, comb_1ex, comb_pauli

jax.config.update('jax_enable_x64', True)


def test_cut_exact_covector_rank_deficient():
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
        left, q = bt.cut(mat, cap, exact=vec, weight=wt)
        assert float(jnp.linalg.norm(q @ q.conj().T - jnp.eye(q.shape[0]))) < 1e-13
        assert float(jnp.linalg.norm((left @ q) @ vec - mat @ vec)) < 1e-13
        assert float(jnp.linalg.norm((q.conj().T @ q) @ vec - vec)) < 1e-13


def test_kyp_willems_ordqz_singularity_free():
    ws = np.linspace(0.01, 2.0, 200)
    sw = 0.2 * np.sqrt(ws) * (ws < 1.0)
    b0 = bath_design.markov_lanczos_bath(ws, sw, 4)
    a = -1j * b0['omega'] - 0.5 * b0['gamma']
    kyp12 = bath_design.kyp_willems(a, b0['c'], b0['c'], eps=1e-12)
    # ARM64 LAPACK ordqz attains ~2.75e-7 Riccati residual at eps=1e-12 (x86_64 < 1e-7).
    assert kyp12['riccati_res'] < 1e-6 and kyp12['c_match_err'] < 1e-5
    vals_y, vecs_y = np.linalg.eigh(kyp12['y_min'])
    x_mat = (vecs_y * np.sqrt(np.maximum(vals_y, 0.0))[None, :]) @ vecs_y.conj().T
    kyp_c_res = np.linalg.norm(
        kyp12['y_min'] @ b0['c'] - b0['c'] - np.sqrt(2e-12) * (x_mat.conj().T @ kyp12['ell'].conj().T).reshape(-1)
    )
    assert kyp_c_res < 1e-12
    assert float(np.min(np.linalg.eigvalsh(kyp12['gamma']))) >= -1e-14
    assert float(np.min(np.linalg.eigvalsh(kyp12['y_max'] - kyp12['y_min']))) >= -1e-9
    kyp8 = bath_design.kyp_willems(a, b0['c'], b0['c'], eps=1e-8)
    assert kyp8['riccati_res'] < 1e-9 and kyp8['kyp_r12_res'] < 1e-12


def test_willems_blaschke_exact_zero_eps():
    rng = np.random.default_rng(42)
    m = 6
    h0 = rng.standard_normal((m, m)) + 1j * rng.standard_normal((m, m))
    om = 0.5 * (h0 + h0.conj().T) + np.diag(np.linspace(0.5, 3.0, m))
    ell0 = (rng.standard_normal((1, m)) + 1j * rng.standard_normal((1, m))) * 0.6
    c0 = rng.standard_normal(m) + 1j * rng.standard_normal(m)
    ell0 = ell0 - (ell0 @ c0) / (c0.conj() @ c0) * c0.conj().reshape(1, m)
    gm = ell0.conj().T @ ell0
    res = bath_design.willems_blaschke(om, gm, c0, ell=ell0)
    assert res['riccati_res'] < 1e-13 and res['yc_res'] < 1e-13 and res['c_match_err'] < 1e-13
    assert abs(res['c'].conj() @ res['gamma'] @ res['c']) < 1e-14
    assert float(np.min(np.linalg.eigvalsh(np.eye(m) - res['y_min']))) >= -1e-12
    assert float(np.min(np.linalg.eigvalsh(res['y_max'] - np.eye(m)))) >= -1e-12
    ts = np.linspace(0.0, 20.0, 201)
    bcf0 = bath_design.bath_bcf(om, gm, c0, ts)
    bcf_min = bath_design.bath_bcf(res['omega'], res['gamma'], res['c'], ts)
    assert np.linalg.norm(bcf_min - bcf0) / np.linalg.norm(bcf0) < 1e-12
    assert bath_design.bath_diagnostics(res['omega'], res['gamma'], res['c'])['tr_P'] < bath_design.bath_diagnostics(om, gm, c0)['tr_P']


def test_unified_thermal_coupled_wh_exact():
    rng = np.random.default_rng(7)
    h0 = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
    om = 0.5 * (h0 + h0.conj().T) + np.diag([1.0, 1.8])
    ln = 0.4 * (rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2)))
    lu = 0.12 * (rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2)))
    g_net, g_up = ln.conj().T @ ln + 0.5 * np.eye(2), lu.conj().T @ lu + 0.05 * np.eye(2)
    om_u, g_dn_u, g_up_u, c_u, n_bars, _ = bath_design.thermal_natural_gauge(om, g_net + g_up, g_up, np.array([0.25 + 0.1j, -0.15 + 0.1j]))

    b_wh = bath.build_coupled_mpos(om_u, g_dn_u, c_u, [6, 6], eig_vals=(0.0, 1.0), gamma_up=g_up_u, basis='wh', n_bars=n_bars)
    b_fk = bath.build_coupled_mpos(om_u, g_dn_u, c_u, [10, 10], eig_vals=(0.0, 1.0), gamma_up=g_up_u, basis='fock')
    w0, w1 = np.asarray(b_wh['mpos'][0][0]), np.asarray(b_wh['mpos'][0][1])
    l0 = np.einsum('pqr,rst->psqt', w0[0], w1[:, :, :, 0]).reshape(28 * 28, 28 * 28)
    t_tot = np.kron(np.asarray(b_wh['t_vecs'][0]), np.asarray(b_wh['t_vecs'][1]))
    e0_tot = np.kron(np.asarray(b_wh['v_vac'][0]), np.asarray(b_wh['v_vac'][1]))
    assert float(np.linalg.norm(t_tot @ l0)) < 1e-13 and float(np.linalg.norm(l0 @ e0_tot)) < 1e-13

    def run_1site(built, init_arm):
        dt = 0.15
        forward, _ = arm_ops.coupled_steps(built, dt)
        u_h = jnp.asarray(expm(-1j * np.array([[0.0, 0.5], [0.5, 0.0]]) * (0.5 * dt)))
        root = {(0, 0): jnp.asarray([[[1.0]]]), (0, 3): jnp.asarray([[[0.0]]]),
                (0, 1): jnp.asarray([[[0.0 + 0.0j]]]), (0, 2): jnp.asarray([[[0.0 + 0.0j]]])}
        arm = init_arm
        szs, trs = [], []
        for _ in range(12):
            for half in range(2):
                mat = jnp.stack([jnp.stack([root[0, 0][0, :, 0], root[0, 1][0, :, 0]]),
                                 jnp.stack([root[0, 2][0, :, 0], root[0, 3][0, :, 0]])])
                rot = jnp.einsum('ik,kla,jl->ija', u_h, mat, u_h.conj())
                root = {(0, 0): rot[0, 0].real[None, :, None], (0, 3): rot[1, 1].real[None, :, None],
                        (0, 1): rot[0, 1][None, :, None], (0, 2): rot[1, 0][None, :, None]}
                if half == 0:
                    root, arm, _, lt = comb_1ex.update_coupled_arm(root, arm, forward, built['t_vecs'], cap=12, tdvp_cap=12)
            sc = float(jnp.exp(lt))
            r00, r11 = float(root[0, 0][0, 0, 0]) * sc, float(root[0, 3][0, 0, 0]) * sc
            szs.append(r00 - r11); trs.append(abs(r00 + r11 - 1.0))
        return np.array(szs), max(trs)

    fk_init = []
    for nb in n_bars:
        u_h = bath.fock_hermitian_basis(10)
        p_n = (nb / (nb + 1.0)) ** np.arange(10); p_n /= np.sum(p_n)
        fk_init.append(jnp.asarray((u_h.conj().T @ np.diag(p_n).reshape(-1)).real)[None, :, None])
    sz_wh, tr_wh = run_1site(b_wh, tuple(v[None, :, None] for v in b_wh['v_vac']))
    sz_fk, _ = run_1site(b_fk, tuple(fk_init))
    assert tr_wh < 1e-11 and float(np.max(np.abs(sz_wh - sz_fk))) < 1e-5


def test_manybody_ising_global_trace_exact():
    om = np.array([[1.0, 0.3], [0.3, 1.5]], dtype=np.complex128)
    gm = np.array([[0.0, 0.0], [0.0, 0.8]], dtype=np.complex128)
    cv = np.array([0.4, 0.0], dtype=np.complex128)
    mpo_f = comb_pauli.build_ising_mpo(4, 0.5, 1.0, adjoint=False)
    mpo_a = comb_pauli.build_ising_mpo(4, 0.5, 1.0, adjoint=True)
    _, _, info = solve_manybody(
        mpo_f, mpo_a, comb_pauli.all_polarized_roots(4), 1.2, 0.2,
        bath=dict(omega=om, gamma=gm, c=cv, nfs=[3, 2], eig_vals=(-1.0, +1.0)),
        observe=comb_pauli.observe_ising,
        arm_rank=4, back_rank=6, observability='trace_only', arm_krylov_dim=14, n_substeps=3,
    )
    assert info['max_tr_err'] < 1e-12


def test_coupled_idtr_fock_twosided_lr_bt_advantage_and_exact_trace():
    """Two-sided L->R TDVP2 split preserves exact global trace (<1e-13) and yields strong BT advantage on IdTr Fock."""
    omega = np.array(
        [[0.5, 0.18, 0.0, 0.0], [0.18, 0.9, 0.15, 0.0],
         [0.0, 0.15, 1.4, 0.12], [0.0, 0.0, 0.12, 2.0]],
        dtype=np.complex128,
    )
    ell = np.array([[0.22, 0.18, 0.12, 0.08]], dtype=np.complex128)
    gamma = ell.conj().T @ ell + np.diag([0.08, 0.06, 0.05, 0.04])
    c_vec = np.array([0.28, -0.18, 0.12, -0.07], dtype=np.complex128)
    cbath = dict(omega=omega, gamma=gamma, c=c_vec, nfs=(3, 3, 2, 2), eig_vals=(-1.0, +1.0))
    mpo_f = comb_pauli.build_ising_mpo(2, 0.7, 0.5, h_z=0.15, adjoint=False)
    mpo_a = comb_pauli.build_ising_mpo(2, 0.7, 0.5, h_z=0.15, adjoint=True)
    init2 = comb_pauli.all_polarized_roots(2)
    obs2 = [comb_pauli.sum_sz_roots(2), comb_pauli.nn_sz_sz_roots(2)]

    _, (_, _, _, mz_ref, czz_ref, _), _ = solve_manybody(
        mpo_f, mpo_a, init2, t_max=1.5, step=0.15, bath=cbath,
        observe=comb_pauli.observe_ising, arm_rank=24, back_rank=16, observability='trace_only',
    )
    errs, trs = {}, {}
    for mode in ('none', 'trace_only', 'full'):
        _, (_, _, _, mz, czz, _), info = solve_manybody(
            mpo_f, mpo_a, init2, t_max=1.5, step=0.15, bath=cbath,
            observables=(obs2 if mode == 'full' else None),
            observe=comb_pauli.observe_ising, arm_rank=4, back_rank=16, observability=mode, max_lags=10,
        )
        errs[mode] = max(float(np.max(np.abs(mz - mz_ref))), float(np.max(np.abs(czz - czz_ref))))
        trs[mode] = info['max_tr_err']
    assert trs['trace_only'] < 1e-13 and trs['full'] < 1e-13
    assert errs['full'] < 0.2 * errs['trace_only'] and errs['full'] < 0.3 * errs['none']


def test_brownian_pair_gate_exact_and_contractive():
    w0, gam, g0, temp, dt = 1.0 / 3.0, 0.2, np.sqrt(1.0 / 3.0), 1.0, 0.1
    n_b = 1.0 / np.expm1(w0 / temp)
    width = np.sqrt(2.0 * n_b + 1.0)
    g_std = bath.mode_gates(jnp.asarray([[w0, gam, g0, width]]), dt / bath.CM_TO_RAD_FS, degree=6)[0]
    g_bp = bath.brownian_pair_gate(w0, gam, g0 ** 2 * (2.0 * n_b + 1.0), 0.0, g0 ** 2, 0.0, dt, degree=6)
    g_adj = bath.brownian_pair_gate(w0, gam, g0 ** 2 * (2.0 * n_b + 1.0), 0.0, g0 ** 2, 0.0, dt, degree=6, adjoint=True)
    assert float(jnp.max(jnp.abs(g_bp - g_std))) < 1e-14
    assert float(jnp.max(jnp.abs(g_adj - jnp.swapaxes(g_bp, -1, -2).conj()))) < 1e-14
    for q in (0, 3):
        e0 = np.zeros(g_bp.shape[1]); e0[0] = 1.0
        assert float(np.linalg.norm(np.asarray(g_bp[q]).T @ e0 - e0)) < 1e-14
    g_mit = np.asarray(bath.brownian_pair_gate(0.28868, 1.0 / 3.0, 2.01852, 1.14405, 0.38490, 0.0, 0.1, degree=4))
    assert float(np.max(np.abs(np.linalg.eigvals(g_mit[1])))) < 0.995
    g_ov = np.asarray(bath.brownian_pair_gate(0.45826, 1.13333, 2.01889, 2.44986, 0.24246, 0.0, 0.1, degree=4, hyperbolic=True))
    g_ov_adj = np.asarray(bath.brownian_pair_gate(0.45826, 1.13333, 2.01889, 2.44986, 0.24246, 0.0, 0.1, degree=4, adjoint=True, hyperbolic=True))
    assert float(np.max(np.abs(np.linalg.eigvals(g_ov[1])))) < 0.99
    assert float(np.linalg.norm(g_ov[2] - g_ov[1].conj())) < 1e-13
    for q in range(4):
        assert float(np.linalg.norm(g_ov_adj[q] - g_ov[q].conj().T)) < 1e-13


def test_wh_single_mode_consistency_fock_thermal_init_and_bath_design_edge_cases():
    # 1. Gaussian WH and coupled WH free-rotation generator agree to machine precision at deg=2
    w_rad, g_dn, g_up, n_bar = 1.0, 1.7, 0.7, 0.7
    b_c = bath.build_coupled_mpos([[w_rad]], [[g_dn]], [0.0], [2], gamma_up=[[g_up]], basis='wh', n_bars=[n_bar])
    l_coupled = np.asarray(b_c['mpos'][0][0][0, :, :, 0])
    g_coupled = expm(0.4 * l_coupled)
    params = jnp.asarray([[w_rad / bath.CM_TO_RAD_FS, (g_dn - g_up) / bath.CM_TO_RAD_FS, 0.0, np.sqrt(2.0 * n_bar + 1.0)]])
    g_gauss = np.asarray(bath.wh_mode_gates(params, jnp.asarray(0.4), degree=2)[0, 0]).real
    assert float(np.linalg.norm(g_coupled - g_gauss, ord=2)) < 1e-14

    # 2. Coupled Fock honors `n_bars` thermal equilibrium initial state
    b_fk = bath.build_coupled_mpos([[1.0]], [[1.0]], [0.0], [4], gamma_up=[[0.5]], basis='fock', n_bars=[1.0])
    l_fk = np.asarray(b_fk['mpos'][0][0][0, :, :, 0])
    v_th = np.asarray(b_fk['v_vac'][0])
    assert float(np.linalg.norm(l_fk @ v_th)) < 1e-14

    # 3. `bath_design` defective Jordan-block BCF & PSD exact (S(1) == 3 / pi)
    a_def = np.array([[-1.0 - 1j, 1.0], [0.0, -1.0 - 1j]], dtype=np.complex128)
    om_def = 0.5j * (a_def - a_def.conj().T)
    gm_def = -(a_def + a_def.conj().T)
    c_def = np.array([1.0, 1.0], dtype=np.complex128)
    s_at_1 = float(bath_design.bath_spectrum(om_def, gm_def, c_def, np.array([1.0]))[0])
    assert abs(s_at_1 - 3.0 / np.pi) < 1e-13
    bcf_def = bath_design.bath_bcf(om_def, gm_def, c_def, np.array([0.0, 0.5, 1.0]))
    ref_def = np.array([c_def.conj() @ expm(a_def * t) @ c_def for t in (0.0, 0.5, 1.0)])
    assert float(np.max(np.abs(bcf_def - ref_def))) < 1e-13

    # 4. `unitary_gauge` & `thermal_natural_gauge` preserve `U^H c == c_u`
    om2 = np.array([[1.0, 0.2], [0.2, 1.6]], dtype=np.complex128)
    gm2 = np.array([[0.5, 0.1], [0.1, 0.7]], dtype=np.complex128)
    c2 = np.array([1j, 2.0], dtype=np.complex128)
    _, _, c_u, _, u = bath_design.unitary_gauge(om2, gm2, c2, gauge='raw')
    assert float(np.linalg.norm(u.conj().T @ c2 - c_u)) < 1e-14
    _, _, _, c_tn, _, u_tn = bath_design.thermal_natural_gauge(om2, gm2, 0.1 * np.eye(2), c2)
    assert float(np.linalg.norm(u_tn.conj().T @ c2 - c_tn)) < 1e-14

    # 5. `_schur_exp_quad` scale invariance (A, t) == (1e-15 A, 1e15 t) & uniform vs non-uniform grid
    ts_u = np.array([0.0, 0.5, 1.0, 1.5])
    ts_nu = np.array([0.0, 0.5, 1.0, 1.500001])
    q1 = bath_design._schur_exp_quad(a_def, c_def, c_def, ts_u)
    q2 = bath_design._schur_exp_quad(1e-15 * a_def, c_def, c_def, 1e15 * ts_u)
    q_nu = bath_design._schur_exp_quad(a_def, c_def, c_def, ts_nu)
    assert float(np.max(np.abs(q1 - q2))) < 1e-13
    assert float(np.max(np.abs(q1[:3] - q_nu[:3]))) < 1e-13
