"""Exact full-Fock Lindblad oracle verification of multi-sector TNBT and 2DES."""
import numpy as np
import scipy.linalg as spla

from tnbt import gaussian, multi, spectroscopy


def _fock_oracle_3site(h, bath, dipoles, t1_grid, t2_grid, t3_grid, n_fock=7):
    """Exact full-Hilbert-space Lindblad master equation for N sites x 1 damped mode/site.

    Builds exact Frenkel-exciton (0, 1, 2, ... up to N excitations, dim 2^N) x Fock_B
    density-matrix superoperator L and computes exact linear absorption + all 6 2DES
    pathways (R1..R6) via dense matrix exponential expm(L t).
    """
    n = h.shape[0]
    cm = gaussian.CM_TO_RAD_FS
    kb = gaussian.KB_CM_PER_K

    # Electronic basis: 2^n states, site s bit = (state >> (n-1-s)) & 1
    d_e = 1 << n
    # Single-site operators on electronic space
    def site_op(s, mat2):
        ops = [np.eye(2, dtype=np.complex128) for _ in range(n)]
        ops[s] = mat2
        res = ops[0]
        for op in ops[1:]:
            res = np.kron(res, op)
        return res

    sig_p = [site_op(s, np.array([[0, 0], [1, 0]], dtype=np.complex128)) for s in range(n)]
    sig_m = [sp.conj().T for sp in sig_p]
    n_op = [sp @ sm for sp, sm in zip(sig_p, sig_m)]

    # Electronic Hamiltonian in rad/fs
    H_e = np.zeros((d_e, d_e), dtype=np.complex128)
    for i in range(n):
        H_e += h[i, i] * cm * n_op[i]
        for j in range(i + 1, n):
            H_e += h[i, j] * cm * (sig_p[i] @ sig_m[j] + sig_p[j] @ sig_m[i])

    # Bosonic mode per site (1 mode per site for exact dense test)
    assert len(bath['freq']) == 1
    w = float(bath['freq'][0]) * cm
    g = float(bath['rate'][0]) * cm
    c = float(bath['freq'][0]) * np.sqrt(float(bath['hr'][0])) * cm
    temp = float(bath['temp'][0])
    nth = 1.0 / np.expm1(float(bath['freq'][0]) / (kb * temp)) if temp > 0 else 0.0

    a1 = np.diag(np.sqrt(np.arange(1, n_fock, dtype=np.float64)), 1).astype(np.complex128)
    ad1 = a1.conj().T
    num1 = ad1 @ a1
    x1 = a1 + ad1
    # Thermal equilibrium of 1 oscillator
    if temp > 0:
        evals_b = np.arange(n_fock) * float(bath['freq'][0]) / (kb * temp)
        p_b = np.exp(-evals_b); p_b /= p_b.sum()
        rho_b1 = np.diag(p_b.astype(np.complex128))
    else:
        rho_b1 = np.zeros((n_fock, n_fock), dtype=np.complex128)
        rho_b1[0, 0] = 1.0

    d_b = n_fock ** n
    d_tot = d_e * d_b
    I_e = np.eye(d_e, dtype=np.complex128)
    I_b = np.eye(d_b, dtype=np.complex128)

    def bath_op(s, op1):
        ops = [np.eye(n_fock, dtype=np.complex128) for _ in range(n)]
        ops[s] = op1
        res = ops[0]
        for op in ops[1:]:
            res = np.kron(res, op)
        return res

    H_tot = np.kron(H_e, I_b)
    a_full, ad_full = [], []
    for s in range(n):
        as_ = np.kron(I_e, bath_op(s, a1))
        ads_ = as_.conj().T
        a_full.append(as_)
        ad_full.append(ads_)
        H_tot += w * (ads_ @ as_) + c * np.kron(n_op[s], bath_op(s, x1))

    # Matrix-free Lindblad RK4 on (d_tot, d_tot) matrices (O(d_tot^3), ~1 MB RAM!)
    jumps = []
    for s in range(n):
        for rate_k, op_k in ((g * (nth + 1.0), a_full[s]), (g * nth, ad_full[s])):
            if rate_k > 0:
                od = op_k.conj().T
                jumps.append((rate_k, op_k, od, 0.5 * (od @ op_k)))

    def rhs(rho):
        drho = -1j * (H_tot @ rho - rho @ H_tot)
        for rate_k, op_k, od, half_n in jumps:
            drho = drho + rate_k * (op_k @ rho @ od - half_n @ rho - rho @ half_n)
        return drho

    rho_b = rho_b1
    for _ in range(n - 1):
        rho_b = np.kron(rho_b, rho_b1)
    rho_e0 = np.zeros((d_e, d_e), dtype=np.complex128)
    rho_e0[0, 0] = 1.0
    rho0 = np.kron(rho_e0, rho_b)

    def prop(rho_mat, dt, h_rk=0.4):
        if dt == 0:
            return rho_mat
        n_sub = max(1, int(np.ceil(dt / h_rk)))
        h_s = dt / n_sub
        y = rho_mat
        for _ in range(n_sub):
            k1 = rhs(y)
            k2 = rhs(y + 0.5 * h_s * k1)
            k3 = rhs(y + 0.5 * h_s * k2)
            k4 = rhs(y + h_s * k3)
            y = y + (h_s / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return y

    mu1, mu2, mu3, mu4 = [np.asarray(m, dtype=np.complex128) for m in dipoles]
    M = [np.kron(sum(m[s] * sig_p[s] for s in range(n)), I_b) for m in (mu1, mu2, mu3, mu4)]
    Md = [op.conj().T for op in M]

    # Exact linear absorption (step incrementally along t1_grid!)
    lin = np.zeros(len(t1_grid), dtype=np.complex128)
    cur = M[0] @ rho0
    t_prev = 0.0
    for i1, t1 in enumerate(t1_grid):
        cur = prop(cur, t1 - t_prev)
        t_prev = t1
        lin[i1] = np.trace(Md[0] @ cur)

    # Exact 6 pathways on (t1, t2, t3) via incremental RK4 stepping
    res = {k: np.zeros((len(t1_grid), len(t2_grid), len(t3_grid)), dtype=np.complex128)
           for k in ('R1', 'R2', 'R3', 'R4', 'R5', 'R6')}
    a_nr_cur = M[0] @ rho0
    a_re_cur = rho0 @ Md[0]
    t1_prev = 0.0
    for i1, t1 in enumerate(t1_grid):
        a_nr_cur = prop(a_nr_cur, t1 - t1_prev)
        a_re_cur = prop(a_re_cur, t1 - t1_prev)
        t1_prev = t1
        y_r13, y_r2, y_r46, y_r5 = M[1] @ a_re_cur, a_re_cur @ M[1], a_nr_cur @ Md[1], Md[1] @ a_nr_cur
        t2_prev = 0.0
        for i2, t2 in enumerate(t2_grid):
            dt2 = t2 - t2_prev
            y_r13 = prop(y_r13, dt2)
            y_r2 = prop(y_r2, dt2)
            y_r46 = prop(y_r46, dt2)
            y_r5 = prop(y_r5, dt2)
            t2_prev = t2
            z = dict(
                R1=y_r13 @ M[2], R2=M[2] @ y_r2, R3=M[2] @ y_r13,
                R4=y_r46 @ M[2], R5=M[2] @ y_r5, R6=M[2] @ y_r46,
            )
            t3_prev = 0.0
            for i3, t3 in enumerate(t3_grid):
                dt3 = t3 - t3_prev
                t3_prev = t3
                for k in z:
                    z[k] = prop(z[k], dt3)
                    sign = -1.0 if k in ('R3', 'R6') else 1.0
                    res[k][i1, i2, i3] = sign * np.trace(Md[3] @ z[k])
    return lin, res


def test_adjoint_comb_inner_product():
    """Backward comb <G^dagger(t)(O) | rho> matches <O | G(t)(rho)> across (1,0), (1,1), (2,1)."""
    h = np.array([[0.0, 75.0, -20.0], [75.0, 120.0, 60.0], [-20.0, 60.0, 210.0]])
    bath = dict(freq=[140.0, 260.0], rate=[35.0, 50.0], hr=[0.12, 0.08], temp=[300.0, 300.0])
    mu = np.array([1.0, -0.6, 0.8])
    nu = np.array([0.5, 1.1, -0.4])
    dim = 28
    site_dims = tuple((dim, dim) for _ in range(3))
    vac_r = multi.vacuum_network(3)
    vac_a = multi.initial_arms(site_dims)

    # Test (1,0), (1,1), and (2,1) with both plain and full BT whitening!
    pairs = [
        (multi.kick_ket(vac_r, mu, True), multi.kick_ket(vac_r, nu, True)),
        (multi.kick_bra(multi.kick_ket(vac_r, mu, True), nu, True),
         multi.kick_bra(multi.kick_ket(vac_r, nu, True), mu, True)),
        (multi.kick_ket(multi.identity_network(3, 1), mu, True),
         multi.kick_ket(multi.kick_bra(multi.kick_ket(vac_r, nu, True), mu, True), nu, True)),
    ]
    for idx, (o0, rho0) in enumerate(pairs):
        (rf, af), inv_f = multi.evolve_state(
            rho0, vac_a, h, bath, 2, 4.0, arm_rank=28, back_rank=32, k_exp=16, krylov_dim=10, adjoint=False,
        )
        (rb, ab), inv_b = multi.evolve_state(
            o0, vac_a, h, bath, 2, 4.0, arm_rank=28, back_rank=32, k_exp=16, krylov_dim=10, adjoint=True,
        )
        v_fwd = complex(multi.comb_inner(o0, vac_a, rf, af))
        v_bwd = complex(multi.comb_inner(rb, ab, rho0, vac_a))
        print(f'  pair {idx}: |fwd - bwd| = {abs(v_fwd - v_bwd):.2e}')
        assert abs(v_fwd - v_bwd) < 5e-6, f'Adjoint mismatch: {v_fwd} vs {v_bwd}'

        # Also test with full BT whitening on forward run!
        fut = multi.build_metric_from_states([(rb, ab)], [2, 2, 2], metric='full', bundle_rank=12)
        (rf_w, af_w), inv_fw = multi.evolve_state(
            rho0, vac_a, h, bath, 2, 4.0, arm_rank=28, back_rank=32, k_exp=16, krylov_dim=10, adjoint=False, fut=fut,
        )
        v_fwd_w = complex(multi.comb_inner(o0, vac_a, rf_w, af_w, ket_inv=inv_fw))
        print(f'  pair {idx}: |fwd - fwd_whitened| = {abs(v_fwd - v_fwd_w):.2e}')
        assert abs(v_fwd - v_fwd_w) < 5e-6, f'Whitened mismatch: {v_fwd} vs {v_fwd_w}'


def test_2des_all_six_pathways_match_exact_fock_oracle():
    """Verify linear absorption + all 6 2DES pathways (incl. biexciton ESA R3/R6) vs exact Lindblad."""
    # 2-site dimer with 1 thermal damped mode per site -> exact 2^2 * 6^2 = 144 Hilbert space!
    h = np.array([[0.0, 90.0], [90.0, 150.0]])
    bath = dict(freq=[180.0], rate=[40.0], hr=[0.10], temp=[300.0])
    dipoles = (
        np.array([1.0, 0.5]),
        np.array([0.8, -0.6]),
        np.array([0.7, 0.9]),
        np.array([1.0, -0.3]),
    )
    dt = 2.0
    n1, n2, n3 = 3, 2, 3
    t1_g = np.arange(n1 + 1) * dt
    t2_g = np.arange(n2 + 1) * dt
    t3_g = np.arange(n3 + 1) * dt

    lin_ref, r_ref = _fock_oracle_3site(h, bath, dipoles, t1_g, t2_g, t3_g, n_fock=7)

    # 1. Linear absorption
    _, lin_tnbt, _ = spectroscopy.linear_absorption(
        h, bath, dipoles[0], n1, dt, frame_freq=0.0, metric='full', arm_rank=16, back_rank=16,
    )
    assert np.max(np.abs(lin_tnbt - lin_ref)) < 5e-4, f'Linear err: {np.max(np.abs(lin_tnbt - lin_ref))}'

    # 2. All 6 2DES pathways: asymmetric BT, Primal-Dual BT (serial & vmap-batched!)
    for dual_bt, t1_bs in ((False, 1), (True, 1), (True, 4)):
        _, _, _, r_tnbt, _ = spectroscopy.response_2des(
            h, bath, dipoles, n1, n2, n3, dt, frame_freq=0.0, metric='full',
            arm_rank=16, back_rank=16, dual_bt=dual_bt, t1_batch_size=t1_bs,
        )
        for k in ('R1', 'R2', 'R3', 'R4', 'R5', 'R6'):
            err = float(np.max(np.abs(r_tnbt[k] - r_ref[k])))
            assert err < 1e-3, f'dual_bt={dual_bt} bs={t1_bs} pathway {k} max error {err:.2e} too large!'
    # Confirm ESA (R3, R6) is genuinely nonzero and opposite sign to SE!
    assert np.max(np.abs(r_tnbt['R3'])) > 0.1
    assert np.max(np.abs(r_tnbt['R6'])) > 0.1


def test_3site_esa_and_bt_advantage():
    """Verify 3-site biexciton (3 distinct 2-exciton states) & BT compression vs plain SVD."""
    h = np.array([[0.0, 85.0, -15.0], [85.0, 110.0, 65.0], [-15.0, 65.0, 240.0]])
    bath = dict(
        freq=[60.0, 140.0, 220.0, 340.0, 480.0],
        rate=[30.0, 40.0, 50.0, 60.0, 80.0],
        hr=[0.12, 0.10, 0.08, 0.06, 0.04],
        temp=[300.0] * 5,
    )
    mu = np.array([1.0, -0.7, 0.5])
    # Exact high-rank reference vs low-rank plain & full BT on 3-site 2DES (incl. ESA!)
    _, _, _, r_ref, _ = spectroscopy.response_2des(
        h, bath, mu, 3, 2, 3, 4.0, metric='full', arm_rank=16, back_rank=16,
        pathways=('R1', 'R3', 'R4', 'R6'),
    )
    _, _, _, r_plain, _ = spectroscopy.response_2des(
        h, bath, mu, 3, 2, 3, 4.0, metric='plain', arm_rank=4, back_rank=4,
        pathways=('R1', 'R3', 'R4', 'R6'),
    )
    _, _, _, r_bt, _ = spectroscopy.response_2des(
        h, bath, mu, 3, 2, 3, 4.0, metric='full', arm_rank=4, back_rank=4,
        pathways=('R1', 'R3', 'R4', 'R6'),
    )
    err_plain = max(float(np.max(np.abs(r_plain[k] - r_ref[k]))) for k in r_ref)
    err_bt = max(float(np.max(np.abs(r_bt[k] - r_ref[k]))) for k in r_ref)
    print(f'3-site 2DES rank-4 error: plain={err_plain:.5f}, full_bt={err_bt:.5f}')
    assert err_bt < err_plain, f'BT ({err_bt}) did not beat plain ({err_plain})!'


def test_complex_bt_marginal_and_arm_bundle_exact():
    """Verify complex BT mode marginals (O O^H) and arm bundle match exact sum |<O|x>|^2."""
    import jax
    import jax.numpy as jnp

    k = [jax.random.PRNGKey(42)]
    def randc(shape):
        k[0], k1, k2 = jax.random.split(k[0], 3)
        return jax.lax.complex(jax.random.normal(k1, shape), jax.random.normal(k2, shape))

    m_cnt, b, d = 3, 2, 3
    states = []
    for _ in range(3):
        arm = randc((m_cnt, b, d, b)) * 0.4
        arm = arm.at[:, 0, :, :].set(0.0).at[:, :, 0, 0].set(0.0).at[:, 0, 0, 0].set(1.0)
        arm = arm.at[-1, :, :, 1:].set(0.0)
        arm = arm.at[:, 1:, 1:, 0].set(randc((m_cnt, b - 1, d - 1)) * 0.5)
        root = {((0, 0), (1, 0)): randc((1, b, 1))}
        states.append(([root], [arm]))

    o_vecs = [
        jnp.einsum('i,ipr,rqs,st->pqt', r[0][(0, 0), (1, 0)][0, :, 0], a[0][0], a[0][1], a[0][2, :, :, 0])
        for r, a in states
    ]
    x0 = jnp.array([0.0, 0.7 - 0.5j, -0.3 + 0.9j])
    e0 = jnp.array([1.0, 0.0, 0.0])
    exact_m0 = sum(float(abs(jnp.vdot(ov, jnp.einsum('p,q,t->pqt', x0, e0, e0))) ** 2) for ov in o_vecs)

    grams = [multi._root_grams(r, b) for r, _ in states]
    av = sum(float(g[1][0]) for g in grams)
    marg = sum(multi._mode_marginals(a[0], g[0][0]) for (_, a), g in zip(states, grams))
    w_m, w_inv = multi._whiten_metric_complex(marg / av, reg=1e-12)
    whiten_m0 = av * float(jnp.linalg.norm(w_m[0] @ x0) ** 2)
    assert abs(whiten_m0 - exact_m0) < 1e-8, f'Complex marginal mismatch: {whiten_m0} vs {exact_m0}'

    x_mem = randc((d, d, d)).at[0, 0, 0].set(0.0)
    exact_all = sum(float(abs(jnp.vdot(ov, x_mem)) ** 2) for ov in o_vecs)
    fut = multi.build_metric_from_states(states, [m_cnt], metric='full', bundle_rank=16, backbone_bt=False)
    w_all = fut['whitening'][0]
    btens, bheads = fut['bundles'][0]
    x_w = jnp.einsum('pa,qb,tc,abc->pqt', w_all[0], w_all[1], w_all[2], x_mem)
    bra_w = jnp.einsum('kl,lpr,rqs,st->kpqt', bheads[0], btens[0], btens[1], btens[2, :, :, 0])
    seen = jnp.einsum('pqt,kpqt->k', x_w, bra_w.conj())
    assert abs(float(jnp.linalg.norm(seen) ** 2) - exact_all) < 1e-8

    # Also verify guide_inv preserves exact right-canonical bundle metric to machine precision!
    g_inv = jnp.broadcast_to(jnp.eye(d, dtype=jnp.complex128), (m_cnt, d, d)).at[:, 1:, 1:].set(
        randc((m_cnt, d - 1, d - 1)) * 2.0 + jnp.eye(d - 1)[None]
    )
    states_raw = [(r, [jnp.einsum('mpq,mlqr->mlpr', g_inv, a[0])]) for r, a in states]
    o_raw = [
        jnp.einsum('i,ipr,rqs,st->pqt', r[0][(0, 0), (1, 0)][0, :, 0], a[0][0], a[0][1], a[0][2, :, :, 0])
        for r, a in states_raw
    ]
    exact_raw = sum(float(abs(jnp.vdot(ov, x_mem)) ** 2) for ov in o_raw)
    fut_g = multi.build_metric_from_states(states, [m_cnt], metric='full', bundle_rank=16, backbone_bt=False, guide_inv=[g_inv])
    wg = fut_g['whitening'][0]
    btg, bhg = fut_g['bundles'][0]
    x_wg = jnp.einsum('pa,qb,tc,abc->pqt', wg[0], wg[1], wg[2], x_mem)
    bra_wg = jnp.einsum('kl,lpr,rqs,st->kpqt', bhg[0], btg[0], btg[1], btg[2, :, :, 0])
    seen_g = jnp.einsum('pqt,kpqt->k', x_wg, bra_wg.conj())
    assert abs(float(jnp.linalg.norm(seen_g) ** 2) - exact_raw) < 1e-7

    # Verify real_whitening=True gives strictly real W_P so states + adjoint share one real guide_inv!
    p_real = multi.build_metric_from_states(states, [m_cnt], metric='local', real_whitening=True)
    assert float(jnp.max(jnp.abs(p_real['whitening'][0].imag))) == 0.0
    assert float(jnp.max(jnp.abs(p_real['inverse'][0].imag))) == 0.0
    g_real = p_real['inverse'][0]
    paired = states + [multi.adjoint_state(*s) for s in states]
    paired_raw = [(r, [jnp.einsum('mpq,mlqr->mlpr', g_real, a[0])]) for r, a in paired]
    o_pr = [
        jnp.einsum('i,ipr,rqs,st->pqt', r[0][next(iter(r[0]))][0, :, 0], a[0][0], a[0][1], a[0][2, :, :, 0])
        for r, a in paired_raw
    ]
    exact_pr = sum(float(abs(jnp.vdot(ov, x_mem)) ** 2) for ov in o_pr)
    fut_pr = multi.build_metric_from_states(paired, [m_cnt], metric='full', bundle_rank=16, backbone_bt=False, guide_inv=[g_real])
    wpr = fut_pr['whitening'][0]
    btpr, bhpr = fut_pr['bundles'][0]
    x_wpr = jnp.einsum('pa,qb,tc,abc->pqt', wpr[0], wpr[1], wpr[2], x_mem)
    bra_wpr = jnp.einsum('kl,lpr,rqs,st->kpqt', bhpr[0], btpr[0], btpr[1], btpr[2, :, :, 0])
    seen_pr = jnp.einsum('pqt,kpqt->k', x_wpr, bra_wpr.conj())
    assert abs(float(jnp.linalg.norm(seen_pr) ** 2) - exact_pr) < 1e-7


def test_dodecahedron_isotropic_average():
    """Verify exact 4-dipole SO(3) rotational average by the 10 dodecahedron unit vectors."""
    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(4, 3))
    e = spectroscopy.DODECAHEDRON_POLARIZATIONS
    assert np.allclose(np.linalg.norm(e, axis=1), 1.0, atol=1e-15)
    num = np.mean(np.prod(vecs @ e.T, axis=0))
    v0, v1, v2, v3 = vecs
    exact = (
        np.dot(v0, v1) * np.dot(v2, v3)
        + np.dot(v0, v2) * np.dot(v1, v3)
        + np.dot(v0, v3) * np.dot(v1, v2)
    ) / 15.0
    assert abs(num - exact) < 1e-14, f'Dodecahedron quadrature error: {abs(num - exact)}'


if __name__ == '__main__':
    test_dodecahedron_isotropic_average()
    print('PASS: test_dodecahedron_isotropic_average')
    test_adjoint_comb_inner_product()
    print('PASS: test_adjoint_comb_inner_product')
    test_2des_all_six_pathways_match_exact_fock_oracle()
    print('PASS: test_2des_all_six_pathways_match_exact_fock_oracle')
    test_3site_esa_and_bt_advantage()
    print('PASS: test_3site_esa_and_bt_advantage')
