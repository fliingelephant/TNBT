"""Exact full-Fock Lindblad oracle verification of multi-sector `comb_multi` and `solve_2des`."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tnbt import LocalMetric, bath, isotropic_2des, linear_absorption, solve_2des, spectrum_2des
from tnbt.tn import arm as arm_ops, comb_multi
from tnbt import spectroscopy

jax.config.update('jax_enable_x64', True)


@pytest.mark.parametrize('basis', ['bargmann', 'wh', 'fock'])
def test_zero_delay_optical_identities(basis):
    """At zero wait R4 is one uninterrupted coherence; at zero optical delays the wait is positive."""
    h = np.array([[80., 75.], [75., -45.]])
    mu = np.array([.8, -.45])
    b = dict(freq=[145.], rate=[0.], hr=[.09], temp=[293.])
    _, _, _, r, _ = solve_2des(h, b, mu, 2, 2, 2, 3., basis=basis, degree=2,
                                arm_rank=6, back_rank=12, observability='trace_only', krylov_dim=8)
    np.testing.assert_allclose(r['R2'][:, 0, 0], r['R2'][0, 0, :].conj(), atol=1e-10, rtol=0)
    # Adjacent entries on the same anti-diagonal have the same t1 + t3.
    np.testing.assert_allclose(r['R4'][1:, 0, :-1], r['R4'][:-1, 0, 1:], atol=1e-10, rtol=0)
    a = mu @ mu
    eig = np.linalg.eigvalsh(a * np.eye(len(mu)) + np.outer(mu, mu) - 2 * np.diag(mu**2))
    se, esa = r['R1'][0, :, 0], r['R3'][0, :, 0]
    np.testing.assert_allclose([se.imag, esa.imag], 0, atol=1e-10)
    assert np.all((se.real >= -1e-10) & (se.real <= a*a + 1e-10))
    assert np.all((esa.real >= -a*eig[-1] - 1e-10) & (esa.real <= -a*eig[0] + 1e-10))
    # SE + ESA measures the diagonal operator 2 diag(mu²) - a I in the waiting state.
    lo, hi = a * (2 * np.array([min(mu**2), max(mu**2)]) - a)
    assert np.all(((se + esa).real >= lo - 1e-10) & ((se + esa).real <= hi + 1e-10))


@pytest.mark.parametrize('basis', ['bargmann', 'wh', 'fock'])
@pytest.mark.parametrize('n_ex', [1, 2])
def test_population_trace_through_truncated_backbone(basis, n_ex):
    h = np.array([[0., 90., -20.], [90., -75., 60.], [-20., 60., 45.]])
    b = dict(freq=[110., 260.], rate=[0., 23.], hr=[.12, .17], temp=[293., 293.])
    prep = comb_multi.prepare_propagator(h, b, 4., degree=2, basis=basis)
    roots = comb_multi.vacuum_network(3)
    for mu in (np.array([1., .4j, -.7]), np.array([.5j, .9, .3]))[:n_ex]:
        roots = comb_multi.kick_ket(comb_multi.kick_bra(roots, mu), mu)
    bra = comb_multi.identity_network(3, n_ex)
    primal, dual = prep['boundaries']
    samples = comb_multi.evolve_state(roots, primal, h, b, 4, 4., arm_rank=3, back_rank=1,
                                      exact='auto', prebuilt=prep, save_steps=range(5))
    traces = [comb_multi.comb_inner(bra, dual, *x, pair_mats=prep['pair_mats'], log_scales=prep['log_scales'])
              for x in samples.values()]
    np.testing.assert_allclose(traces, traces[0], rtol=2e-11, atol=2e-11)


def test_pulse_seed_above_retained_rank_is_admitted_losslessly():
    mu, nu = np.array([1., .2j, -.5, .3]), np.array([.1j, .7, .2, -.8j])
    vacuum = comb_multi.vacuum_network(4)
    roots = comb_multi.kick_ket(comb_multi.kick_ket(vacuum, mu), nu)
    h = np.zeros((4, 4))
    prep = comb_multi.prepare_propagator(h, None, 2.)
    arms, dual = prep['boundaries']
    for packed in (False, True):
        r, a = comb_multi.stack_states([(roots, arms)] * 2, back_rank=1) if packed else (roots, arms)
        r0, a0 = comb_multi.evolve_state(r, a, h, None, 1, 2., batched=packed, arm_rank=1,
                                         back_rank=1, save_steps=[0], prebuilt=prep)[0]
        if packed:
            r0, a0 = jax.tree.map(lambda v: v[0], (r0, a0))
        for i, j in zip(*np.triu_indices(4, k=1)):
            reader = comb_multi.kick_ket(comb_multi.kick_ket(vacuum, np.eye(4)[i]), np.eye(4)[j])
            amplitude = comb_multi.comb_inner(reader, dual, r0, a0)
            np.testing.assert_allclose(amplitude, mu[i] * nu[j] + mu[j] * nu[i], atol=2e-13, rtol=0)


def _fock_oracle_3site(h, bath_spec, dipoles, t1_grid, t2_grid, t3_grid, n_fock=7):
    n = h.shape[0]
    cm, kb = bath.CM_TO_RAD_FS, bath.KB_CM_PER_K
    d_e = 1 << n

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

    H_e = np.zeros((d_e, d_e), dtype=np.complex128)
    for i in range(n):
        H_e += h[i, i] * cm * n_op[i]
        for j in range(i + 1, n):
            H_e += h[i, j] * cm * (sig_p[i] @ sig_m[j] + sig_p[j] @ sig_m[i])

    assert len(bath_spec['freq']) == 1
    w = float(bath_spec['freq'][0]) * cm
    g = float(bath_spec['rate'][0]) * cm
    c = float(bath_spec['freq'][0]) * np.sqrt(float(bath_spec['hr'][0])) * cm
    temp = float(bath_spec['temp'][0])
    nth = 1.0 / np.expm1(float(bath_spec['freq'][0]) / (kb * temp)) if temp > 0 else 0.0

    a1 = np.diag(np.sqrt(np.arange(1, n_fock, dtype=np.float64)), 1).astype(np.complex128)
    ad1 = a1.conj().T
    x1 = a1 + ad1
    if temp > 0:
        evals_b = np.arange(n_fock) * float(bath_spec['freq'][0]) / (kb * temp)
        p_b = np.exp(-evals_b); p_b /= p_b.sum()
        rho_b1 = np.diag(p_b.astype(np.complex128))
    else:
        rho_b1 = np.zeros((n_fock, n_fock), dtype=np.complex128); rho_b1[0, 0] = 1.0

    d_b = n_fock ** n
    I_e, I_b = np.eye(d_e, dtype=np.complex128), np.eye(d_b, dtype=np.complex128)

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
        a_full.append(as_); ad_full.append(ads_)
        H_tot += w * (ads_ @ as_) + c * np.kron(n_op[s], bath_op(s, x1))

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
    rho_e0 = np.zeros((d_e, d_e), dtype=np.complex128); rho_e0[0, 0] = 1.0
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

    lin = np.zeros(len(t1_grid), dtype=np.complex128)
    cur, t_prev = M[0] @ rho0, 0.0
    for i1, t1 in enumerate(t1_grid):
        cur = prop(cur, t1 - t_prev); t_prev = t1
        lin[i1] = np.trace(Md[0] @ cur)

    res = {k: np.zeros((len(t1_grid), len(t2_grid), len(t3_grid)), dtype=np.complex128)
           for k in ('R1', 'R2', 'R3', 'R4', 'R5', 'R6')}
    a_nr_cur, a_re_cur, t1_prev = M[0] @ rho0, rho0 @ Md[0], 0.0
    for i1, t1 in enumerate(t1_grid):
        a_nr_cur = prop(a_nr_cur, t1 - t1_prev)
        a_re_cur = prop(a_re_cur, t1 - t1_prev)
        t1_prev = t1
        y_r13, y_r2, y_r46, y_r5 = M[1] @ a_re_cur, a_re_cur @ M[1], a_nr_cur @ Md[1], Md[1] @ a_nr_cur
        t2_prev = 0.0
        for i2, t2 in enumerate(t2_grid):
            dt2 = t2 - t2_prev
            y_r13, y_r2 = prop(y_r13, dt2), prop(y_r2, dt2)
            y_r46, y_r5 = prop(y_r46, dt2), prop(y_r5, dt2)
            t2_prev = t2
            z = dict(R1=y_r13 @ M[2], R2=M[2] @ y_r2, R3=M[2] @ y_r13,
                     R4=y_r46 @ M[2], R5=M[2] @ y_r5, R6=M[2] @ y_r46)
            t3_prev = 0.0
            for i3, t3 in enumerate(t3_grid):
                dt3 = t3 - t3_prev; t3_prev = t3
                for k in z:
                    z[k] = prop(z[k], dt3)
                    res[k][i1, i2, i3] = (-1.0 if k in ('R3', 'R6') else 1.0) * np.trace(Md[3] @ z[k])
    return lin, res


def test_adjoint_comb_inner_product():
    h = np.array([[0.0, 75.0, -20.0], [75.0, 120.0, 60.0], [-20.0, 60.0, 210.0]])
    b = dict(freq=[140.0, 260.0], rate=[35.0, 50.0], hr=[0.12, 0.08], temp=[300.0, 300.0])
    mu, nu = np.array([1.0, -0.6, 0.8]), np.array([0.5, 1.1, -0.4])
    vac_r = comb_multi.vacuum_network(3)
    pairs = [
        (comb_multi.kick_ket(vac_r, mu, True), comb_multi.kick_ket(vac_r, nu, True)),
        (comb_multi.kick_bra(comb_multi.kick_ket(vac_r, mu, True), nu, True),
         comb_multi.kick_bra(comb_multi.kick_ket(vac_r, nu, True), mu, True)),
        (comb_multi.kick_ket(comb_multi.identity_network(3, 1), mu, True),
         comb_multi.kick_ket(comb_multi.kick_bra(comb_multi.kick_ket(vac_r, nu, True), mu, True), nu, True)),
    ]
    for basis, degree in (('bargmann', 6), ('wh', 6), ('fock', 5)):
        prep = comb_multi.prepare_propagator(h, b, 4.0, degree=degree, basis=basis)
        vac_a = [
            arm_ops.initial_arms((dims,), 1, init_vec=lm.init_vec, stacked=True)[0]
            for dims, lm in zip(prep['site_dims'], prep['leg_metrics'])
        ]
        vac_a_bwd = [
            arm_ops.initial_arms((dims,), 1, init_vec=lm.dual_init_vec, stacked=True)[0]
            for dims, lm in zip(prep['site_dims'], prep['leg_metrics'])
        ]
        for idx, (o0, rho0) in enumerate(pairs):
            rf, af = comb_multi.evolve_state(
                rho0, vac_a, h, b, 2, 4.0, degree=degree, arm_rank=28, back_rank=32,
                k_exp=16, krylov_dim=10, adjoint=False, prebuilt=prep, basis=basis,
            )
            rb, ab = comb_multi.evolve_state(
                o0, vac_a_bwd, h, b, 2, 4.0, degree=degree, arm_rank=28, back_rank=32,
                k_exp=16, krylov_dim=10, adjoint=True, prebuilt=prep, basis=basis,
            )
            v_fwd = complex(comb_multi.comb_inner(o0, vac_a_bwd, rf, af, pair_mats=prep['pair_mats'], log_scales=prep['log_scales']))
            v_bwd = complex(comb_multi.comb_inner(rb, ab, rho0, vac_a, pair_mats=prep['pair_mats'], log_scales=prep['log_scales']))
            assert abs(v_fwd - v_bwd) < 5e-6, f'{basis} pair {idx}: {v_fwd} vs {v_bwd}'

            fut = comb_multi.build_observability_from_states(
                [(rb, ab)], [2, 2, 2], observability='full', bundle_rank=12, leg_metrics=prep['leg_metrics'],
            )
            rf_bt, af_bt = comb_multi.evolve_state(
                rho0, vac_a, h, b, 2, 4.0, degree=degree, arm_rank=28, back_rank=32,
                k_exp=16, krylov_dim=10, adjoint=False, fut=fut, prebuilt=prep, basis=basis,
            )
            v_bt = complex(comb_multi.comb_inner(o0, vac_a_bwd, rf_bt, af_bt, pair_mats=prep['pair_mats'], log_scales=prep['log_scales']))
            assert abs(v_fwd - v_bt) < 5e-6


def test_2des_all_six_pathways_match_exact_fock_oracle():
    h = np.array([[0.0, 90.0], [90.0, 150.0]])
    b = dict(freq=[180.0], rate=[40.0], hr=[0.10], temp=[300.0])
    dipoles = (np.array([1.0, 0.5]), np.array([0.8, -0.6]), np.array([0.7, 0.9]), np.array([1.0, -0.3]))
    dt, n1, n2, n3 = 2.0, 3, 2, 3
    lin_ref, r_ref = _fock_oracle_3site(h, b, dipoles, np.arange(n1 + 1) * dt, np.arange(n2 + 1) * dt, np.arange(n3 + 1) * dt, n_fock=7)

    for basis, deg in (('bargmann', 6), ('fock', 6)):
        _, lin_got, _ = linear_absorption(
            h, b, dipoles[0], n1, dt, frame_freq=0.0, observability='full',
            degree=deg, arm_rank=16, back_rank=16, basis=basis,
        )
        assert np.max(np.abs(lin_got - lin_ref)) < 5e-4

    for basis, deg, obs, dual_iters, t1_bs in (
        ('bargmann', 6, 'none', 0, 4), ('bargmann', 6, 'full', 0, 1),
        ('bargmann', 6, 'full', 1, 1), ('bargmann', 6, 'full', 1, 4), ('fock', 6, 'full', 1, 4),
    ):
        _, _, _, r_got, _ = solve_2des(
            h, b, dipoles, n1, n2, n3, dt, frame_freq=0.0, observability=obs,
            degree=deg, arm_rank=16, back_rank=16, dual_iters=dual_iters, t1_batch_size=t1_bs, basis=basis,
        )
        for k in ('R1', 'R2', 'R3', 'R4', 'R5', 'R6'):
            assert float(np.max(np.abs(r_got[k] - r_ref[k]))) < 1e-3
    assert np.max(np.abs(r_got['R3'])) > 0.1 and np.max(np.abs(r_got['R6'])) > 0.1


def test_3site_esa_and_bt_advantage():
    h = np.array([[0.0, 85.0, -15.0], [85.0, 110.0, 65.0], [-15.0, 65.0, 240.0]])
    b = dict(freq=[60.0, 140.0, 220.0, 340.0, 480.0], rate=[30.0, 40.0, 50.0, 60.0, 80.0],
             hr=[0.12, 0.10, 0.08, 0.06, 0.04], temp=[300.0] * 5)
    mu = np.array([1.0, -0.7, 0.5])
    _, _, _, r_ref, _ = solve_2des(h, b, mu, 3, 2, 3, 4.0, observability='full', arm_rank=16, back_rank=16, pathways=('R1', 'R3', 'R4', 'R6'))
    _, _, _, r_tr, _ = solve_2des(h, b, mu, 3, 2, 3, 4.0, observability='trace_only', arm_rank=4, back_rank=4, pathways=('R1', 'R3', 'R4', 'R6'))
    _, _, _, r_bt, _ = solve_2des(h, b, mu, 3, 2, 3, 4.0, observability='full', arm_rank=4, back_rank=4, pathways=('R1', 'R3', 'R4', 'R6'))
    err_tr = max(float(np.max(np.abs(r_tr[k] - r_ref[k]))) for k in r_ref)
    err_bt = max(float(np.max(np.abs(r_bt[k] - r_ref[k]))) for k in r_ref)
    assert err_bt < err_tr, f'Full BT ({err_bt}) did not beat trace-only ({err_tr})'


def test_complex_bt_bundle_and_local_metric_exact():
    k = [jax.random.key(42)]
    def randc(shape):
        k[0], k1, k2 = jax.random.split(k[0], 3)
        return jax.lax.complex(jax.random.normal(k1, shape), jax.random.normal(k2, shape))

    m_cnt, b, d = 3, 2, 3
    states = []
    for _ in range(3):
        arm = randc((m_cnt, b, d, b)) * 0.4
        arm = arm.at[:, 0, :, :].set(0.0).at[:, :, 0, 0].set(0.0).at[:, 0, 0, 0].set(1.0)
        arm = arm.at[-1, :, :, 1:].set(0.0).at[:, 1:, 1:, 0].set(randc((m_cnt, b - 1, d - 1)) * 0.5)
        states.append(([{((0, 0), (1, 0)): randc((1, b, 1))}], [arm]))

    o_vecs = [jnp.einsum('i,ipr,rqs,st->pqt', r[0][(0, 0), (1, 0)][0, :, 0], a[0][0], a[0][1], a[0][2, :, :, 0]) for r, a in states]
    x_mem = randc((d, d, d)).at[0, 0, 0].set(0.0)
    exact_all = sum(float(abs(jnp.vdot(ov, x_mem)) ** 2) for ov in o_vecs)

    fut = comb_multi.build_observability_from_states(states, [m_cnt], observability='full', bundle_rank=16, backbone_bt=False)
    btens, bheads = fut['bundles'][0]
    bra = jnp.einsum('kl,lpr,rqs,st->kpqt', bheads[0], btens[0], btens[1], btens[2, :, :, 0])
    assert abs(float(jnp.linalg.norm(jnp.einsum('pqt,kpqt->k', x_mem, bra.conj())) ** 2) - exact_all) < 1e-8

    s_mat = jnp.broadcast_to(jnp.eye(d, dtype=jnp.complex128), (m_cnt, d, d)).at[:, 1:, 1:].set(
        randc((m_cnt, d - 1, d - 1)) * 0.5 + jnp.eye(d - 1)[None]
    )
    lm = LocalMetric(to_ortho=s_mat, from_ortho=jnp.linalg.inv(s_mat))
    sx_mem = jnp.einsum('pa,qb,tc,abc->pqt', s_mat[0], s_mat[1], s_mat[2], x_mem)
    exact_pb = sum(float(abs(jnp.vdot(ov, sx_mem)) ** 2) for ov in o_vecs)
    bt_pb, bh_pb = comb_multi.build_observability_from_states(
        states, [m_cnt], observability='full', bundle_rank=16, backbone_bt=False, leg_metrics=[lm], adjoint_guide=False,
    )['bundles'][0]
    bra_pb = jnp.einsum('kl,lpr,rqs,st->kpqt', bh_pb[0], bt_pb[0], bt_pb[1], bt_pb[2, :, :, 0])
    assert abs(float(jnp.linalg.norm(jnp.einsum('pqt,kpqt->k', x_mem, bra_pb.conj())) ** 2) - exact_pb) < 1e-8


def test_dodecahedron_isotropic_average():
    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(4, 3))
    v0, v1, v2, v3 = vecs
    exact = (np.dot(v0, v1) * np.dot(v2, v3) + np.dot(v0, v2) * np.dot(v1, v3) + np.dot(v0, v3) * np.dot(v1, v2)) / 15.0
    for e in (spectroscopy.ICOSAHEDRON_POLARIZATIONS, spectroscopy.DODECAHEDRON_POLARIZATIONS):
        assert np.allclose(np.linalg.norm(e, axis=1), 1.0, atol=1e-15)
        num = np.mean(np.prod(vecs @ e.T, axis=0))
        assert abs(num - exact) < 1e-14

    # Verify `isotropic_2des` exact SO(3) averages: parallel, magic_angle, cross, and (par + 2*cross)/3 == MA
    h2 = np.array([[0.0, 0.0], [0.0, 120.0]])
    b0 = dict(freq=[150.0], rate=[30.0], hr=[0.0], temp=[300.0])
    dips = np.array([[1.0, 0.3, -0.4], [-0.2, 0.9, 0.6]], dtype=np.float64)
    _, _, _, r_par, _ = isotropic_2des(h2, b0, dips, 0, 0, 0, 2.0, degree=2, observability='trace_only', polarization='parallel', pathways=('R2',))
    _, _, _, r_ma, _ = isotropic_2des(h2, b0, dips, 0, 0, 0, 2.0, degree=2, observability='trace_only', polarization='magic_angle', pathways=('R2',))
    _, _, _, r_cr, _ = isotropic_2des(h2, b0, dips, 0, 0, 0, 2.0, degree=2, observability='trace_only', polarization='cross', pathways=('R2',))
    # For uncoupled dimer at t=0, R2(0,0,0) = sum_{a,b} <(e1.d_a)(e2.d_a)(e3.d_b)(e4.d_b)>
    d_mat = dips @ dips.T
    ex_par = sum(d_mat[a, a] * d_mat[b, b] + 2.0 * d_mat[a, b] ** 2 for a in range(2) for b in range(2)) / 15.0
    ex_ma = sum(d_mat[a, a] * d_mat[b, b] for a in range(2) for b in range(2)) / 9.0
    ex_cr = sum(4.0 * d_mat[a, a] * d_mat[b, b] - 2.0 * d_mat[a, b] ** 2 for a in range(2) for b in range(2)) / 30.0
    assert abs(r_par['R2'][0, 0, 0] - ex_par) < 1e-12
    assert abs(r_ma['R2'][0, 0, 0] - ex_ma) < 1e-12
    assert abs(r_cr['R2'][0, 0, 0] - ex_cr) < 1e-12
    assert abs((r_par['R2'][0, 0, 0] + 2.0 * r_cr['R2'][0, 0, 0]) / 3.0 - r_ma['R2'][0, 0, 0]) < 1e-13


def test_spectroscopy_wh_amplitude_monomer_complex_h_and_dark_state_cbe():
    # 1. WH zero-time amplitude C(0) == R2(0,0,0) == 1.0 (matches Bargmann, scalar == batch)
    h2 = np.array([[0.0, 0.0], [0.0, 0.0]])
    b_zero = dict(freq=[150.0], rate=[30.0], hr=[0.0], temp=[300.0])
    mu = np.array([1.0, 0.0])
    _, c_wh, _ = linear_absorption(h2, b_zero, mu, 1, 2.0, degree=2, basis='wh', observability='trace_only')
    assert abs(c_wh[0] - 1.0) < 1e-13
    _, _, _, r_wh_1, _ = solve_2des(h2, b_zero, mu, 1, 1, 1, 2.0, degree=2, basis='wh', observability='trace_only', t1_batch_size=1)
    _, _, _, r_wh_4, _ = solve_2des(h2, b_zero, mu, 1, 1, 1, 2.0, degree=2, basis='wh', observability='trace_only', t1_batch_size=4)
    assert abs(r_wh_1['R2'][0, 0, 0] - 1.0) < 1e-13
    assert abs(r_wh_4['R2'][0, 0, 0] - 1.0) < 1e-13
    for k in r_wh_1:
        assert float(np.max(np.abs(r_wh_1[k] - r_wh_4[k]))) < 1e-13

    # 2. 1-site monomer onsite phase & default 2DES (zero ESA, exact GSB/SE)
    h1 = np.array([[125.0]])
    _, c_m, _ = linear_absorption(h1, b_zero, np.array([1.0]), 4, 2.0, frame_freq=0.0, observability='trace_only', degree=2)
    ref_m = np.exp(-1j * 125.0 * bath.CM_TO_RAD_FS * 8.0)
    assert abs(c_m[-1] - ref_m) < 1e-12
    _, _, _, r1_2d, _ = solve_2des(h1, b_zero, np.array([1.0]), 2, 1, 2, 2.0, frame_freq=0.0, observability='trace_only', degree=2)
    assert float(np.max(np.abs(r1_2d['R3']))) == 0.0 and float(np.max(np.abs(r1_2d['R6']))) == 0.0
    assert abs(r1_2d['R2'][0, 0, -1] - np.exp(-1j * 125.0 * bath.CM_TO_RAD_FS * 4.0)) < 1e-12

    # 3. Complex Hermitian H keeps imaginary hopping
    h_cx = np.array([[0.0, 170.0j], [-170.0j, 0.0]])
    _, c_cx, _ = linear_absorption(h_cx, b_zero, np.array([1.0, 0.0]), 5, 3.0, frame_freq=0.0, observability='trace_only', degree=2)
    assert abs(c_cx[-1] - np.cos(170.0 * bath.CM_TO_RAD_FS * 15.0)) < 1e-8

    # 4. Destructive interference in the right hopping channel of the three-site dark state.
    h3 = np.array([[0.0, 100.0, 100.0], [100.0, 0.0, 0.0], [100.0, 0.0, 0.0]])
    amplitudes = np.array([0.0, 1.0, -1.0]) / np.sqrt(2.0)
    vacuum = comb_multi.vacuum_network(3)
    psi_d = comb_multi.kick_ket(vacuum, amplitudes)
    prep = comb_multi.prepare_propagator(h3, None, 4.)
    primal, dual = prep['boundaries']
    evolved = comb_multi.evolve_state(psi_d, primal, h3, None, 1, 4., k_exp=2, back_rank=1, prebuilt=prep)
    measured = [comb_multi.comb_inner(comb_multi.kick_ket(vacuum, row), dual, *evolved) for row in np.eye(3)]
    np.testing.assert_allclose(measured, amplitudes, rtol=0, atol=1e-13)

    # 5. spectrum_2des handles dt1 != dt3 and single probe time len(t3) == 1
    t1 = np.arange(8, dtype=np.float64) * 2.0
    t3 = np.arange(8, dtype=np.float64) * 4.0
    w1, w3, s_abs, _, _ = spectrum_2des(t1, t3, {'R1': np.ones((8, 1, 8), dtype=np.complex128)})
    assert abs((w1[1] - w1[0]) - 2.0 * (w3[1] - w3[0])) < 1e-10 and np.all(np.isfinite(s_abs))
    _, _, s_1pt, _, _ = spectrum_2des(np.array([0.0, 2.0, 4.0]), np.array([0.0]), {'R1': np.ones((3, 1, 1), dtype=np.complex128)})
    assert s_1pt.shape[0] > 0 and s_1pt.shape[2] > 0 and np.all(np.isfinite(s_1pt))

    # 6. Large 64-site x 16-mode WH & 100-mode D=8 log-space comb_inner spectroscopy
    h64 = np.zeros((64, 64), dtype=np.float64)
    b16 = dict(freq=[150.0] * 16, rate=[30.0] * 16, hr=[0.01] * 16, temp=[300.0] * 16)
    mu64 = np.zeros(64); mu64[0] = 1.0
    _, c64, _ = linear_absorption(h64, b16, mu64, 0, 2.0, degree=6, basis='wh', observability='trace_only')
    assert np.isfinite(c64[0]) and abs(c64[0] - 1.0) < 1e-11
    b100 = dict(freq=[150.0] * 100, rate=[30.0] * 100, hr=[0.005] * 100, temp=[300.0] * 100)
    _, c100_wh, _ = linear_absorption(h2, b100, mu, 1, 2.0, degree=8, arm_rank=4, back_rank=4, basis='wh', observability='trace_only')
    _, c100_fk, _ = linear_absorption(h2, b100, mu, 1, 2.0, degree=4, arm_rank=4, back_rank=4, basis='fock', observability='trace_only')
    assert np.all(np.isfinite(c100_wh)) and abs(c100_wh[0] - 1.0) < 1e-11
    assert np.all(np.isfinite(c100_fk)) and abs(c100_fk[0] - 1.0) < 1e-11

    # 7. Empty-arm heterogeneous bath [empty, bath] works in linear_absorption and solve_2des (bs=1 and bs=4)
    b_empty = dict(freq=[], rate=[], hr=[], temp=[])
    b_one = dict(freq=[150.0], rate=[30.0], hr=[0.08], temp=[300.0])
    h_mix = np.array([[0.0, 50.0], [50.0, 80.0]])
    mu_mix = np.array([1.0, 0.5])
    _, c_eb, _ = linear_absorption(h_mix, [b_empty, b_one], mu_mix, 2, 2.0, degree=4, observability='full')
    assert np.all(np.isfinite(c_eb)) and abs(c_eb[0] - np.dot(mu_mix, mu_mix)) < 1e-12
    _, _, _, r_eb1, _ = solve_2des(h_mix, [b_empty, b_one], mu_mix, 2, 1, 2, 2.0, degree=4, observability='full', t1_batch_size=1)
    _, _, _, r_eb4, _ = solve_2des(h_mix, [b_empty, b_one], mu_mix, 2, 1, 2, 2.0, degree=4, observability='full', t1_batch_size=4)
    for k in r_eb1:
        assert np.all(np.isfinite(r_eb1[k])) and float(np.max(np.abs(r_eb1[k] - r_eb4[k]))) < 1e-12


def test_bucketed_backbone_compression_matches_materialized_gram():
    """Bond-bucketed streaming backbone compression matches dense projection to machine precision."""
    import copy
    from tnbt.tn import comb

    rng = np.random.default_rng(123)
    rmat = lambda *sh, real=False: rng.standard_normal(sh) if real else (rng.standard_normal(sh) + 1j * rng.standard_normal(sh))

    n_sites, n_terms = 5, 12
    weights = np.linspace(0.2, 3.5, n_terms)
    overlaps = [None if s == 2 else jnp.asarray(rmat(n_terms, 5, 6)) for s in range(n_sites)]
    roots = [[] for _ in range(n_sites)]
    for t in range(n_terms):
        big = t in (0, 5, 11)
        b = 10 if big else 3
        for s in range(n_sites):
            l0 = 1 if s == 0 else b
            r0 = 1 if s == n_sites - 1 else b
            p = (2 if big else 1) if s == 2 else (5 if t % 2 == 0 else 4)
            scale = np.sqrt(weights[t]) * (10.0 if big else 1.0) if s == 0 else 1.0
            d = {}
            if s == 0:
                d[((0, 0), (0, 0))] = scale * rmat(1, p, r0)
                d[((0, 0), (1, 0))] = scale * rmat(1, p, r0)
            elif s == n_sites - 1:
                d[((0, 0), (1, 0))] = rmat(l0, p, 1)
                d[((1, 0), (1, 0))] = rmat(l0, p, 1)
            else:
                d[((0, 0), (0, 0))] = rmat(l0, p, r0)
                if not (s == 3 and big):
                    d[((0, 0), (1, 0))] = rmat(l0, p, r0, real=(t == 1))
                d[((1, 0), (1, 0))] = jnp.asarray(rmat(l0, p, r0)) if t == 2 else rmat(l0, p, r0)
            roots[s].append(d)

    for cap in (5, 200):
        proj_ref = comb.project_sectors(copy.deepcopy(roots), overlaps)
        sample = next(iter(proj_ref[0].values()))
        boundary = jnp.ones((sample.shape[0], 1, 1), dtype=sample.dtype)
        final = next(iter(proj_ref[-1]))[1]
        t_ref, h_ref = comb.compress_backbone(
            proj_ref, {(0, 0): boundary}, {final: boundary},
            comb_multi._backbone_left_factor_step_complex,
            lambda core, factor, overlap, site: (
                lambda r: (r[0], r[1], r[2][0])
            )(comb_multi._compress_backbone_site_buckets((core,), (factor,), (overlap,), cap)),
        )
        t_new, h_new = comb_multi._compress_backbone_buckets(copy.deepcopy(roots), overlaps, cap=cap)
        u_right = {}
        for s in range(n_sites - 1, 0, -1):
            assert set(h_ref[s]) == set(h_new[s]) and set(t_ref[s]) == set(t_new[s])
            u_next = {}
            for q in sorted(h_ref[s]):
                hr, hn = np.asarray(h_ref[s][q]), np.asarray(h_new[s][q])
                sr, sn = np.linalg.svd(hr, compute_uv=False), np.linalg.svd(hn, compute_uv=False)
                m = max(len(sr), len(sn))
                sr, sn = np.pad(sr, (0, m - len(sr))), np.pad(sn, (0, m - len(sn)))
                assert float(np.max(np.abs(sr - sn)) / max(1e-30, float(np.max(sr)))) < 1e-12
                sub_keys = sorted(k for k in t_ref[s] if k[0] == q)
                vr_l, vn_l = [], []
                for k in sub_keys:
                    tr, tn = np.asarray(t_ref[s][k]), np.asarray(t_new[s][k])
                    if k[1] in u_right:
                        tr = np.einsum('lpr,ur->lpu', tr, u_right[k[1]].conj())
                    vr_l.append(tr.reshape(tr.shape[0], -1))
                    vn_l.append(tn.reshape(tn.shape[0], -1))
                vr, vn = np.concatenate(vr_l, axis=1), np.concatenate(vn_l, axis=1)
                gr, gn = vr.conj().T @ (hr.conj().T @ hr) @ vr, vn.conj().T @ (hn.conj().T @ hn) @ vn
                assert float(np.linalg.norm(gr - gn) / max(1e-30, float(np.linalg.norm(gr)))) < 1e-12
                u_next[q] = vn @ vr.conj().T
            u_right = u_next

    # vmap compatibility
    res_v = jax.vmap(lambda a0, a1, ov0, ov1: comb_multi._compress_backbone_buckets(
        [[{((0, 0), (0, 0)): a0}], [{((0, 0), (1, 0)): a1}]], [ov0, ov1], cap=3,
    )[1][1][(0, 0)])(
        jnp.asarray(rmat(2, 1, 4, 3)), jnp.asarray(rmat(2, 3, 4, 1)),
        jnp.asarray(rmat(2, 1, 4, 5)), jnp.asarray(rmat(2, 1, 4, 5)),
    )
    assert res_v.shape[0] == 2
