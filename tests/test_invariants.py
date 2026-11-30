"""Section 4 algebraic invariant test suite for unified TNBT."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm

from tnbt import (
    LocalMetric,
    bath,
    bath_design,
    bt,
    isotropic_2des,
    isotropic_linear,
    linear_absorption,
    solve,
    solve_2des,
    solve_manybody,
)
from tnbt.observability import should_stop_lags
from tnbt.tn import comb
from tnbt.tn import arm as arm_ops, comb_1ex, comb_multi, comb_pauli

jax.config.update('jax_enable_x64', True)


# ---------------------------------------------------------------------------
# 1. Exact 1-step adjoint duality & staggered boundary / n_substeps parity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('basis,degree', [
    ('bargmann', 4), ('wh', 4), ('fock', 4),
])
def test_1step_exact_adjoint_duality_comb_1ex(basis, degree):
    """Exact 1-step Strang adjoint duality `<O | E(dt) rho> == <E^H(dt) O | rho>` across all 3 bases."""
    h = np.array([[0.0, 65.0], [65.0, 110.0]], dtype=np.float64)
    b = [
        dict(freq=[150.0], rate=[35.0], hr=[0.08], temp=[120.0]),
        dict(freq=[210.0], rate=[20.0], hr=[0.06], temp=[77.0]),
    ]
    raw_baths, shared = bath.normalize_bath(b, 2)
    params = [bath.bath_parameters(r) for r in raw_baths]
    lms = bath.metric(basis, params, shared, degree, n_sites=2)
    dt = 4.0
    gf = bath.step_gates(basis, params, shared, dt, degree, n_sites=2, adjoint=False, metrics=lms)
    gb = bath.step_gates(basis, params, shared, dt, degree, n_sites=2, adjoint=True, metrics=lms)
    gf_t = [tuple(g[k] for k in range(g.shape[0])) for g in gf]
    gb_t = [tuple(g[k] for k in range(g.shape[0])) for g in gb]
    site_dims = tuple(tuple(int(g.shape[-1]) for _ in range(int(g.shape[0]))) for g in gf)

    rho0 = np.array([[0.65, 0.2 + 0.15j], [0.2 - 0.15j, 0.35]], dtype=np.complex128)
    o_mat = np.array([[0.4, -0.3 + 0.25j], [-0.3 - 0.25j, -0.7]], dtype=np.complex128)
    prop = comb_1ex.make_tebd_propagator(h, n_substeps=2)
    cap = 64

    # Forward: S(+dt/2) -> B(dt) -> S(+dt/2)
    rf = comb_1ex.canonicalize(comb_1ex.matrix_network(jnp.asarray(rho0)), exact='e0')
    af = [arm_ops.initial_arms((site_dims[s],), 1, init_vec=lms[s].init_vec)[0] for s in range(2)]
    rf = prop(rf, 0.5 * dt, 0, cap, exact='e0')
    log_taus_f = [jnp.asarray(0.0, dtype=jnp.float64)] * 2
    for s in range(2):
        if s:
            rf[s - 1], rf[s] = comb_1ex.shift_right(rf[s - 1], rf[s], exact='e0', prefix_sites=s)
        ex_f = 'e0' if lms[s].trace_vec is None else lms[s].trace_vec
        rf[s], af[s], _, log_taus_f[s] = comb_1ex.update_arm(rf[s], af[s], gf_t[s], cap, exact=ex_f, metric=lms[s])
    rf = prop(rf, 0.5 * dt, 1, cap, exact='e0')
    rho_f = np.asarray(comb_1ex.contract_matrix(comb_1ex.output_frame(rf, log_taus=log_taus_f)))
    lhs = float(np.real(np.trace(o_mat.conj().T @ rho_f)))

    # Backward: S(-dt/2) -> B^H(dt) -> S(-dt/2)
    rb = comb_1ex.canonicalize(comb_1ex.matrix_network(jnp.asarray(o_mat)), exact='e0')
    ab = [arm_ops.initial_arms((site_dims[s],), 1, init_vec=lms[s].dual_init_vec)[0] for s in range(2)]
    rb = prop(rb, -0.5 * dt, 0, cap, exact='e0')
    for s in range(2):
        if s:
            rb[s - 1], rb[s] = comb_1ex.shift_right(rb[s - 1], rb[s], exact='e0', prefix_sites=s)
        ex_b = 'e0' if lms[s].dual_trace_vec is None else lms[s].dual_trace_vec
        rb[s], ab[s], _, _ = comb_1ex.update_arm(rb[s], ab[s], gb_t[s], cap, exact=ex_b)
    rb = prop(rb, -0.5 * dt, 1, cap, exact='e0')

    # Pair dual arm against primal initial state scaled by exp(log_scale)
    vac_rows = []
    for s in range(2):
        lm = lms[s]
        d_s = site_dims[s][0]
        v0 = jnp.zeros((d_s,), dtype=jnp.float64).at[0].set(1.0) if lm.init_vec is None else lm.init_vec[0]
        vac_rows.append(jnp.exp(lm.log_scale(1)) * v0)
    o_b = np.asarray(comb_1ex.contract_matrix(comb_1ex.output_frame(rb, ab, vac_rows)))
    rhs = float(np.real(np.trace(o_b.conj().T @ rho0)))
    assert abs(lhs - rhs) < 1e-13, f'{basis}: lhs={lhs}, rhs={rhs}, diff={abs(lhs - rhs):.3e}'


@pytest.mark.parametrize('basis,degree', [
    ('bargmann', 4), ('wh', 4), ('fock', 4),
])
def test_1step_exact_adjoint_duality_comb_multi(basis, degree):
    """Exact 1-step & 2-step adjoint duality in `comb_multi` across all 3 bases."""
    h = np.array([[0.0, 75.0], [75.0, 130.0]], dtype=np.float64)
    b = [
        dict(freq=[140.0], rate=[30.0], hr=[0.09], temp=[150.0]),
        dict(freq=[220.0], rate=[15.0], hr=[0.06], temp=[77.0]),
    ]
    prep = comb_multi.prepare_propagator(h, b, 3.0, degree=degree, basis=basis)
    vac_r = comb_multi.vacuum_network(2)
    vac_a = [
        arm_ops.initial_arms((dims,), 1, init_vec=lm.init_vec, stacked=True)[0]
        for dims, lm in zip(prep['site_dims'], prep['leg_metrics'])
    ]
    vac_a_bwd = [
        arm_ops.initial_arms((dims,), 1, init_vec=lm.dual_init_vec, stacked=True)[0]
        for dims, lm in zip(prep['site_dims'], prep['leg_metrics'])
    ]
    rho0 = comb_multi.kick_ket(vac_r, np.array([0.8, -0.5 + 0.3j]), create=True)
    o0 = comb_multi.kick_ket(vac_r, np.array([0.4 + 0.2j, 0.9]), create=True)
    for n_steps in (1, 2):
        rf, af = comb_multi.evolve_state(
            rho0, vac_a, h, b, n_steps, 3.0, degree=degree, arm_rank=32, back_rank=32,
            k_exp=16, krylov_dim=12, adjoint=False, prebuilt=prep, basis=basis,
        )
        rb, ab = comb_multi.evolve_state(
            o0, vac_a_bwd, h, b, n_steps, 3.0, degree=degree, arm_rank=32, back_rank=32,
            k_exp=16, krylov_dim=12, adjoint=True, prebuilt=prep, basis=basis,
        )
        lhs = complex(comb_multi.comb_inner(o0, vac_a_bwd, rf, af, pair_mats=prep['pair_mats'], log_scales=prep['log_scales']))
        rhs = complex(comb_multi.comb_inner(rb, ab, rho0, vac_a, pair_mats=prep['pair_mats'], log_scales=prep['log_scales']))
        assert abs(lhs - rhs) < 1e-12, f'{basis} n_steps={n_steps}: {lhs} vs {rhs} (diff={abs(lhs - rhs):.3e})'


@pytest.mark.parametrize('basis,degree', [
    ('bargmann', 4), ('wh', 4), ('fock', 4),
])
@pytest.mark.parametrize('n_substeps', [1, 2, 3])
def test_1step_exact_adjoint_duality_comb_pauli_gaussian(basis, degree, n_substeps):
    """Exact 1-step & staggered-boundary duality in `comb_pauli` across all 3 bases and `n_substeps=1,2,3`."""
    sub_half, sub_full = comb_pauli.strang_substeps(n_substeps, has_bath=True)
    assert sub_full == 2 * sub_half
    n_sites, dt = 2, 2.0
    mpo_f = comb_pauli.build_superradiance_mpo(n_sites, 0.02, detunings=[-0.03, 0.04], j_coll=0.015, adjoint=False)
    mpo_a = comb_pauli.build_superradiance_mpo(n_sites, 0.02, detunings=[-0.03, 0.04], j_coll=0.015, adjoint=True)
    b = dict(freq=[150.0], rate=[30.0], hr=[0.07], temp=[100.0])
    raw_baths, shared = bath.normalize_bath(b, n_sites)
    params = [bath.bath_parameters(r) for r in raw_baths]
    lms = bath.metric(basis, params, shared, degree, n_sites=n_sites)
    gf = tuple(tuple(g[k] for k in range(g.shape[0])) for g in bath.step_gates(basis, params, shared, dt, degree, n_sites=n_sites, adjoint=False, metrics=lms))
    gb = tuple(tuple(g[k] for k in range(g.shape[0])) for g in bath.step_gates(basis, params, shared, dt, degree, n_sites=n_sites, adjoint=True, metrics=lms))
    site_dims = tuple(tuple(g.shape[-1] for g in sg) for sg in gf)
    cap = 32
    alpha = comb_pauli.pauli_alpha(n_sites)

    rho0 = comb_pauli.canonicalize(comb_pauli.all_excited_roots(n_sites), exact='e0')
    obs0 = comb_pauli.canonicalize(comb_pauli.collective_intensity_roots(n_sites), exact='e0')
    af = arm_ops.initial_arms(site_dims, n_sites, init_vec=lms[0].init_vec)
    ab = arm_ops.initial_arms(site_dims, n_sites, init_vec=lms[0].dual_init_vec)
    ex_f = 'e0' if lms[0].trace_vec is None else lms[0].trace_vec
    ex_b = 'e0' if lms[0].dual_trace_vec is None else lms[0].dual_trace_vec

    # Forward full step: S_{sub_half}(dt/2) -> B(dt) -> S_{sub_half}(dt/2)
    rf = comb_pauli.apply_tdvp(rho0, mpo_f, 0.5 * dt, 0, cap=cap, k_exp=8, krylov_dim=12, n_substeps=sub_half)
    rf_t, af_t, _, lts_f = comb_pauli._arm_sweep_trace(
        tuple(rf), tuple(af), None, gf, None, cap, (ex_f,) * n_sites, 'e0',
        alpha=alpha, leg_metrics=tuple(lms),
    )
    rf_end = comb_pauli.apply_tdvp(list(rf_t), mpo_f, 0.5 * dt, n_sites - 1, cap=cap, k_exp=8, krylov_dim=12, n_substeps=sub_half)
    lhs = float(comb_pauli.inner_product_frames(comb_pauli.vacuum_frame(obs0), comb_pauli.vacuum_frame(rf_end, lts_f)))

    # Backward full step: S^H_{sub_half}(dt/2) -> B^H(dt) -> S^H_{sub_half}(dt/2)
    rb = comb_pauli.apply_tdvp(obs0, mpo_a, 0.5 * dt, 0, cap=cap, k_exp=8, krylov_dim=12, n_substeps=sub_half)
    rb_t, ab_t, _, _ = comb_pauli._arm_sweep_trace(
        tuple(rb), tuple(ab), None, gb, None, cap, (ex_b,) * n_sites, 'e0', alpha=1.0,
    )
    rb_end = comb_pauli.apply_tdvp(list(rb_t), mpo_a, 0.5 * dt, n_sites - 1, cap=cap, k_exp=8, krylov_dim=12, n_substeps=sub_half)

    # Contract dual arm against primal initial state scaled by exp(log_scale)
    lm = lms[0]
    d_loc = site_dims[0][0]
    v0 = jnp.zeros((d_loc,), dtype=jnp.float64).at[0].set(1.0) if lm.init_vec is None else lm.init_vec[0]
    row = jnp.exp(lm.log_scale(1)) * v0
    obs_frame_bwd = tuple(
        jnp.einsum('lpib,i->lpb', rb_end[s], arm_ops.contract_arm(ab_t[s], (row,)))
        for s in range(n_sites)
    )
    rhs = float(comb_pauli.inner_product_frames(obs_frame_bwd, comb_pauli.vacuum_frame(rho0)))
    assert abs(lhs - rhs) < 1e-12, f'{basis} n_sub={n_substeps}: lhs={lhs}, rhs={rhs}, diff={abs(lhs - rhs):.3e}'


@pytest.mark.parametrize('n_substeps', [1, 2, 3])
def test_1step_exact_adjoint_duality_comb_pauli_coupled(n_substeps):
    """Exact 1-step Strang adjoint duality for `comb_pauli` coupled bosonic bath across `n_substeps=1,2,3`."""
    sub_half, _ = comb_pauli.strang_substeps(n_substeps, has_bath=True)
    n_sites, dt = 2, 0.15
    mpo_f = comb_pauli.build_ising_mpo(n_sites, 0.6, 0.5, h_z=0.2, adjoint=False)
    mpo_a = comb_pauli.build_ising_mpo(n_sites, 0.6, 0.5, h_z=0.2, adjoint=True)
    omega = np.array([[0.8, 0.15], [0.15, 1.2]], dtype=np.complex128)
    ell = np.array([[0.25, 0.3]], dtype=np.complex128)
    gamma = ell.conj().T @ ell
    c_vec = np.array([0.2, -0.1], dtype=np.complex128)
    built = bath.build_coupled_mpos(omega, gamma, c_vec, (2, 2), eig_vals=(-1.0, +1.0))
    forward, adjoint = arm_ops.coupled_steps(built, dt)

    rho0 = comb_pauli.canonicalize(comb_pauli.all_polarized_roots(n_sites), exact='e0')
    obs0 = comb_pauli.canonicalize(comb_pauli.nn_sz_sz_roots(n_sites), exact='e0')
    cap = 16
    alpha = comb_pauli.pauli_alpha(n_sites)

    # Forward
    rf = comb_pauli.apply_tdvp(rho0, mpo_f, 0.5 * dt, 0, cap=cap, k_exp=8, krylov_dim=12, n_substeps=sub_half)
    af = [tuple(v[None, :, None] for v in built['v_vac']) for _ in range(n_sites)]
    lts_f = [jnp.asarray(0.0, dtype=jnp.float64)] * n_sites
    for s in range(n_sites):
        if s:
            rf[s - 1], rf[s] = comb_pauli.shift_right(rf[s - 1], rf[s], exact='e0')
        rf[s], af[s], _, lts_f[s] = comb_pauli.update_coupled_arm(
            rf[s], af[s], forward, built['t_vecs'], cap=cap, tdvp_cap=cap, krylov_dim=14, alpha=alpha,
        )
    rf = comb_pauli.apply_tdvp(rf, mpo_f, 0.5 * dt, n_sites - 1, cap=cap, k_exp=8, krylov_dim=12, n_substeps=sub_half)
    lhs = float(comb_pauli.inner_product_frames(comb_pauli.vacuum_frame(obs0), comb_pauli.vacuum_frame(rf, tuple(lts_f))))

    # Backward
    rb = comb_pauli.apply_tdvp(obs0, mpo_a, 0.5 * dt, 0, cap=cap, k_exp=8, krylov_dim=12, n_substeps=sub_half)
    ab = [tuple(e[None, :, None] for e in built['e_ids']) for _ in range(n_sites)]
    for s in range(n_sites):
        if s:
            rb[s - 1], rb[s] = comb_pauli.shift_right(rb[s - 1], rb[s], exact='e0')
        rb[s], ab[s], _, _ = comb_pauli.update_coupled_arm(
            rb[s], ab[s], adjoint, built['adj_t_vecs'], cap=cap, tdvp_cap=cap, krylov_dim=14, alpha=1.0,
        )
    rb = comb_pauli.apply_tdvp(rb, mpo_a, 0.5 * dt, n_sites - 1, cap=cap, k_exp=8, krylov_dim=12, n_substeps=sub_half)
    scale_prod = float(np.prod(built['scales']))
    obs_frame_bwd = tuple(
        jnp.einsum('lpib,i->lpb', rb[s], scale_prod * arm_ops.contract_arm(ab[s], built['v_vac']))
        for s in range(n_sites)
    )
    rhs = float(comb_pauli.inner_product_frames(obs_frame_bwd, comb_pauli.vacuum_frame(rho0)))
    assert abs(lhs - rhs) < 1e-12, f'coupled n_sub={n_substeps}: lhs={lhs}, rhs={rhs}, diff={abs(lhs - rhs):.3e}'


# ---------------------------------------------------------------------------
# 2. Long-chain scale invariance (M=100 fock/wh di=0,1 & N=160 Pauli)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('basis,degree', [('fock', 5), ('wh', 8)])
def test_long_chain_m100_scale_invariance_di0_and_di1(basis, degree):
    """M=100 thermal bath modes stay O(1) at every bond for both di=0 and di=1 (no nb^M or ||c_th||^M drift)."""
    m_modes = 100
    freqs = np.linspace(40.0, 1500.0, m_modes)
    rates = np.full(m_modes, 40.0)
    hrs = np.full(m_modes, 0.01)
    temps = np.full(m_modes, 300.0)
    params = bath.bath_parameters(jnp.asarray([freqs, rates, hrs, temps], dtype=jnp.float64))
    h2 = jnp.asarray([[0.0, 70.0], [70.0, 120.0]], dtype=jnp.float64)
    rho0 = jnp.diag(jnp.asarray([1.0, 0.0], dtype=jnp.complex128))

    step = comb_1ex.bind_backbone(comb_1ex.make_tdvp_propagator(h2))
    metrics = bath.metric(basis, [params], True, degree, n_sites=2)
    for adjoint in (True, False):
        gates = bath.step_gates(basis, [params], True, 4.0, degree, n_sites=2, adjoint=adjoint, metrics=metrics)
        fut = comb_1ex.build_future(
            gates, metrics, step, 4.0,
            observables=(comb_1ex.shadow_observables(2, 1, seed=0) if adjoint else [comb_1ex.matrix_network(rho0)]),
            max_lags=3, stop_tol=0.0, dual_arm_rank=4, dual_back_rank=4, bundle_rank=4,
            basis=basis, adjoint=adjoint,
        )
        _, heads = fut['bundles'][0]
        for idx in (0, 50, m_modes - 1):
            nrm = float(jnp.linalg.norm(heads[idx]))
            assert np.isfinite(nrm) and 1e-3 < nrm < 1e3, (
                f'{basis} adjoint={adjoint} bond {idx}: head norm={nrm:.3e}'
            )


@pytest.mark.parametrize('n_sites', [64, 160])
def test_long_chain_pauli_compress_backbone_z_string_finite(n_sites):
    r"""`comb_pauli.compress_backbone` on Z^{\otimes N} stays finite and O(1) at N=64 and N=160."""
    pm = comb_pauli.pauli_metric(n_sites)
    z_core = jnp.zeros((1, 1, 4, 1, 1), dtype=jnp.float64).at[0, 0, 3, 0, 0].set(1.0)
    proj = [z_core for _ in range(n_sites)]
    bt_t, bh_t = comb_pauli.compress_backbone(proj, cap=4, seed=0, metric=pm, adjoint_guide=False)
    for s in (1, n_sites // 2, n_sites - 1):
        assert jnp.all(jnp.isfinite(bt_t[s])) and jnp.all(jnp.isfinite(bh_t[s]))
        h_nrm = float(jnp.linalg.norm(bh_t[s]))
        assert 1e-3 < h_nrm < 1e3, f'N={n_sites} site={s}: head norm={h_nrm:.3e}'


# ---------------------------------------------------------------------------
# 3. Gauge, constant, zero-signal, JIT duplicate, save_steps, and API guards
# ---------------------------------------------------------------------------

def test_pauli_global_identity_stripping_invariance():
    """Adding `+4 I` to a Pauli observable does not change stripped samples or `solve_manybody` trajectory."""
    n_sites = 4
    zz = comb_pauli.nn_sz_sz_roots(n_sites)
    # Build ZZ + 4 * I^{\otimes N}
    zz_plus_4i = []
    for s, r in enumerate(zz):
        bl, dp, ba, br = r.shape
        if s == 0:
            ext = jnp.zeros((bl, dp, ba, br + 1)).at[:, :, :, :br].set(r).at[0, 0, 0, br].set(4.0)
        elif s == n_sites - 1:
            ext = jnp.zeros((bl + 1, dp, ba, br)).at[:bl, :, :, :].set(r).at[bl, 0, 0, 0].set(1.0)
        else:
            ext = jnp.zeros((bl + 1, dp, ba, br + 1)).at[:bl, :, :, :br].set(r).at[bl, 0, 0, br].set(1.0)
        zz_plus_4i.append(ext)

    stripped = comb_pauli.strip_global_identity(zz_plus_4i)
    assert abs(float(comb_pauli.trace_frame(comb_pauli.vacuum_frame(stripped)))) < 1e-13
    nrm_orig = float(comb_pauli.inner_product_frames(comb_pauli.vacuum_frame(zz), comb_pauli.vacuum_frame(zz)))
    nrm_str = float(comb_pauli.inner_product_frames(comb_pauli.vacuum_frame(stripped), comb_pauli.vacuum_frame(stripped)))
    cross = float(comb_pauli.inner_product_frames(comb_pauli.vacuum_frame(zz), comb_pauli.vacuum_frame(stripped)))
    assert abs(nrm_str - nrm_orig) < 1e-12 and abs(cross - nrm_orig) < 1e-12

    # Representation invariance: minimal span(S, e0) canonicalize is idempotent & invariant under ZZ vs ZZ+4I-4I (even k_exp=0)
    c_zz = comb_pauli.canonicalize(zz, cap=6, exact='e0')
    c_zz2 = comb_pauli.canonicalize(c_zz, cap=6, exact='e0')
    c_str = comb_pauli.canonicalize(stripped, cap=6, exact='e0')
    # Compare in the physical suffix basis. A local right bond can change gauge.
    frames = [np.ones((1, 1)) for _ in range(3)]
    for s in reversed(range(1, n_sites)):
        for k, roots in enumerate((c_zz, c_zz2, c_str)):
            core = np.asarray(roots[s])
            frames[k] = (core @ frames[k]).reshape(core.shape[0], -1)
        q1, q2, q3 = frames
        assert np.linalg.norm(q1.T @ q1 - q2.T @ q2) < 1e-14
        assert np.linalg.norm(q1.T @ q1 - q3.T @ q3) < 1e-14

    mpo_f = comb_pauli.build_superradiance_mpo(n_sites, 0.02, adjoint=False)
    mpo_a = comb_pauli.build_superradiance_mpo(n_sites, 0.02, adjoint=True)
    r_step1 = comb_pauli.apply_tdvp(c_zz, mpo_a, 4.0, 0, 6, k_exp=0, exact='e0')
    r_step2 = comb_pauli.apply_tdvp(c_str, mpo_a, 4.0, 0, 6, k_exp=0, exact='e0')
    f1, f2 = comb_pauli.vacuum_frame(r_step1), comb_pauli.vacuum_frame(r_step2)
    def coefficients(frame):
        state = frame[0][0]
        for core in frame[1:]:
            state = np.tensordot(state, core, axes=(-1, 0))
        return state

    assert np.linalg.norm(coefficients(f1) - coefficients(f2)) < 1e-13
    init = comb_pauli.all_excited_roots(n_sites)
    kw = dict(t_max=12.0, step=4.0, observe=comb_pauli.observe_superradiance,
              back_rank=4, observability='full', dual_back_rank=6, backbone_bundle_rank=6, max_lags=4)
    _, (_, _, nex1, ldl1), _ = solve_manybody(mpo_f, mpo_a, init, observables=[zz], **kw)
    _, (_, _, nex2, ldl2), _ = solve_manybody(mpo_f, mpo_a, init, observables=[zz_plus_4i], **kw)
    assert float(np.max(np.abs(nex1 - nex2))) < 1e-12
    assert float(np.max(np.abs(ldl1 - ldl2))) < 1e-12


def test_bt_cut_zero_signal_rotation_and_jit_duplicate_exact():
    """Zero-signal orthogonal rotation is not amplified by `_weighted_frame`, and JIT duplicate exact matches eager."""
    rng = np.random.default_rng(17)
    u_rot, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    u_rot = jnp.asarray(u_rot)
    # Signal lives purely in columns 0..2; weight lives purely in columns 3..5 => M W^H == 0 exactly.
    m_base = jnp.zeros((4, 6), dtype=jnp.float64).at[:, :3].set(jnp.asarray(rng.standard_normal((4, 3))))
    w_base = jnp.zeros((3, 6), dtype=jnp.float64).at[:, 3:].set(jnp.asarray(rng.standard_normal((3, 3))))
    m_rot = m_base @ u_rot.T
    w_rot = w_base @ u_rot.T
    l_unw, q_unw = bt.cut(m_rot, cap=2, exact=None, weight=None)
    l_wt, q_wt = bt.cut(m_rot, cap=2, exact=None, weight=w_rot)
    assert float(jnp.linalg.norm(l_wt @ q_wt - l_unw @ q_unw)) < 1e-12

    # Duplicate exact rows under jax.jit match eager mode
    m_dup = jnp.diag(jnp.asarray([4.0, 0.0, 3.0], dtype=jnp.float64))
    ex_dup = jnp.asarray([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=jnp.float64)
    cut_jit = jax.jit(bt.cut, static_argnames=('cap', 'pad'))
    lj, qj = cut_jit(m_dup, 2, exact=ex_dup, pad=True)
    assert float(jnp.linalg.norm(qj @ qj.conj().T - jnp.eye(2))) < 1e-13
    assert float(jnp.linalg.norm(lj @ qj - m_dup)) < 1e-13


def test_2des_save_steps_invariance_and_wh_odd_degree_guard():
    """Saving extra t2 slices does not perturb `solve_2des`, and odd WH degree is rejected in 2DES."""
    h = np.array([[0.0, 80.0], [80.0, 140.0]], dtype=np.float64)
    b = dict(freq=[160.0], rate=[35.0], hr=[0.09], temp=[300.0])
    mu = np.array([1.0, 0.6])
    for bs in (1, 4):
        _, _, _, rt_end, _ = solve_2des(
            h, b, mu, 2, 3, 2, 2.0, degree=4, arm_rank=8, back_rank=8,
            observability='trace_only', t2_save=[3], t1_batch_size=bs,
        )
        _, _, _, rt_all, _ = solve_2des(
            h, b, mu, 2, 3, 2, 2.0, degree=4, arm_rank=8, back_rank=8,
            observability='trace_only', t2_save=[0, 1, 2, 3], t1_batch_size=bs,
        )
        _, _, _, r_end, _ = solve_2des(
            h, b, mu, 2, 3, 2, 2.0, degree=4, arm_rank=8, back_rank=8,
            observability='full', dual_iters=0, t2_save=[3], t1_batch_size=bs,
        )
        _, _, _, r_all, _ = solve_2des(
            h, b, mu, 2, 3, 2, 2.0, degree=4, arm_rank=8, back_rank=8,
            observability='full', dual_iters=0, t2_save=[0, 1, 2, 3], t1_batch_size=bs,
        )
        for k in r_end:
            assert float(np.max(np.abs(rt_end[k][:, 0, :] - rt_all[k][:, 3, :]))) == 0.0
            assert float(np.max(np.abs(r_end[k][:, 0, :] - r_all[k][:, 3, :]))) < 1e-13

    with pytest.raises(ValueError, match='even degree'):
        linear_absorption(h, b, mu, 1, 2.0, degree=5, basis='wh')
    with pytest.raises(ValueError, match='even degree'):
        solve_2des(h, b, mu, 1, 1, 1, 2.0, degree=5, basis='wh')
    with pytest.raises(ValueError, match='bargmann'):
        solve_2des(h, b, mu, 1, 1, 1, 2.0, degree=4, basis='wh_anchored')


def test_bath_design_near_vacuum_consistency_and_esprit_signature():
    """Near-vacuum `fit_unified_thermal_cptp` reports exact loss & cleared `u_gauge` for its returned model."""
    import inspect
    assert 'svd_oversample' not in inspect.signature(bath_design.esprit_rational).parameters

    ws = np.linspace(0.05, 5.0, 200)
    sw = 0.25 * ws * np.exp(-ws)
    ts = np.linspace(0.0, 6.0, 61)
    temp = 1e-3  # near-zero temperature -> n_bars ~ 0 triggers KYP near-vacuum branch
    c_target = np.array([np.trapezoid(sw * np.exp(-1j * ws * t), ws) / np.pi for t in ts])
    res = bath_design.fit_unified_thermal_cptp(
        ts, c_target, 2, ws_spec=ws, sw_target=sw, temp=temp,
        spec_weight=0.5, kms_weight=0.0, comp_weight=0.0, maxiter=5,
    )
    assert float(np.linalg.norm(res['gamma_up'])) == 0.0
    assert res['u_gauge'] is None
    c_ret = bath_design.bath_bcf(res['omega'], res['gamma_dn'], res['c'], ts)
    c_scale = float(np.max(np.abs(c_target)))
    sw_scale = float(np.max(np.abs(sw)))
    sw_ret = bath_design.bath_spectrum(res['omega'], res['gamma_dn'], res['c'], ws)
    expected_loss = (
        float(np.mean(np.abs(c_ret - c_target) ** 2) / (c_scale ** 2))
        + 0.5 * float(np.mean(((sw_ret - sw) / sw_scale) ** 2))
    )
    assert abs(res['loss'] - expected_loss) < 1e-12


# ---------------------------------------------------------------------------
# 4. Optical target, cross-peak R2/R3, complex dipole, and SO(3) rotation parity
# ---------------------------------------------------------------------------

def test_2des_cross_peak_r2_r3_complex_dipoles_and_so3_rotation():
    """Cross-peak R2 & ESA-only R3 build valid t1 targets and match exact dense oracle; complex dipoles & SO(3) hold."""
    from tests.test_spectroscopy import _fock_oracle_3site

    h = np.array([[0.0, 85.0], [85.0, 140.0]], dtype=np.float64)
    b = dict(freq=[180.0], rate=[40.0], hr=[0.09], temp=[300.0])
    # Orthogonal pump (site 0) and probe (site 1) dipoles -> pure cross-peak
    dips = (np.array([1.0, 0.0]), np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([0.0, 1.0]))
    dt, n1, n2, n3 = 2.0, 2, 1, 2
    _, r_ref = _fock_oracle_3site(h, b, dips, np.arange(n1 + 1) * dt, np.arange(n2 + 1) * dt, np.arange(n3 + 1) * dt, n_fock=6)

    # Cross-peak R2-only and ESA-only R3-only match exact oracle (amplitude & phase) and scalar == batch
    for pws in (('R2',), ('R3',)):
        _, _, _, r1, _ = solve_2des(
            h, b, dips, n1, n2, n3, dt, frame_freq=0.0, degree=6, arm_rank=12, back_rank=12,
            observability='full', dual_iters=1, pathways=pws, t1_batch_size=1,
        )
        _, _, _, r4, _ = solve_2des(
            h, b, dips, n1, n2, n3, dt, frame_freq=0.0, degree=6, arm_rank=12, back_rank=12,
            observability='full', dual_iters=1, pathways=pws, t1_batch_size=4,
        )
        k = pws[0]
        assert float(np.max(np.abs(r1[k] - r_ref[k]))) < 1e-3, f'cross-peak {k} err vs oracle'
        assert float(np.max(np.abs(r1[k] - r4[k]))) < 1e-12, f'cross-peak {k} scalar vs batch'

    # Complex dipoles `i * vecs` match `vecs` in isotropic_linear & isotropic_2des, and nonzero-time SO(3) invariance holds
    vecs = np.array([[1.0, 0.25, -0.35], [-0.3, 0.85, 0.5]], dtype=np.float64)
    _, c_re, _ = isotropic_linear(h, b, vecs, 2, 2.0, degree=4, arm_rank=8, back_rank=8, observability='trace_only')
    _, c_im, _ = isotropic_linear(h, b, 1j * vecs, 2, 2.0, degree=4, arm_rank=8, back_rank=8, observability='trace_only')
    assert float(np.max(np.abs(c_re - c_im))) < 1e-12

    # Nonzero-time SO(3) rotational invariance on a random proper rotation R in SO(3)
    rng = np.random.default_rng(123)
    q_rot, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    if np.linalg.det(q_rot) < 0:
        q_rot[:, 0] *= -1.0
    vecs_rot = vecs @ q_rot.T
    kw_iso = dict(degree=4, arm_rank=8, back_rank=8, observability='trace_only')
    for pol in ('parallel', 'magic_angle', 'cross'):
        _, _, _, r_re, _ = isotropic_2des(h, b, vecs, 1, 1, 1, 2.0, polarization=pol, **kw_iso)
        _, _, _, r_im, _ = isotropic_2des(h, b, 1j * vecs, 1, 1, 1, 2.0, polarization=pol, **kw_iso)
        _, _, _, r_rt, _ = isotropic_2des(h, b, vecs_rot, 1, 1, 1, 2.0, polarization=pol, **kw_iso)
        for k in r_re:
            assert float(np.max(np.abs(r_re[k] - r_im[k]))) < 1e-11, f'complex dipole mismatch {pol} {k}'
            assert float(np.max(np.abs(r_re[k] - r_rt[k]))) < 1e-11, f'SO(3) mismatch {pol} {k}'


# ---------------------------------------------------------------------------
# 5. Exact vs randomized square-root offline compression tests
# ---------------------------------------------------------------------------

def test_sketch_basis_sqrt_svd_exact_and_randomized():
    """Exact square-root SVD resolves sigma=1e-11 without X^H X squaring; randomized path bounds excess error."""
    rng = np.random.default_rng(77)
    u_q, _ = np.linalg.qr(rng.standard_normal((12, 12)))
    v_q, _ = np.linalg.qr(rng.standard_normal((20, 12)))
    s_vals = np.array([1.0, 1e-5, 1e-11, 1e-13] + [0.0] * 8)
    x_mat = (u_q * s_vals[None, :]) @ v_q.T
    # Pack as (terms=3, bond=4, cols=20) with identity left_gram
    tails = jnp.asarray(x_mat.reshape(3, 4, 20))
    lg = jnp.broadcast_to(jnp.eye(4, dtype=jnp.float64), (3, 4, 4))

    # Exact path recovers sigma=1e-11 (impossible with X^H X normal equations in float64)
    basis_ex, head_ex, _ = bt.sketch_basis(tails, lg, cap=3, exact=True)
    res_ex = float(np.linalg.norm(x_mat - (x_mat @ np.asarray(basis_ex).T) @ np.asarray(basis_ex), ord=2))
    assert abs(res_ex - 1e-13) < 1e-14
    assert abs(float(head_ex[2, 2]) - 1e-11) < 1e-14

    # Randomized path on a larger smooth-spectrum matrix achieves near-optimal spectral residual
    u_big, _ = np.linalg.qr(rng.standard_normal((60, 60)))
    v_big, _ = np.linalg.qr(rng.standard_normal((80, 60)))
    sv_big = np.geomspace(1.0, 1e-8, 60)
    x_big = (u_big * sv_big[None, :]) @ v_big.T
    tails_b = jnp.asarray(x_big.reshape(10, 6, 80))
    lg_b = jnp.broadcast_to(jnp.eye(6, dtype=jnp.float64), (10, 6, 6))
    basis_rnd, _, _ = bt.sketch_basis(tails_b, lg_b, cap=12, key=jax.random.key(0), exact=False)
    res_rnd = float(np.linalg.norm(x_big - (x_big @ np.asarray(basis_rnd).T) @ np.asarray(basis_rnd), ord=2))
    assert res_rnd < 5.0 * sv_big[12]


# ---------------------------------------------------------------------------
# 6. Section 1E first-principles invariants (pure BT, lexicographic cut, partial-trace grams, ESPRIT)
# ---------------------------------------------------------------------------

def test_no_guard_ratio_late_peaking_decay():
    """`guard_ratio` is removed: growing/late-peaking dual observables sample full `max_lags` without early stop."""
    import inspect
    assert 'guard_ratio' not in inspect.signature(comb_1ex.build_future).parameters
    assert 'guard_ratio' not in inspect.signature(comb_pauli.build_future).parameters

    # N=6 decaying spins with O = |g><g|^{\otimes 6}: traceless norm peaks late, never cut short by a growth guard.
    n_sites = 6
    mpo_a = comb_pauli.build_superradiance_mpo(n_sites, 0.0, gamma_loc=0.15, adjoint=True)
    v_pg = jnp.asarray([0.5, 0.0, 0.0, -0.5], dtype=jnp.float64).reshape(1, 4, 1, 1)
    obs_pg = [v_pg for _ in range(n_sites)]
    fut = comb_pauli.build_future(
        n_sites, mpo_a, None, True, 1.0, observables=[obs_pg],
        max_lags=12, stop_tol=0.0, dual_back_rank=6, backbone_bundle_rank=6,
        arm_bt=False, backbone_bt=True,
    )
    assert fut['info']['lags_used'] == [12]


def test_pauli_common_scalar_observable_rotation_invariance():
    """Pauli `build_future` uses one Frobenius scalar & shared stopping horizon -> exact O(K) invariance."""
    n_sites = 2
    mpo_a = comb_pauli.build_superradiance_mpo(
        n_sites, 0.02, detunings=[-0.04, 0.05], j_coll=0.015, gamma_deph=0.35, adjoint=True,
    )
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    o1 = comb_pauli.sum_local_observable_roots(n_sites, 2.0 * sx)
    o2 = comb_pauli.sum_local_observable_roots(n_sites, sz)
    o1_rot = comb_pauli.sum_local_observable_roots(n_sites, (2.0 * sx + sz) / np.sqrt(2.0))
    o2_rot = comb_pauli.sum_local_observable_roots(n_sites, (2.0 * sx - sz) / np.sqrt(2.0))

    b = dict(freq=[150.0], rate=[35.0], hr=[0.08], temp=[150.0])
    raw_baths, shared = bath.normalize_bath(b, n_sites)
    params = [bath.bath_parameters(r) for r in raw_baths]
    for stop_tol in (0.0, 2e-3):
        kw = dict(degree=4, max_lags=8, stop_tol=stop_tol, dual_arm_rank=16, dual_back_rank=32,
                  bundle_rank=16, backbone_bundle_rank=16, seed=0)
        f_orig = comb_pauli.build_future(n_sites, mpo_a, params, shared, 2.0, observables=[o1, o2], **kw)
        f_rot = comb_pauli.build_future(n_sites, mpo_a, params, shared, 2.0, observables=[o1_rot, o2_rot], **kw)
        assert f_orig['info']['lags_used'] == f_rot['info']['lags_used']
        for s in range(n_sites):
            t_o, h_o = f_orig['bundles'][s]
            t_r, h_r = f_rot['bundles'][s]
            m_o = h_o[0] @ t_o[0][:, :, 0]
            m_r = h_r[0] @ t_r[0][:, :, 0]
            assert float(jnp.max(jnp.abs(m_o.T @ m_o - m_r.T @ m_r))) < 1e-12


def test_bt_cut_lexicographic_no_reg():
    """`bt.cut` has no `reg` heuristic: strictly resolves observed span before nullspace tie-break."""
    import inspect
    assert not hasattr(bt, 'DEFAULT_REG')
    assert 'reg' not in inspect.signature(bt.cut).parameters
    m = jnp.diag(jnp.asarray([1.0, 1.0, 3.0], dtype=jnp.float64))
    w_small = jnp.diag(jnp.asarray([1.0, 1e-5, 0.0], dtype=jnp.float64))
    l_s, q_s = bt.cut(m, cap=2, exact=None, weight=w_small)
    assert float(jnp.linalg.norm((m - l_s @ q_s) @ w_small.T)) < 1e-14

    m2 = jnp.diag(jnp.asarray([1.0, 2.0, 3.0], dtype=jnp.float64))
    w_rk1 = jnp.diag(jnp.asarray([1.0, 0.0, 0.0], dtype=jnp.float64))
    l_t, q_t = bt.cut(m2, cap=2, exact=None, weight=w_rk1)
    assert float(jnp.linalg.norm((m2 - l_t @ q_t) @ w_rk1.T)) < 1e-14
    assert abs(float(jnp.linalg.norm(m2 - l_t @ q_t)) - 2.0) < 1e-13


def test_root_grams_exact_partial_trace_joint_excited_and_rotation():
    """Partial-trace `root_grams` weights pure joint |1> x |1> arm states as 1 (Issue #4) and is sibling-gauge invariant."""
    # 1. comb_1ex: pure |1> x |1> arm state on 2-site diagonal population |0><0|
    e1 = jnp.asarray([0.0, 1.0], dtype=jnp.float64).reshape(1, 2, 1)
    z2 = jnp.zeros((1, 2, 1), dtype=jnp.float64)
    r_1ex = [{(0, 3): e1, (0, 0): z2, (0, 1): z2.astype(jnp.complex128), (0, 2): z2.astype(jnp.complex128)},
             {(3, 3): e1, (0, 3): z2, (1, 3): z2.astype(jnp.complex128), (2, 3): z2.astype(jnp.complex128)}]
    g_1ex = comb_1ex.root_grams(r_1ex, pad_bond=2)
    for s in range(2):
        assert float(jnp.max(jnp.abs(g_1ex[s] - jnp.diag(jnp.asarray([0.0, 1.0]))))) < 1e-14

    # Sibling orthogonal rotation invariance (proves IdTr dual-anchor invariance)
    theta = 0.73
    rot = jnp.asarray([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=jnp.float64)
    r_1ex_rot = [r_1ex[0], {k: jnp.einsum('ij,ajb->aib', rot, v) for k, v in r_1ex[1].items()}]
    g_1ex_rot = comb_1ex.root_grams(r_1ex_rot, pad_bond=2)
    assert float(jnp.max(jnp.abs(g_1ex_rot[0] - g_1ex[0]))) < 1e-14

    # 2. comb_pauli: pure |1> x |1> arm state
    p1 = jnp.zeros((1, 4, 2, 1), dtype=jnp.float64).at[0, 3, 1, 0].set(1.0)
    g_pauli, _ = comb_pauli.root_grams([p1, p1], pad_bond=2)
    for s in range(2):
        assert float(jnp.max(jnp.abs(g_pauli[s] - jnp.diag(jnp.asarray([0.0, 1.0]))))) < 1e-14

    # 3. comb_multi: pure |1> x |1> arm state
    e1_c = e1.astype(jnp.complex128)
    r_multi = [{((0, 0), (1, 1)): e1_c}, {((1, 1), (1, 1)): e1_c}]
    g_multi = comb.sector_marginals(r_multi, 2, real=False)
    for s in range(2):
        assert float(jnp.max(jnp.abs(g_multi[s] - jnp.diag(jnp.asarray([0.0, 1.0]))))) < 1e-14


def test_esprit_rational_continuous_time_stability_bound():
    """`esprit_rational` preserves undamped modes (`gamma_min=0`) and enforces step-size-invariant `gamma_min`."""
    omega = 1.5
    for dt in (1.0, 0.1):
        ts = np.arange(80, dtype=np.float64) * dt
        c_undamped = np.exp(-1j * omega * ts)
        a0, _, _ = bath_design.esprit_rational(ts, c_undamped, 1)
        lam0 = complex(a0[0, 0])
        assert abs(lam0.real) < 1e-12 and abs(lam0.imag + omega) < 1e-12

        a_cap, _, _ = bath_design.esprit_rational(ts, c_undamped, 1, gamma_min=0.05)
        lam_cap = complex(a_cap[0, 0])
        assert abs(lam_cap.real + 0.05) < 1e-12 and abs(lam_cap.imag + omega) < 1e-12


def test_unified_dual_anchor_no_skip_zero_and_direct_backbone_overlap():
    """Verify #4/#5/#6/#7/#8: uniform dual S e_0 covector, direct arm_transfer, symmetric HS backbone, no preserve_vacuum, per-site metrics, and list sqrt heads."""
    import inspect
    assert 'skip_zero' not in inspect.signature(bt.compress_chain).parameters
    assert 'preserve_vacuum' not in inspect.signature(comb_pauli.update_arm).parameters

    # 1. #4: Native orthonormal (S=I) metrics & unit dual_trace_vec across all 3 Gaussian bases
    b_two = dict(freq=[150.0, 420.0], rate=[30.0, 25.0], hr=[0.08, 0.05], temp=[100.0, 100.0])
    params = [bath.bath_parameters(bath.normalize_bath(b_two, 1)[0][0])]
    lm_bg = bath.metric('bargmann', params, True, 4, n_sites=1)[0]
    assert lm_bg.is_ortho and lm_bg.init_vec is None and lm_bg.dual_init_vec is None and lm_bg.dual_trace_vec is None
    lm_wh = bath.metric('wh', params, True, 4, n_sites=1)[0]
    t_wh = bath.wh_trace_vector(4)
    assert lm_wh.is_ortho and lm_wh.init_vec is None and lm_wh.dual_trace_vec is None
    assert float(jnp.linalg.norm(lm_wh.dual_init_vec - t_wh / jnp.linalg.norm(t_wh))) < 1e-14
    lm_fk = bath.metric('fock', params, True, 4, n_sites=1)[0]
    assert lm_fk.is_ortho and lm_fk.dual_init_vec is None
    assert lm_fk.init_vec.shape == (2, 16) and lm_fk.dual_trace_vec.shape == (2, 16)
    assert float(jnp.max(jnp.abs(jnp.linalg.norm(lm_fk.dual_trace_vec, axis=-1) - 1.0))) < 1e-14
    assert float(jnp.max(jnp.abs(lm_fk.dual_trace_vec - lm_fk.init_vec))) < 1e-14
    with pytest.raises(ValueError, match='bargmann'):
        bath.metric('wh_anchored', params, True, 4, n_sites=1)

    # Nonzero arm_transfer[:, 0] is preserved verbatim in backbone_step_prep (no zeroing col 0)
    rng = np.random.default_rng(7)
    b_site = jnp.asarray(rng.standard_normal((2, 4, 3, 2)))
    h_site = jnp.eye(2, dtype=jnp.float64)
    arm_tr = jnp.asarray([[0.7, 0.2], [-0.4, 0.5], [0.9, -0.1]], dtype=jnp.float64)
    tb = jnp.eye(2, dtype=jnp.float64)
    rd, w = comb_pauli._backbone_step_prep(b_site, h_site, arm_tr, tb)
    assert float(jnp.max(jnp.abs(rd[:, :, 0, :] - jnp.einsum('lpuk,u->lpk', b_site, arm_tr[:, 0])))) < 1e-14
    assert float(jnp.linalg.norm(w)) > 0.0

    # 2. #5: comb_pauli.compress_backbone uses symmetric physical HS left & right (no N^k blowup from S^H)
    proj64 = [jnp.asarray(rng.standard_normal((3, 1 if s == 0 else 2, 4, 2, 1 if s == 3 else 2))) for s in range(4)]
    _, h_id = comb_pauli.compress_backbone(proj64, cap=4, seed=0, metric=None, exact=True)
    _, h_pm = comb_pauli.compress_backbone(proj64, cap=4, seed=0, metric=comb_pauli.pauli_metric(64), exact=True)
    for s in range(1, 4):
        assert float(jnp.max(jnp.abs(h_id[s] - h_pm[s]))) < 1e-13

    # 3. #6: comb_pauli.update_arm does not hard-overwrite I/Z vacuum when gate scales vacuum
    root0 = jnp.zeros((1, 4, 2, 1), dtype=jnp.float64).at[0, 0, 0, 0].set(1.0).at[0, 3, 0, 0].set(0.5)
    arm0 = (jnp.zeros((2, 2, 1), dtype=jnp.float64).at[0, 0, 0].set(1.0).at[1, 1, 0].set(1.0),)
    g_scale2 = (jnp.broadcast_to((2.0 * jnp.eye(2, dtype=jnp.complex128))[None], (4, 2, 2)),)
    new_r, _, _, _ = comb_pauli.update_arm(root0, arm0, g_scale2, cap=2, exact='e0', alpha=1.0)
    assert abs(float(new_r[0, 0, 0, 0]) - 2.0) < 1e-13 and abs(float(new_r[0, 3, 0, 0]) - 1.0) < 1e-13

    # 4. #7: Heterogeneous per-site baths in solve_manybody (fock per-site distinct mode counts & temps)
    mpo_f = comb_pauli.build_ising_mpo(2, 0.08, 0.05, adjoint=False)
    mpo_a = comb_pauli.build_ising_mpo(2, 0.08, 0.05, adjoint=True)
    rho0 = comb_pauli.all_polarized_roots(2, axis='z', sign=+1)
    obs = [comb_pauli.sum_sz_roots(2)]
    het_bath = [
        dict(freq=[150.0, 350.0], rate=[30.0, 25.0], hr=[0.06, 0.04], temp=[77.0, 77.0]),
        dict(freq=[220.0], rate=[40.0], hr=[0.08], temp=[300.0]),
    ]
    _, out_het, info_het = solve_manybody(
        mpo_f, mpo_a, rho0, 4.0, 2.0, bath=het_bath, observables=obs,
        degree=3, arm_rank=6, back_rank=8, dual_arm_rank=6, dual_back_rank=8,
        bundle_rank=8, backbone_bundle_rank=8, max_lags=4, basis='fock',
    )
    assert info_het['max_tr_err'] < 1e-12 and np.all(np.isfinite(out_het))

    # 5. #8: Unified thin-QR L1 heads: no `chain_heads`, zero squaring (1e-11), exact randomized head, arm==backbone marginal
    assert 'head_mode' not in inspect.signature(bt.compress_chain).parameters
    assert not hasattr(bt, 'chain_heads')
    sig = 1e-11
    c_1 = [jnp.asarray((np.diag([1.0, sig]) @ np.array([[1.0, 1.0], [-1.0, 1.0]]) / np.sqrt(2.0))[:, None, :, None])]
    _, heads_1, _ = bt.compress_chain(c_1, jnp.ones((2, 1, 1)), cap=2, exact=True)
    svs_1 = jnp.linalg.svd(heads_1[0], compute_uv=False)
    assert abs(float(svs_1[0]) - 1.0) < 1e-13 and abs(float(svs_1[1]) - sig) < 0.1 * sig
    c_list = [
        jnp.zeros((2, 1, 2, 1), dtype=jnp.float64).at[0, 0, 0, 0].set(1.0).at[1, 0, 0, 0].set(1.0),
        jnp.zeros((2, 1, 2, 1), dtype=jnp.float64).at[0, 0, 0, 0].set(1.0).at[1, 0, 1, 0].set(sig),
    ]
    g_list = jnp.ones((2, 1, 1), dtype=jnp.float64)
    _, heads_l, _ = bt.compress_chain(c_list, g_list, cap=2, exact=True)
    svs_l = jnp.linalg.svd(heads_l[1], compute_uv=False)
    assert abs(float(svs_l[1] / svs_l[0]) - sig) < 0.1 * sig

    # Exact randomized head (head^H head == overlap^H G overlap) and arm==backbone marginal equivalence
    rng_h = np.random.default_rng(21)
    u_h = np.linalg.qr(rng_h.normal(size=(280, 280)))[0]
    v_h = np.linalg.qr(rng_h.normal(size=(300, 280)))[0]
    s_h = np.r_[np.linspace(1.0, 0.9, 8), np.linspace(0.6, 0.3, 272)]
    tails_h = jnp.asarray(((u_h * s_h) @ v_h.T).reshape(40, 7, 300))
    _, head_rnd, ov_rnd = bt.sketch_basis(tails_h, jnp.broadcast_to(jnp.eye(7), (40, 7, 7)), 8, key=jax.random.key(1))
    z_ov = np.asarray(ov_rnd).reshape(280, 8)
    g_want, g_got = z_ov.T @ z_ov, np.asarray(head_rnd.T @ head_rnd)
    assert float(np.linalg.norm(g_want - g_got) / np.linalg.norm(g_want)) < 1e-13

    w_m = jnp.array([3.0, 2.0, 1.0])[:, None, None]
    xs_m = jnp.pad(jnp.eye(3)[:, None, :, None], ((0, 0), (0, 0), (0, 1), (0, 0))) * jnp.sqrt(w_m)[:, :, None, :]
    ys_m = jnp.pad(jnp.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])[:, None, :, None], ((0, 0), (0, 0), (0, 2), (0, 0)))
    at_m, ah_m, _ = bt.compress_chain(jnp.stack((xs_m, ys_m)), jnp.ones_like(w_m), 2, exact=True)
    bt_m, bh_m = comb_pauli.compress_backbone([xs_m[:, :, :, None, :], ys_m[:, :, :, None, :]], 2, exact=True)
    ga_m = np.asarray(ah_m[1] @ at_m[1][:, :, 0]); ga_m = ga_m.T @ ga_m
    gb_m = np.asarray(bh_m[1] @ bt_m[1].reshape(2, -1)); gb_m = gb_m.T @ gb_m
    ea_m = np.linalg.eigvalsh(ga_m)[-2:] / np.trace(ga_m)
    eb_m = np.linalg.eigvalsh(gb_m)[-2:] / np.trace(gb_m)
    assert float(np.max(np.abs(ea_m - eb_m))) < 1e-14 and float(np.max(np.abs(ea_m - 0.5))) < 1e-14

    # comb_1ex O -> O + cI exact invariance (matrix & comb-TN with non-vacuum bath leg) + Pauli non-spanning guard
    h_o = np.array([[0.0, 60.0, 0.0], [60.0, 90.0, 50.0], [0.0, 50.0, 40.0]])
    b_o = dict(freq=[180.0], rate=[40.0], hr=[0.1], temp=[150.0])
    c_o = dict(hamiltonian=h_o, rho0=np.diag([1.0, 0.0, 0.0]).astype(np.complex128), bath=b_o, dt_out=4.0, t_max=12.0)
    o_base = np.diag([1.0, -1.0, 0.0])
    kw_o = dict(step_fs=4.0, degree=3, arm_rank=2, back_rank=2, observability='full', max_lags=4, dual_arm_rank=3, dual_back_rank=3)
    _, r_o1, _ = solve(c_o, observables=[o_base], **kw_o)
    _, r_o2, _ = solve(c_o, observables=[o_base + 4.0 * np.eye(3)], **kw_o)
    assert float(np.max(np.abs(r_o1 - r_o2))) < 1e-13
    # comb_1ex strip_global_identity preserves non-vacuum bath entries on comb-TN inputs
    net_bath = [{k: jnp.pad(v, ((0, 0), (0, 1), (0, 0))) for k, v in r.items()}
                for r in comb_1ex.matrix_network(o_base + 4.0 * np.eye(3))]
    net_bath[0][0, 3] = net_bath[0][0, 3].at[0, 1, 0].set(0.37)
    net_s = comb_1ex.strip_global_identity(net_bath)
    assert float(jnp.abs(jnp.trace(comb_1ex.contract_matrix(comb_1ex.output_frame(net_s))))) < 1e-13
    assert abs(float(net_s[0][0, 3][0, 1, 0]) - 0.37) < 1e-14
    z_half = jnp.asarray([1.0, 1.0]) / np.sqrt(2.0)
    r_id = jnp.zeros((1, 4, 1, 1)).at[0, 0, 0, 0].set(1.0)
    stripped_nc = comb_pauli.strip_global_identity([r_id], [(z_half.reshape(1, 2, 1),)], [jnp.array([1.0, 0.0])])
    assert abs(float(jnp.linalg.norm(stripped_nc[0])) - 1.0) < 1e-14


def test_spectroscopy_explicit_pilot_controls_and_distinct_dipoles():
    """`linear_absorption` & `solve_2des` expose explicit pilot ranks/samples (no hidden caps) and support `mu1 != mu2`."""
    import inspect
    lin_params = inspect.signature(linear_absorption).parameters
    des_params = inspect.signature(solve_2des).parameters
    assert 'dual_arm_rank' in lin_params and 'dual_back_rank' in lin_params
    assert 'dual_arm_rank' in des_params and 'dual_back_rank' in des_params and 't2_pilot_samples' in des_params

    h = np.array([[0.0, 90.0], [90.0, 140.0]], dtype=np.float64)
    b = dict(freq=[180.0], rate=[35.0], hr=[0.08], temp=[150.0])
    dips = (
        np.array([1.0, 0.2j], dtype=np.complex128),
        np.array([0.1, 1.0 - 0.3j], dtype=np.complex128),
        np.array([0.7, -0.4], dtype=np.complex128),
        np.array([0.3 + 0.5j, 0.8], dtype=np.complex128),
    )
    _, c_lin, _ = linear_absorption(
        h, b, dips[0], 3, 4.0, degree=4, arm_rank=12, back_rank=12,
        dual_arm_rank=12, dual_back_rank=12, observability='full',
    )
    _, c_ref, _ = linear_absorption(
        h, b, dips[0], 3, 4.0, degree=4, arm_rank=12, back_rank=12, observability='none',
    )
    assert float(np.max(np.abs(c_lin - c_ref))) < 1e-11

    _, _, _, r_bt, _ = solve_2des(
        h, b, dips, 2, 2, 2, 4.0, degree=4, arm_rank=12, back_rank=12,
        dual_arm_rank=12, dual_back_rank=12, q_samples=4, t2_pilot_samples=3,
        observability='full', dual_iters=1,
    )
    _, _, _, r_ref, _ = solve_2des(
        h, b, dips, 2, 2, 2, 4.0, degree=4, arm_rank=12, back_rank=12, observability='none',
    )
    for k in ('R1', 'R2', 'R3', 'R4', 'R5', 'R6'):
        assert float(np.max(np.abs(r_bt[k] - r_ref[k]))) < 1e-10


def test_codex_audit_7_fixes():
    """Regression suite for all 7 numerical/algebraic bugs caught in the independent audit."""
    import pytest
    from tnbt.tn import arm as arm_ops

    # 1. `strip_global_identity` projects out physical I_S^{otimes N} x I_B^{otimes N} on non-e0 dual arms (Fock)
    n = 2
    bb = dict(freq=[120.0], rate=[0.0], hr=[0.0], temp=[0.0])
    raw, shared = bath.normalize_bath(bb, n)
    params = [bath.bath_parameters(x) for x in raw]
    adj = comb_pauli.build_superradiance_mpo(n, 0.0, gamma_loc=0.15, adjoint=True)
    # Capture pre/post strip snapshots on dual Fock evolution (zero coupling => zero bath memory)
    snaps = []
    orig_strip = comb_pauli.strip_global_identity
    def _rec_strip(roots, arms=None, id_vecs=None):
        out = orig_strip(roots, arms=arms, id_vecs=id_vecs)
        if arms is not None and roots[0].shape[2] > 1:
            snaps.append(([np.asarray(r) for r in out], [np.asarray(a[0][:, :, 0]) for a in arms]))
        return out
    comb_pauli.strip_global_identity = _rec_strip
    try:
        comb_pauli.build_future(
            n, adj, params, shared, 1.0, basis='fock', degree=2,
            observables=[comb_pauli.sum_sz_roots(n)], dual_back_rank=6, dual_arm_rank=4,
            bundle_rank=4, backbone_bundle_rank=4, max_lags=1, stop_tol=0.0,
        )
    finally:
        comb_pauli.strip_global_identity = orig_strip
    assert len(snaps) >= 1
    for out_r, ar in snaps:
        l_blk = np.einsum('ib,ip->pb', out_r[0][0, 0, :, :], ar[0])
        r_blk = np.einsum('bi,ip->bp', out_r[1][:, 0, :, 0], ar[1])
        data = l_blk @ r_blk
        assert abs(float(data[0, 0])) < 1e-13
        data[0, 0] = 0.0
        assert float(np.linalg.norm(data)) < 1e-13

    # 2. Pure unitary `_align_root_covector` preserves `G == I` + `log_tau == log(||t||)` so `root_grams` is exact without `w0`
    t_wh = np.asarray(bath.wh_trace_vector(4))
    d_wh = len(t_wh)
    u_wh = t_wh / np.linalg.norm(t_wh)
    b_wh = np.eye(d_wh)[1]
    b_wh = b_wh - u_wh * (b_wh @ u_wh)
    b_wh /= np.linalg.norm(b_wh)
    cen, aa, _, d_lt = arm_ops._align_root_covector(
        (jnp.asarray(np.stack((u_wh, b_wh))),), jnp.eye(d_wh)[:, :, None], jnp.asarray(t_wh),
    )
    assert float(jnp.max(jnp.abs(jnp.einsum('apb,cpb->ac', aa, aa) - jnp.eye(d_wh)))) < 1e-14
    assert abs(float(d_lt) - float(np.log(np.linalg.norm(t_wh)))) < 1e-14
    tr_aligned = jnp.einsum('apb,p->a', aa[:, :, 0:1], jnp.asarray(t_wh))
    assert float(jnp.linalg.norm(tr_aligned - jnp.zeros((d_wh,)).at[0].set(jnp.exp(d_lt)))) < 1e-13
    l_root = jnp.zeros((1, 4, d_wh, 2)).at[0, 0, :, :].set(cen[0].T)
    r_root = jnp.zeros((2, 4, 2, 1)).at[:, 0, :, 0].set(jnp.eye(2))
    g_w0 = np.array(comb_pauli.root_grams((l_root, r_root), d_wh)[0][1][:2, :2])
    g_w0 /= np.trace(g_w0)
    phys = np.asarray(cen[0]) @ np.asarray(aa)[:, :, 0]
    g_ref = phys.conj() @ phys.T
    g_ref /= np.trace(g_ref)
    assert float(np.max(np.abs(g_w0 - g_ref))) < 1e-13

    # 3. `build_exciton_mpo` preserves Tr(H) (1-site +X rotates to +Y in pi/(2*eps))
    eps = 100.0
    dt_q = np.pi / (2.0 * eps * bath.CM_TO_RAD_FS)
    h1 = np.array([[eps]], dtype=np.float64)
    _, v_q, _ = solve_manybody(
        comb_pauli.build_exciton_mpo(h1), comb_pauli.build_exciton_mpo(h1, adjoint=True),
        comb_pauli.all_polarized_roots(1, 'x'), dt_q, dt_q,
        observe=lambda f: f[0][0, 1:, 0] / comb_pauli.pauli_alpha(1),
        observability='trace_only', back_rank=4, k_exp=0,
    )
    assert float(np.linalg.norm(np.asarray(v_q[-1]) - np.array([0.0, 1.0, 0.0]))) < 1e-10

    # 4. Scale-invariant `_weighted_frame`, 1D `exact`, and `comb_pauli` observable normalization
    m_sc = jnp.diag(jnp.array([1.0, 1.0, 2.0, 3.0]))
    w_sc = jnp.array([[0.0, 1.0, 0.0, 0.0]])
    diag_sc = jnp.array([1.0, 2.0 ** -24, 2.0 ** 24, 1.0])
    l_sc, r_sc = bt.cut(m_sc * diag_sc, cap=2, exact='e0', weight=w_sc / diag_sc)
    assert float(jnp.linalg.norm((m_sc * diag_sc - l_sc @ r_sc) @ (w_sc / diag_sc).T)) < 1e-13
    l_1d, r_1d = bt.cut(jnp.diag(jnp.array([1.0, 10.0])), cap=1, exact=jnp.array([0.0, 1e-31]))
    assert float(jnp.max(jnp.abs(jnp.diag(l_1d @ r_1d) - jnp.array([0.0, 10.0])))) < 1e-13
    # Zero 1D exact drops constraint (matches exact=None in eager & JIT); tiny 2D exact row survives 1e-200
    for fn in (bt.cut, jax.jit(bt.cut, static_argnames=('cap', 'pad'))):
        l_z0, r_z0 = fn(jnp.diag(jnp.array([1.0, 10.0])), cap=1, exact=jnp.zeros(2))
        assert float(jnp.max(jnp.abs(jnp.diag(l_z0 @ r_z0) - jnp.array([0.0, 10.0])))) < 1e-13
        l_2t, r_2t = fn(jnp.diag(jnp.array([1.0, 10.0])), cap=1, exact=jnp.array([[1e-200, 0.0]]))
        assert float(jnp.max(jnp.abs(jnp.diag(l_2t @ r_2t) - jnp.array([1.0, 0.0])))) < 1e-13
    adj2 = comb_pauli.build_superradiance_mpo(2, 0.0, adjoint=True)
    x_tiny = np.array([[0.0, 1.0], [1.0, 0.0]]) * 1e-31
    fut_tiny = comb_pauli.build_future(
        2, adj2, None, True, 1.0, observables=[comb_pauli.sum_local_observable_roots(2, x_tiny)],
        max_lags=2, stop_tol=0.0, arm_bt=False, backbone_bt=True, backbone_bundle_rank=4,
    )
    assert fut_tiny['back_bundle'] is not None and fut_tiny['info']['lags_used'] == [2]

    # 5. `jax.jit(bt.cut)` 2D `exact` ranks singular values identically to eager mode
    m_2d = jnp.array([[1.0, 1.0, 0.0], [0.0, 0.0, 10.0]])
    e_2d = jnp.array([[1.0, 0.0, 0.0]])
    l_eg, r_eg = bt.cut(m_2d, cap=2, exact=e_2d)
    l_jt, r_jt = jax.jit(bt.cut, static_argnames=('cap', 'pad'))(m_2d, cap=2, exact=e_2d)
    assert abs(float(jnp.linalg.norm(m_2d - l_eg @ r_eg)) - 1.0) < 1e-13
    assert abs(float(jnp.linalg.norm(m_2d - l_jt @ r_jt)) - 1.0) < 1e-13

    # 6. Coupled bath in `solve_manybody` requires explicit `eig_vals`
    with pytest.raises(ValueError, match='eig_vals'):
        solve_manybody(
            comb_pauli.build_ising_mpo(1, 0.0, 0.5),
            comb_pauli.build_ising_mpo(1, 0.0, 0.5, adjoint=True),
            comb_pauli.all_polarized_roots(1), 0.2, 0.2,
            bath=dict(omega=[[1.0]], gamma=[[0.2]], c=[0.1], nfs=[2]),
            observability='trace_only',
        )

    # 7. `bath.paired_rational_gates` rejects mismatched `degrees` length
    with pytest.raises(ValueError, match='degrees'):
        bath.paired_rational_gates(
            np.array([-0.1 + 1j, -0.1 - 1j, -0.2 + 2j, -0.2 - 2j]),
            [1.0, 0.5, 0.2, 0.1], 1.0, [2],
        )

    # 8. `solve()` requires explicit `observables` sequence (rejects None / int; matrix == comb TN)
    h2 = np.array([[0.0, 60.0], [60.0, 90.0]], dtype=np.float64)
    r2 = np.array([[0.7, 0.2], [0.2, 0.3]], dtype=np.complex128)
    c2 = dict(hamiltonian=h2, rho0=r2, bath=dict(freq=[150.0], rate=[40.0], hr=[0.08], temp=[77.0]), dt_out=4.0, t_max=8.0)
    with pytest.raises(ValueError, match='observables'):
        solve(c2, step_fs=4.0, degree=4, arm_rank=6, back_rank=6, observability='full')
    with pytest.raises(ValueError, match='observables'):
        solve(c2, step_fs=4.0, degree=4, arm_rank=6, back_rank=6, observability='full', observables=2)
    o_mats = [np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
              np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)]
    o_tns = [comb_1ex.matrix_network(m) for m in o_mats]
    _, r_m, _ = solve(c2, step_fs=4.0, degree=4, arm_rank=6, back_rank=6, observability='full', observables=o_mats, max_lags=4)
    _, r_t, _ = solve(c2, step_fs=4.0, degree=4, arm_rank=6, back_rank=6, observability='full', observables=o_tns, max_lags=4)
    assert float(np.max(np.abs(r_m - r_t))) < 1e-14


def test_physical_metric_arm_truncation_and_custom_metric_interface():
    """Verify canonical per-bond physical-HS right-orthonormality (`G=I + log_tau`), whole-comb invariance, and `custom_metric` on all 4 solvers."""
    h2 = np.array([[0.0, 60.0], [60.0, 90.0]], dtype=np.float64)
    r2 = np.array([[0.7, 0.25 + 0.1j], [0.25 - 0.1j, 0.3]], dtype=np.complex128)
    b2 = dict(freq=[150.0, 240.0], rate=[30.0, 40.0], hr=[0.08, 0.06], temp=[300.0, 300.0])
    c2 = dict(hamiltonian=h2, rho0=r2, bath=b2, dt_out=4.0, t_max=12.0)
    mu2 = np.array([1.0, -0.6])
    mpo_f = comb_pauli.build_exciton_mpo(h2, adjoint=False)
    mpo_a = comb_pauli.build_exciton_mpo(h2, adjoint=True)
    init_mb = comb_pauli.single_exciton_roots(r2)

    # 1. Old `observability='trace'` rejected cleanly across all 4 solvers
    with pytest.raises(ValueError, match='trace_only'):
        solve(c2, step_fs=4.0, degree=4, observability='trace')
    with pytest.raises(ValueError, match='trace_only'):
        linear_absorption(h2, b2, mu2, 1, 4.0, degree=4, observability='trace')
    with pytest.raises(ValueError, match='trace_only'):
        solve_2des(h2, b2, mu2, 1, 1, 1, 4.0, degree=4, observability='trace')
    with pytest.raises(ValueError, match='trace_only'):
        solve_manybody(mpo_f, mpo_a, init_mb, 4.0, 4.0, bath=b2, degree=4, observability='trace')

    # 2. Fixed-rank whole-comb multi-site coordinate invariance (literal `wh` == non-orthogonal custom `(S, S_inv)` < 1e-12 across none / trace_only / full!)
    b3 = dict(freq=[80.0, 180.0, 320.0], rate=[20.0, 30.0, 40.0], hr=[0.15, 0.12, 0.10], temp=[300.0] * 3)
    c_multi = dict(hamiltonian=h2, rho0=r2, bath=b3, dt_out=8.0, t_max=24.0)
    obs_2 = comb_1ex.shadow_observables(2, 2, seed=0)
    t_wh4 = bath.wh_trace_vector(4)
    d_wh4 = t_wh4.shape[0]
    u_wh4 = t_wh4 / jnp.linalg.norm(t_wh4)
    v_hh4 = u_wh4 + jnp.zeros(d_wh4, dtype=jnp.float64).at[0].set(1.0)
    q_hh4 = -(jnp.eye(d_wh4, dtype=jnp.float64) - 2.0 * jnp.outer(v_hh4, v_hh4) / jnp.dot(v_hh4, v_hh4))
    s_ta4 = jnp.eye(d_wh4, dtype=jnp.float64).at[0, 1:].set(-t_wh4[1:])
    si_ta4 = jnp.eye(d_wh4, dtype=jnp.float64).at[0, 1:].set(t_wh4[1:])
    s_wa, si_wa = q_hh4 @ s_ta4, si_ta4 @ q_hh4.T
    lm_wa = LocalMetric(to_ortho=s_wa, from_ortho=si_wa)
    p_3m = bath.bath_parameters(bath.normalize_bath(b3, 2)[0][0])
    g_wh3 = bath.wh_mode_gates(p_3m, jnp.asarray(8.0), degree=4, adjoint=False)
    g_ta3 = jnp.einsum('ab,mqbc,cd->mqad', si_ta4, g_wh3, s_ta4)
    for obs_mode in ('none', 'trace_only', 'full'):
        kw_m = dict(
            step_fs=8.0, degree=4, arm_rank=3, back_rank=4, k_exp=0,
            observability=obs_mode, observables=(obs_2 if obs_mode == 'full' else None),
            max_lags=3, dual_arm_rank=4, dual_back_rank=4, bundle_rank=6, backbone_bundle_rank=6,
        )
        _, r_wh, _ = solve(c_multi, basis='wh', **kw_m)
        _, r_wa, _ = solve(c_multi, custom_gates=(g_ta3, None), custom_metric=lm_wa, **kw_m)
        assert float(np.max(np.abs(r_wh - r_wa))) < 1e-12, f'obs={obs_mode}: |wh - custom_nonortho|={float(np.max(np.abs(r_wh - r_wa))):.3e}'
        if obs_mode != 'none':
            assert float(np.max(np.abs(np.trace(r_wh, axis1=1, axis2=2) - 1.0))) < 1e-13
            assert float(np.max(np.abs(np.trace(r_wa, axis1=1, axis2=2) - 1.0))) < 1e-13

    # 3. Exact algebraic identity (untruncated) & scale-invariant custom_metric across all 4 solvers
    p_2m = bath.bath_parameters(bath.normalize_bath(b2, 2)[0][0])
    g_wh2 = bath.wh_mode_gates(p_2m, jnp.asarray(4.0), degree=4, adjoint=False)
    g_ta2 = jnp.einsum('ab,mqbc,cd->mqad', si_ta4, g_wh2, s_ta4)
    for obs in ('none', 'trace_only'):
        _, r_phys, _ = solve(c2, step_fs=4.0, degree=4, arm_rank=32, back_rank=16, observability=obs,
                             custom_gates=(g_ta2, None), custom_metric=lm_wa)
        _, r_raw, _ = solve(c2, step_fs=4.0, degree=4, arm_rank=32, back_rank=16, observability=obs,
                            custom_gates=(g_ta2, None), custom_metric=LocalMetric())
        _, r_scaled, _ = solve(c2, step_fs=4.0, degree=4, arm_rank=32, back_rank=16, observability=obs,
                               custom_gates=(g_ta2, None), custom_metric=(0.3 * s_wa, (1.0 / 0.3) * si_wa))
        assert float(np.max(np.abs(r_phys - r_raw))) < 1e-12
        assert float(np.max(np.abs(r_phys - r_scaled))) < 1e-13

    for basis, deg in (('wh', 4), ('fock', 3)):
        lm_nat = bath.metric(basis, [p_2m], True, deg, n_sites=2)[0]
        d_b = lm_nat.trace_vec.shape[-1]
        s_sc = 0.4 * jnp.eye(d_b, dtype=jnp.float64)
        si_sc = (1.0 / 0.4) * jnp.eye(d_b, dtype=jnp.float64)
        lm_sc = LocalMetric(to_ortho=s_sc, from_ortho=si_sc, trace_vec=lm_nat.trace_vec, init_vec=lm_nat.init_vec)

        _, c_phys, _ = linear_absorption(h2, b2, mu2, 2, 4.0, degree=deg, arm_rank=24, back_rank=16, observability='trace_only', basis=basis)
        _, c_sc, _ = linear_absorption(h2, b2, mu2, 2, 4.0, degree=deg, arm_rank=24, back_rank=16, observability='trace_only', basis=basis, custom_metric=lm_sc)
        assert float(np.max(np.abs(c_phys - c_sc))) < 1e-12

        _, _, _, d_phys1, _ = solve_2des(
            h2, b2, mu2, 1, 1, 1, 4.0, degree=deg, arm_rank=24, back_rank=16,
            observability='trace_only', basis=basis, pathways=('R1', 'R2'), t1_batch_size=1,
        )
        _, _, _, d_phys4, _ = solve_2des(
            h2, b2, mu2, 1, 1, 1, 4.0, degree=deg, arm_rank=24, back_rank=16,
            observability='trace_only', basis=basis, pathways=('R1', 'R2'), t1_batch_size=4,
        )
        _, _, _, d_sc4, _ = solve_2des(
            h2, b2, mu2, 1, 1, 1, 4.0, degree=deg, arm_rank=24, back_rank=16,
            observability='trace_only', basis=basis, pathways=('R1', 'R2'), t1_batch_size=4,
            custom_metric=lm_sc,
        )
        for k in ('R1', 'R2'):
            assert float(np.max(np.abs(d_phys1[k] - d_phys4[k]))) < 1e-12
            assert float(np.max(np.abs(d_phys4[k] - d_sc4[k]))) < 1e-12

        _, (_, mb_phys), info_mb_p = solve_manybody(
            mpo_f, mpo_a, init_mb, 8.0, 4.0, bath=b2, observe=comb_pauli.observe_single_exciton,
            degree=deg, arm_rank=24, back_rank=64, observability='trace_only', basis=basis,
        )
        _, (_, mb_sc), info_mb_s = solve_manybody(
            mpo_f, mpo_a, init_mb, 8.0, 4.0, bath=b2, observe=comb_pauli.observe_single_exciton,
            degree=deg, arm_rank=24, back_rank=64, observability='trace_only', basis=basis,
            custom_metric=lm_sc,
        )
        assert info_mb_p['max_tr_err'] < 1e-13 and info_mb_s['max_tr_err'] < 1e-13
        assert float(np.max(np.abs(mb_phys - mb_sc))) < 1e-12

    # 4. `bt.cut_anchored` (M2): exact `MT=0` full-rank usage, weighted/complex optimality, `G==I`, `contract_arm==exp(log_tau)e_0`, and M=48 stability
    rng = np.random.default_rng(19)
    t_rand = jnp.asarray(rng.standard_normal((10,)) + 1j * rng.standard_normal((10,)))
    m_cpx = jnp.asarray(rng.standard_normal((6, 10)) + 1j * rng.standard_normal((6, 10)))
    w_cpx = jnp.asarray(rng.standard_normal((3, 10)) + 1j * rng.standard_normal((3, 10)))
    l_a, q_a, tau_a = jax.jit(bt.cut_anchored, static_argnames=('cap', 'pad'))(m_cpx, t_rand, 4, weight=w_cpx)
    assert float(jnp.max(jnp.abs(q_a @ q_a.conj().T - jnp.eye(4)))) < 1e-13
    assert float(jnp.linalg.norm(q_a @ t_rand - jnp.zeros((4,), dtype=jnp.complex128).at[0].set(tau_a))) < 1e-13
    assert float(jnp.linalg.norm((l_a @ q_a) @ t_rand - m_cpx @ t_rand)) < 1e-13
    l_m1, q_m1 = bt.cut(m_cpx, 4, exact=t_rand, weight=w_cpx)
    assert float(jnp.linalg.norm((m_cpx - l_a @ q_a) @ w_cpx.conj().T)) <= float(jnp.linalg.norm((m_cpx - l_m1 @ q_m1) @ w_cpx.conj().T)) + 1e-13
    # Exact MT == 0 drops constraint and uses all `cap` directions with tau == 0
    t_real = jnp.zeros((8,), dtype=jnp.float64).at[0].set(2.0)
    m_zero_tr = jnp.zeros((5, 8), dtype=jnp.float64).at[:, 1:].set(jnp.asarray(rng.standard_normal((5, 7))))
    l_z, q_z, tau_z = jax.jit(bt.cut_anchored, static_argnames=('cap', 'pad'))(m_zero_tr, t_real, 3)
    l_u, q_u = bt.cut(m_zero_tr, 3, exact=None)
    assert float(tau_z) == 0.0 and float(jnp.linalg.norm(q_z @ t_real)) < 1e-15
    assert abs(float(jnp.linalg.norm(m_zero_tr - l_z @ q_z)) - float(jnp.linalg.norm(m_zero_tr - l_u @ q_u))) < 1e-13

    g_wa = jnp.einsum('ab,mqbc,cd->mqad', si_ta4, bath.wh_mode_gates(p_3m, jnp.asarray(6.0), degree=4, adjoint=False), s_ta4)
    arm0 = arm_ops.initial_arms((d_wh4,) * 3, 1, bond=1)[0]
    c_init = (jnp.asarray([[0.7]]), jnp.asarray([[0.3]]), jnp.asarray([[0.25 + 0.15j]]))
    gt_wa = tuple(g_wa[k] for k in range(3))

    def _expand_wh(ctrs, arm_cores, s_loc=None):
        t = jnp.einsum('apb,bqc,crd->apqrd', arm_cores[0], arm_cores[1], arm_cores[2])[:, :, :, :, 0]
        if s_loc is not None:
            t = jnp.einsum('apqr,ip,jq,kr->aijk', t, s_loc, s_loc, s_loc)
        return tuple(jnp.einsum('ra,aijk->rijk', c, t) for c in ctrs)

    c_pre, a_pre, _, _ = arm_ops.advance_gaussian_arm(c_init, arm0, gt_wa, (0, 3, 1), 64, exact='e0', metric=lm_wa)
    c_ex, a_ex, _, _ = arm_ops.advance_gaussian_arm(c_pre, a_pre, gt_wa, (0, 3, 1), 64, exact='e0', metric=lm_wa)
    p_ex = _expand_wh(c_ex, a_ex, s_ta4)
    for ex_mode in (None, 'e0'):
        c_m, a_m, _, lt_m = arm_ops.advance_gaussian_arm(c_pre, a_pre, gt_wa, (0, 3, 1), 3, exact=ex_mode, metric=lm_wa)
        c_i, a_i, _, _ = arm_ops.advance_gaussian_arm(c_pre, a_pre, gt_wa, (0, 3, 1), 3, exact=ex_mode, metric=None)
        g_cur = jnp.ones((1, 1), dtype=jnp.float64)
        for j in range(2, -1, -1):
            tj = bt.contract('lpb,qp->lqb', a_m[j], s_wa)
            g_cur = jnp.einsum('lqb,bc,mqc->lm', tj.conj(), g_cur, tj)
            assert float(jnp.max(jnp.abs(g_cur - jnp.eye(g_cur.shape[0])))) < 1e-13
        if ex_mode == 'e0':
            tr_vec = arm_ops.contract_arm(a_m)
            assert float(jnp.linalg.norm(tr_vec - jnp.zeros_like(tr_vec).at[0].set(jnp.exp(lt_m)))) < 1e-13
        p_m, p_i = _expand_wh(c_m, a_m, s_ta4), _expand_wh(c_i, a_i, s_ta4)
        err_m = float(np.sqrt(sum(w * float(jnp.sum(jnp.abs(a - b) ** 2)) for w, a, b in zip((1.0, 1.0, 2.0), p_ex, p_m))))
        err_i = float(np.sqrt(sum(w * float(jnp.sum(jnp.abs(a - b) ** 2)) for w, a, b in zip((1.0, 1.0, 2.0), p_ex, p_i))))
        assert err_m < err_i, f'exact={ex_mode}: physical HS ({err_m:.4e}) did not beat S=I ({err_i:.4e})'

    b48 = dict(freq=np.linspace(50.0, 1500.0, 48), rate=np.full(48, 80.0), hr=np.full(48, 0.005), temp=np.full(48, 300.0))
    c48 = dict(hamiltonian=h2, rho0=r2, bath=b48, dt_out=4.0, t_max=12.0)
    _, r48_tr, _ = solve(c48, step_fs=4.0, degree=8, arm_rank=6, back_rank=6, observability='trace_only', basis='wh')
    assert np.all(np.isfinite(r48_tr)) and float(np.max(np.abs(np.trace(r48_tr, axis1=1, axis2=2) - 1.0))) < 1e-13
    _, r48_fk, _ = solve(c48, step_fs=4.0, degree=3, arm_rank=6, back_rank=6, observability='trace_only', basis='fock')
    assert np.all(np.isfinite(r48_fk)) and float(np.max(np.abs(np.trace(r48_fk, axis1=1, axis2=2) - 1.0))) < 1e-13

    # 5. Coupled bath rejects `custom_metric`
    with pytest.raises(ValueError, match='custom_metric'):
        solve_manybody(
            comb_pauli.build_ising_mpo(1, 0.0, 0.5),
            comb_pauli.build_ising_mpo(1, 0.0, 0.5, adjoint=True),
            comb_pauli.all_polarized_roots(1), 0.2, 0.2,
            bath=dict(omega=[[1.0]], gamma=[[0.2]], c=[0.1], nfs=[2], eig_vals=(-1.0, +1.0)),
            observability='trace_only', custom_metric=LocalMetric(),
        )


def test_half_window_stop_tol_coupled_lags_and_canonical_truncation():
    """Half-window `should_stop_lags` is dt-invariant, coupled BT honors `stop_tol`, and `canonicalize(..., cap=...)` truncates without backbone zero-padding."""
    assert not hasattr(comb_1ex, 'pad_roots') and not hasattr(comb_pauli, 'pad_roots')
    # 1. Half-window early stopping: dt-invariant, oscillation-immune, disabled at stop_tol=0
    assert not should_stop_lags([1.0], 1e-2)
    assert not should_stop_lags([1.0, 0.0, 1.0, 0.0], 1e-2)
    assert not should_stop_lags([1e-4, 1e-3, 1e-2, 1.0], 1e-2)
    assert not should_stop_lags([1.0, 1e-6, 1e-6, 1e-6], 0.0)
    t_stops = []
    for dt in (0.5, 0.25, 0.1):
        ws = []
        for k in range(1, int(round(30.0 / dt)) + 1):
            ws.append(float(np.exp(-k * dt)))
            if should_stop_lags(ws, 1e-2):
                t_stops.append(k * dt)
                break
    assert len(t_stops) == 3 and max(t_stops) - min(t_stops) < 1.0

    # 2. Coupled-bath `build_coupled_future` honors `stop_tol` (Heisenberg decay stops early; finite-T Fock primal runs cleanly)
    mpo_f = comb_pauli.build_ising_mpo(2, 0.3, 0.4, adjoint=False)
    mpo_a = comb_pauli.build_ising_mpo(2, 0.3, 0.4, adjoint=True)
    built = bath.build_coupled_mpos([[1.0]], [[2.5]], [0.5], [3], eig_vals=(-1.0, +1.0), gamma_up=[[0.5]], basis='fock', n_bars=[0.25])
    forward, adjoint = arm_ops.coupled_steps(built, 0.5)
    obs_c = [comb_pauli.sum_sz_roots(2)]
    init_c = [comb_pauli.all_polarized_roots(2)]
    f_fix = comb_pauli.build_coupled_future(
        2, mpo_a, built, 0.5, branch_step=adjoint, observables=obs_c,
        max_lags=20, stop_tol=0.0, dual_arm_rank=4, dual_back_rank=6, bundle_rank=6, adjoint=True,
    )
    f_adp = comb_pauli.build_coupled_future(
        2, mpo_a, built, 0.5, branch_step=adjoint, observables=obs_c,
        max_lags=20, stop_tol=1e-2, dual_arm_rank=4, dual_back_rank=6, bundle_rank=6, adjoint=True,
    )
    assert f_fix['info']['lags_used'] == [20]
    assert 2 <= f_adp['info']['lags_used'][0] < 20
    # Primal finite-T Fock relaxes to dressed polaron equilibrium (constant non-vacuum weight -> no false early stop)
    f_primal = comb_pauli.build_coupled_future(
        2, mpo_f, built, 0.5, branch_step=forward, observables=init_c,
        max_lags=8, stop_tol=1e-2, dual_arm_rank=4, dual_back_rank=6, bundle_rank=6, adjoint=False,
    )
    assert f_primal['info']['lags_used'] == [8]

    # 3. `canonicalize(..., cap=...)` L->R + R->L keeps dominant Schmidt component when input bond > back_rank (no blind isometry cut)
    z_site = jnp.zeros((1, 4, 1, 1), dtype=jnp.float64).at[0, 3, 0, 0].set(1.0)
    x_site = jnp.zeros((1, 4, 1, 1), dtype=jnp.float64).at[0, 1, 0, 0].set(1.0)
    y_site = jnp.zeros((1, 4, 1, 1), dtype=jnp.float64).at[0, 2, 0, 0].set(1.0)
    # Build 10*XXXX + 2*YYYY + 0.1*ZZZZ as bond-3 MPS, right-canonicalize, then cut to cap=2 (exact=None)
    def _sum3(ws, ops):
        out = []
        for s in range(4):
            bl, br = (1 if s == 0 else 3), (1 if s == 3 else 3)
            core = jnp.zeros((bl, 4, 1, br), dtype=jnp.float64)
            for k, (w, op) in enumerate(zip(ws, ops)):
                val = (w if s == 0 else 1.0) * op[0, :, 0, 0]
                core = core.at[0 if s == 0 else k, :, 0, 0 if s == 3 else k].set(val)
            out.append(core)
        return out
    dom_mps = _sum3((10.0, 2.0, 0.1), (x_site, y_site, z_site))
    dom_can = comb_pauli.canonicalize(dom_mps, exact=None)
    p_cut = comb_pauli.canonicalize(dom_can, cap=2, exact=None)
    f_ref, f_cut = comb_pauli.vacuum_frame(dom_mps), comb_pauli.vacuum_frame(p_cut)
    err2 = float(
        comb_pauli.inner_product_frames(f_ref, f_ref)
        + comb_pauli.inner_product_frames(f_cut, f_cut)
        - 2.0 * comb_pauli.inner_product_frames(f_ref, f_cut)
    )
    # Exact optimal rank-2 error^2 is 0.1^2 * ||ZZZZ||^2 = 0.01 (NOT dropping 10^2=100 or 2^2=4!)
    n_z = float(comb_pauli.inner_product_frames(comb_pauli.vacuum_frame([z_site] * 4), comb_pauli.vacuum_frame([z_site] * 4)))
    assert abs(err2 - 0.01 * n_z) < 1e-11

    # 4. `pair_complex_poles` respects `tol` for nearly-real poles
    modes_tight = bath.pair_complex_poles([complex(-1.0, 5e-3)], [complex(1.0, 0.0)], tol=1e-4)
    modes_loose = bath.pair_complex_poles([complex(-1.0, 5e-3)], [complex(1.0, 0.0)], tol=1e-2)
    assert abs(modes_tight[0][0] + 5e-3) < 1e-14 and modes_loose[0][0] == 0.0


def test_coupling_graph_tebd_coupled_trace_fock_custom_gates_brownian_and_startup_cbe():
    """Verify exactness of coupling-graph TEBD, coupled 2-sided trace, Fock custom_gates, Brownian slow pole & TDVP startup."""
    from scipy.linalg import expm as sp_expm
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import expm_multiply
    from tnbt.tn import arm as arm_ops

    # 1. TEBD on H=0 preserves rank-2 tridiagonal state to machine precision; complex NN chain runs swap-free accurately
    n_z = 12
    h_zero = np.zeros((n_z, n_z), dtype=np.float64)
    chain = np.diag(np.linspace(0.18, 0.42, n_z - 1), k=1)
    rho_z = (np.eye(n_z) + chain + chain.T) / n_z
    c_z = dict(hamiltonian=h_zero, rho0=rho_z, bath=dict(freq=[], rate=[], hr=[], temp=[]), dt_out=6.0, t_max=6.0)
    _, h_tebd, _ = solve(c_z, degree=2, arm_rank=1, back_rank=2, step_fs=6.0,
                         observability='trace_only', propagator=comb_1ex.make_tebd_propagator(h_zero))
    assert float(np.linalg.norm(h_tebd[-1] - h_tebd[0])) < 1e-14

    h_nn = np.diag([10.0, 45.0, -20.0, 30.0]).astype(np.complex128)
    for s, val in enumerate([80.0 + 25.0j, -60.0 + 40.0j, 50.0 - 30.0j]):
        h_nn[s, s + 1] = val
        h_nn[s + 1, s] = val.conjugate()
    psi_nn = np.array([0.4, 0.5 + 0.2j, -0.3, 0.2 - 0.4j], dtype=np.complex128)
    psi_nn /= np.linalg.norm(psi_nn)
    rho_nn = np.outer(psi_nn, psi_nn.conj())
    u_nn = sp_expm(-1j * h_nn * bath.CM_TO_RAD_FS * 4.0)
    c_nn = dict(hamiltonian=h_nn, rho0=rho_nn, bath=dict(freq=[], rate=[], hr=[], temp=[]), dt_out=4.0, t_max=4.0)
    _, h_nn_out, _ = solve(c_nn, degree=2, arm_rank=1, back_rank=8, step_fs=4.0,
                           observability='trace_only', propagator=comb_1ex.make_tebd_propagator(h_nn, n_substeps=12))
    assert float(np.max(np.abs(h_nn_out[-1] - u_nn @ rho_nn @ u_nn.conj().T))) < 1e-7

    # 2. Coupled-arm joint two-sided trace: preserves exact rank-2 (II+ZZ)/4 at cap=2 and exact 2-mode coherence at cap=4
    eye4 = jnp.eye(4, dtype=jnp.float64)
    e0_4, z_4 = eye4[:, 0], eye4[:, 3]
    c_l = (0.5 * jnp.stack([e0_4, z_4], axis=1)).reshape(1, 4, 2)
    c_r = jnp.stack([e0_4, z_4]).reshape(2, 4, 1)
    zero_mpo = [jnp.zeros((1, 4, 4, 1)), eye4.reshape(1, 4, 4, 1)]
    cores_c = arm_ops._tdvp2_branch(
        [c_l, c_r], zero_mpo, (jnp.sqrt(2.0) * e0_4,) * 2, 0.0, cap=2, krylov_dim=3,
        t_rights=(None, jnp.ones(1)), tr_rights=(None, None),
    )
    coeffs_c = np.asarray(jnp.einsum('apb,bqc->pq', *cores_c))
    assert abs(2.0 * coeffs_c[0, 0] - 1.0) < 1e-14 and abs(2.0 * coeffs_c[3, 3] - 1.0) < 1e-14

    # 3. Passing identical Fock gates via custom_gates preserves native thermal init_vec/trace_vec
    spec_f = dict(freq=[230.0], rate=[20.0], hr=[0.22], temp=[0.0])
    pf = [bath.bath_parameters(bath.normalize_bath(spec_f, 2)[0][0])]
    lm_f = bath.metric('fock', pf, True, 3, n_sites=2)
    g_f = bath.step_gates('fock', pf, True, 8.0, 3, n_sites=2, metrics=lm_f)[0]
    case_f = dict(hamiltonian=np.array([[0.0, 60.0], [60.0, 95.0]]),
                  rho0=np.array([[0.5, 0.5], [0.5, 0.5]]), bath=spec_f, dt_out=8.0, t_max=16.0)
    kw_f = dict(step_fs=8.0, degree=3, arm_rank=8, back_rank=8, k_exp=2, observability='trace_only', basis='fock')
    _, nat_f, _ = solve(case_f, **kw_f)
    _, cus_f, _ = solve(case_f, custom_gates=(g_f, None), **kw_f)
    assert float(np.max(np.abs(nat_f - cus_f))) < 1e-14

    # 4. Overdamped hyperbolic Brownian gate near zero slow pole (-1e-8) matches block matrix exponential
    freq_b, dt_b = 1.0 - 1e-8, 0.5
    a_b = np.array([[-1.0, freq_b], [freq_b, -1.0]])
    aug_b = np.zeros((6, 6))
    aug_b[:2, :2], aug_b[:2, 2:4], aug_b[2:4, 4:] = a_b, np.eye(2), np.eye(2)
    ref_coh = float(np.exp(-sp_expm(dt_b * aug_b)[:2, 4:][0, 0]))
    g_br = bath.brownian_pair_gate(freq_b, 2.0, 1.0, 0.0, 0.0, 0.0, dt_b, degree=2, hyperbolic=True)
    assert abs(complex(g_br[1, 0, 0]) - ref_coh) < 1e-14

    # 5. Startup CBE reaches high accuracy with k_exp=1 on bath-free 6-site Ising without pad_roots
    n_i, cap_i = 6, 10
    h_i, j_i, g_i = 0.07, 0.4, 0.55
    roots_i = comb_pauli.canonicalize(comb_pauli.all_polarized_roots(n_i, axis='x'), cap=cap_i, exact=None)
    mpo_i = comb_pauli.build_ising_mpo(n_i, j_i, g_i)
    czz_sim = []
    for _ in range(6):
        roots_i = comb_pauli.apply_tdvp(roots_i, mpo_i, h_i, 0, cap=cap_i, k_exp=1, krylov_dim=4, n_substeps=1, exact=None)
        czz_sim.append(float(comb_pauli.observe_ising(comb_pauli.vacuum_frame(roots_i))[4]))
    dim_i = 2 ** n_i
    idx_i = np.arange(dim_i)
    sp_i = np.array([1 - 2 * ((idx_i >> s) & 1) for s in range(n_i)])
    corr_i = np.sum(sp_i[:-1] * sp_i[1:], axis=0)
    ham_i = coo_matrix((
        np.concatenate([-j_i * corr_i] + [np.full(dim_i, -g_i)] * n_i),
        (np.concatenate([idx_i] + [idx_i] * n_i), np.concatenate([idx_i] + [idx_i ^ (1 << s) for s in range(n_i)])),
    ), shape=(dim_i, dim_i)).tocsr()
    st_i = expm_multiply(-1j * ham_i, np.ones(dim_i) / np.sqrt(dim_i), start=0.0, stop=6 * h_i, num=7)
    czz_ref = (np.abs(st_i[1:]) ** 2) @ (corr_i / (n_i - 1))
    assert float(np.max(np.abs(np.asarray(czz_sim) - czz_ref))) < 1e-4


def test_2des_gsb_arm_reortho_optical_horizon_and_magic_angle_reuse():
    """Verify Batch 3: GSB arm re-orthonormality, within-t1/t2 optical horizon, and lossless magic_angle reuse."""
    from unittest.mock import patch

    # 1. GSB non-unitary waiting gates re-orthogonalized into roots -> exact sibling arm Gramian (< 1e-13)
    h_g = np.array([[10.0, 90.0], [90.0, 110.0]])
    b_g = dict(freq=[130.0], rate=[160.0], hr=[0.75], temp=[170.0])
    mu_g = (np.array([0.8, 1.0]), np.array([1.0, 0.5]), np.array([0.7, 1.0]), np.array([1.0, -0.4]))
    with patch.object(comb_multi, 'build_observability_from_states', wraps=comb_multi.build_observability_from_states) as b_spy:
        solve_2des(h_g, b_g, mu_g, 1, 2, 2, 15.0, degree=4, arm_rank=5, back_rank=6,
                   k_exp=1, observability='full', dual_iters=0, pathways=('R5',),
                   q_samples=4, t2_pilot_samples=4, t1_batch_size=1)
        terms_g = b_spy.call_args_list[0].args[0]
    for rs, arms in terms_g:
        pad_b = max(v.shape[1] for s in rs for v in s.values())
        cur_g = np.asarray(comb.sector_marginals(rs, pad_b, real=False)[0])
        sibling_width = next(iter(rs[1].values())).shape[1]
        sib = np.asarray(comb_multi._arm_overlap(arms[1], arms[1]))[:sibling_width, :sibling_width]
        phys = np.zeros_like(cur_g)
        for (l, q), a in rs[0].items():
            for (q2, r), b in rs[1].items():
                if q2 != q:
                    continue
                coeff = np.einsum('aik,kjb->ij', a, b)
                phys[:len(coeff), :len(coeff)] += coeff.conj() @ sib @ coeff.T
        assert float(np.linalg.norm(phys - cur_g) / max(np.linalg.norm(phys), 1e-30)) < 1e-13

    # 2. Within-t2 (R1), within-t1 (R5), and primal SE pilot (R4, dual_iters=1) cover full optical horizon
    x_v, y_v = np.eye(2)
    jac = 200.0
    h_sw = np.array([[0.0, jac], [jac, 0.0]])
    dt_sw = np.pi / (2.0 * jac * bath.CM_TO_RAD_FS * 4.0)
    b_empty = dict(freq=[], rate=[], hr=[], temp=[])
    base_sw = dict(degree=2, arm_rank=4, back_rank=4, dual_arm_rank=4, dual_back_rank=4,
                   krylov_dim=8, k_exp=1, backbone_bt=True, q_samples=8, t2_pilot_samples=8,
                   t1_batch_size=1, observability='full', frame_freq=0.0)
    vac_sw = comb_multi.vacuum_network(2)
    arms_sw = comb_multi.initial_arms([(), ()])
    y_eg = comb_multi.kick_ket(vac_sw, y_v)
    y_ee = comb_multi.kick_bra(y_eg, y_v)

    def _wt(states, pair):
        return sum(abs(complex(comb_multi.comb_inner(*s, *pair))) ** 2 for s in states)

    with patch.object(comb_multi, 'build_observability_from_states', wraps=comb_multi.build_observability_from_states) as c1:
        solve_2des(h_sw, b_empty, (y_v, y_v, x_v, x_v), 0, 4, 0, dt_sw, pathways=('R1',), dual_iters=0, **base_sw)
        assert _wt(c1.call_args_list[0].args[0], (y_ee, arms_sw)) > 0.5
    with patch.object(comb_multi, 'build_observability_from_states', wraps=comb_multi.build_observability_from_states) as c2:
        solve_2des(h_sw, b_empty, (y_v, x_v, x_v, x_v), 4, 0, 0, dt_sw, pathways=('R5',), dual_iters=0, **base_sw)
        assert _wt(c2.call_args_list[0].args[0], (y_eg, arms_sw)) > 0.5
    with patch.object(comb_multi, 'build_observability_from_states', wraps=comb_multi.build_observability_from_states) as c3:
        solve_2des(h_sw, b_empty, (x_v, x_v, x_v, y_v), 4, 0, 0, dt_sw, pathways=('R4',), dual_iters=1, **base_sw)
        p_calls = [c for c in c3.call_args_list if c.kwargs.get('adjoint_guide', False)]
        assert _wt(p_calls[0].args[0], (y_eg, arms_sw)) > 0.5

    # In the detection interval the prepared x coherence moves entirely to y.
    for budget in (0, 2):
        with patch.object(comb_multi, 'build_observability_from_states', wraps=comb_multi.build_observability_from_states) as c4:
            solve_2des(h_sw, b_empty, (x_v, x_v, x_v, y_v), 0, 0, 4, dt_sw,
                       pathways=('R5',), dual_iters=1, t3_pilot_samples=budget, **base_sw)
        primal = next(c.args[0] for c in c4.call_args_list if c.kwargs.get('adjoint_guide'))
        weight = _wt(primal, (y_eg, arms_sw))
        assert (weight > 0.5) if budget else (weight < 1e-14)

    # 3. Six pump directions share their aligned and two transverse readouts.
    h_ma = np.array([[0.0, 75.0], [75.0, 120.0]])
    b_ma = dict(freq=[180.0], rate=[40.0], hr=[0.08], temp=[300.0])
    vecs = np.array([[1.0, 0.3, 0.2], [-0.4, 0.9, 0.5]])
    # The fourth-moment identity compares different pump expansions. Use full
    # local Fock support so their equality tests rotational averaging alone.
    kw_ma = dict(basis='fock', degree=2, arm_rank=8, back_rank=12, k_exp=2, pathways=('R1', 'R2', 'R4', 'R5'),
                 t1_batch_size=1, q_samples=4, t2_pilot_samples=2, dual_iters=0)
    for obs_mode in ('trace_only', 'full'):
        with patch.object(comb_multi, 'prepare_propagator', wraps=comb_multi.prepare_propagator) as p_spy, \
             patch.object(comb_multi, 'stream_state', wraps=comb_multi.stream_state) as e_spy:
            _, _, _, r_iso, _ = isotropic_2des(h_ma, b_ma, vecs, 2, 1, 2, 4.0, polarization='magic_angle',
                                               observability=obs_mode, **kw_ma)
            assert p_spy.call_count == 1
            if obs_mode == 'trace_only':
                population = [call for call in e_spy.call_args_list
                              if next(iter(call.args[0][-1]))[1] == (1, 1)]
                assert len(population) == 6 * 3
        ref_ma = None
        for a in range(3):
            for b_i in range(3):
                _, _, _, r_ab, _ = solve_2des(h_ma, b_ma, (vecs[:, a], vecs[:, a], vecs[:, b_i], vecs[:, b_i]),
                                              2, 1, 2, 4.0, observability=obs_mode, **kw_ma)
                ref_ma = {k: v / 9.0 for k, v in r_ab.items()} if ref_ma is None else {k: ref_ma[k] + r_ab[k] / 9.0 for k in ref_ma}
        for k in ref_ma:
            assert float(np.max(np.abs(r_iso[k] - ref_ma[k]))) < 1e-14
