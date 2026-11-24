"""First-principles physics, algebraic, and regression tests for tnbt."""
import numpy as np
import pytest
import jax
import jax.numpy as jnp

from tnbt import comb, future, gaussian, solve, spectral_maps, tdvp

jax.config.update('jax_enable_x64', True)


def _dense_lindblad_dimer(hamiltonian, site_baths, rho0, times_fs, n_fock=8):
    """Exact Lindblad master equation oracle via RK4 on the (2*n_fock^2)^2 density matrix."""
    h_e = np.asarray(hamiltonian, dtype=np.complex128)
    n_sites = h_e.shape[0]
    a = np.diag(np.sqrt(np.arange(1, n_fock, dtype=np.float64)), 1)
    ad = a.T
    num = ad @ a
    eye_f = np.eye(n_fock)
    eye_e = np.eye(n_sites)

    def kron_all(ops):
        out = ops[0]
        for op in ops[1:]:
            out = np.kron(out, op)
        return out

    h_tot = kron_all([h_e] + [eye_f] * n_sites)
    jump_ops = []
    rho_modes = []
    for s, bath in enumerate(site_baths):
        w, g, hr, temp = float(bath['freq'][0]), float(bath['rate'][0]), float(bath['hr'][0]), float(bath['temp'][0])
        n_th = 0.0 if temp <= 0.0 else 1.0 / np.expm1(w / (gaussian.KB_CM_PER_K * temp))
        proj = np.zeros((n_sites, n_sites), dtype=np.complex128)
        proj[s, s] = 1.0
        ops_num = [eye_e] + [num if k == s else eye_f for k in range(n_sites)]
        ops_x = [proj] + [(a + ad) if k == s else eye_f for k in range(n_sites)]
        h_tot = h_tot + w * kron_all(ops_num) + w * np.sqrt(hr) * kron_all(ops_x)
        if g > 0.0:
            ops_a = [eye_e] + [a if k == s else eye_f for k in range(n_sites)]
            ops_ad = [eye_e] + [ad if k == s else eye_f for k in range(n_sites)]
            jump_ops.append((g * (n_th + 1.0), kron_all(ops_a)))
            if n_th > 0.0:
                jump_ops.append((g * n_th, kron_all(ops_ad)))
        if n_th == 0.0:
            r_m = np.zeros((n_fock, n_fock), dtype=np.complex128)
            r_m[0, 0] = 1.0
        else:
            p = (n_th / (n_th + 1.0)) ** np.arange(n_fock)
            r_m = np.diag(p / p.sum()).astype(np.complex128)
        rho_modes.append(r_m)

    h_tot = h_tot * gaussian.CM_TO_RAD_FS
    jumps = [(rate * gaussian.CM_TO_RAD_FS, lop, lop.conj().T, 0.5 * (lop.conj().T @ lop))
             for rate, lop in jump_ops]

    def rhs(rho):
        drho = -1j * (h_tot @ rho - rho @ h_tot)
        for rate, lop, lop_d, half_n in jumps:
            drho = drho + rate * (lop @ rho @ lop_d - half_n @ rho - rho @ half_n)
        return drho

    rho = kron_all([np.asarray(rho0, dtype=np.complex128)] + rho_modes)
    dt = float(times_fs[1] - times_fs[0])
    sub = 20
    h_step = dt / sub
    out = []
    for k in range(len(times_fs)):
        if k > 0:
            for _ in range(sub):
                k1 = rhs(rho)
                k2 = rhs(rho + 0.5 * h_step * k1)
                k3 = rhs(rho + 0.5 * h_step * k2)
                k4 = rhs(rho + h_step * k3)
                rho = rho + (h_step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        mat = rho.reshape((n_sites,) + (n_fock,) * n_sites + (n_sites,) + (n_fock,) * n_sites)
        for _ in range(n_sites):
            mat = np.trace(mat, axis1=1, axis2=mat.ndim // 2 + 1)
        out.append(mat)
    return np.stack(out)


def test_gaussian_adjoint_and_readout_identities():
    raw = jnp.asarray([
        [120.0, -85.0, 240.0, 0.0],
        [45.0, 30.0, 0.0, 0.0],
        [0.12, 0.08, 0.05, 0.0],
        [77.0, 0.0, 300.0, 0.0],
    ], dtype=jnp.float64)
    params = gaussian.bath_parameters(raw)
    fwd = gaussian.mode_gates(params, jnp.asarray(8.0), degree=5, adjoint=False)
    adj = gaussian.mode_gates(params, jnp.asarray(8.0), degree=5, adjoint=True)
    assert float(jnp.max(jnp.abs(adj - fwd.swapaxes(-1, -2).conj()))) < 1e-13

    rows = gaussian.coherence_rows(params, jnp.asarray([8.0]), degree=5)[0]
    assert float(jnp.max(jnp.abs(rows - fwd[:, 1, 0, :]))) < 1e-14


@pytest.mark.parametrize('shape', [(20, 7), (8, 8), (6, 15)])
@pytest.mark.parametrize('dtype', [np.float64, np.complex128])
def test_householder_qr_shapes_and_vmap(shape, dtype):
    rng = np.random.default_rng(42)
    def rand(sh):
        if dtype is np.float64:
            return jnp.asarray(rng.standard_normal(sh))
        return jnp.asarray(rng.standard_normal(sh) + 1j * rng.standard_normal(sh))

    a = rand(shape)
    q, r = comb._householder_qr(a)
    k = min(shape)
    assert q.shape == (shape[0], k) and r.shape == (k, shape[1])
    assert float(jnp.max(jnp.abs(q @ r - a))) < 1e-13
    assert float(jnp.max(jnp.abs(q.conj().T @ q - jnp.eye(k)))) < 1e-13
    assert float(jnp.max(jnp.abs(jnp.tril(r, -1)))) == 0.0

    # Rank-deficient and zero matrices stay finite and orthonormal
    zero = jnp.zeros(shape, dtype=dtype)
    qz, rz = comb._householder_qr(zero)
    assert float(jnp.max(jnp.abs(qz.conj().T @ qz - jnp.eye(k)))) < 1e-13
    assert float(jnp.max(jnp.abs(rz))) == 0.0
    low_rank = rand((shape[0], 2)) @ rand((2, shape[1]))
    ql, rl = comb._householder_qr(low_rank)
    assert float(jnp.max(jnp.abs(ql @ rl - low_rank))) < 1e-13
    assert float(jnp.max(jnp.abs(ql.conj().T @ ql - jnp.eye(k)))) < 1e-13

    # Native vmap batching (GPU-safe)
    batch = rand((5, *shape))
    qb, rb = jax.jit(jax.vmap(comb._householder_qr))(batch)
    assert float(jnp.max(jnp.abs(jnp.einsum('bij,bjk->bik', qb, rb) - batch))) < 1e-13
    eye_b = jnp.broadcast_to(jnp.eye(k), (5, k, k))
    assert float(jnp.max(jnp.abs(jnp.einsum('bji,bjk->bik', qb.conj(), qb) - eye_b))) < 1e-13


def test_householder_qr_matches_lapack_end_to_end(monkeypatch):
    h = [[0.0, 50.0], [50.0, 80.0]]
    rho0 = [[0.6, 0.3 + 0.1j], [0.3 - 0.1j, 0.4]]
    bath = dict(freq=[140.0, 280.0], rate=[40.0, 60.0], hr=[0.07, 0.04], temp=[77.0, 77.0])
    case = dict(hamiltonian=h, rho0=rho0, bath=bath, dt_out=4.0, t_max=16.0)
    _, r_cpu, _ = solve(case, step_fs=8.0, degree=4, arm_rank=8, back_rank=8,
                        metric='full', observables=2, max_lags=6, dual_arm_rank=8,
                        dual_back_rank=8, bundle_rank=8)
    monkeypatch.setattr(comb, 'qr', comb._householder_qr)
    jax.clear_caches()
    try:
        _, r_hh, _ = solve(case, step_fs=8.0, degree=4, arm_rank=8, back_rank=8,
                           metric='full', observables=2, max_lags=6, dual_arm_rank=8,
                           dual_back_rank=8, bundle_rank=8)
    finally:
        monkeypatch.undo()
        jax.clear_caches()
    assert float(np.max(np.abs(r_cpu - r_hh))) < 1e-12


def test_cut_invariants_real_and_complex():
    rng = np.random.default_rng(7)
    for dtype in (np.float64, np.complex128):
        if dtype is np.float64:
            mat = jnp.asarray(rng.standard_normal((12, 20)))
            weight = jnp.asarray(rng.standard_normal((10, 20)))
        else:
            mat = jnp.asarray(rng.standard_normal((12, 20)) + 1j * rng.standard_normal((12, 20)))
            weight = jnp.asarray(rng.standard_normal((10, 20)) + 1j * rng.standard_normal((10, 20)))
        for w in (None, weight):
            left, basis = comb.cut(mat, cap=6, weight=w)
            assert left.shape == (12, 6) and basis.shape == (6, 20)
            e0 = jnp.zeros(20, dtype=dtype).at[0].set(1.0)
            assert float(jnp.max(jnp.abs(basis[0] - e0))) == 0.0
            assert float(jnp.max(jnp.abs(basis @ basis.conj().T - jnp.eye(6)))) < 1e-13
            approx = left @ basis
            assert float(jnp.max(jnp.abs(approx[:, 0] - mat[:, 0]))) < 1e-13
            assert float(jnp.linalg.norm(approx)) <= float(jnp.linalg.norm(mat)) + 1e-12
        l_plain, b_plain = comb.cut(mat, cap=6, weight=None)
        l_fut, b_fut = comb.cut(mat, cap=6, weight=weight)
        err_plain = float(jnp.linalg.norm((mat - l_plain @ b_plain) @ weight.conj().T))
        err_fut = float(jnp.linalg.norm((mat - l_fut @ b_fut) @ weight.conj().T))
        assert err_fut <= err_plain + 1e-12


@pytest.mark.parametrize('bath_spec', [
    # Standard thermal damped bath (shared)
    dict(freq=[150.0], rate=[40.0], hr=[0.08], temp=[77.0]),
    # Undamped discrete mode (gamma = 0)
    dict(freq=[180.0], rate=[0.0], hr=[0.06], temp=[77.0]),
    # Negative-frequency T=0 mode (as in 300 K partially thermalized bath)
    dict(freq=[-160.0], rate=[50.0], hr=[0.07], temp=[0.0]),
    # Site-specific heterogeneous baths
    [
        dict(freq=[150.0], rate=[40.0], hr=[0.08], temp=[77.0]),
        dict(freq=[220.0], rate=[0.0], hr=[0.05], temp=[0.0]),
    ],
])
def test_exact_lindblad_dimer_oracle(bath_spec):
    h = [[0.0, 60.0], [60.0, 90.0]]
    rho0 = [[0.7, 0.25 + 0.1j], [0.25 - 0.1j, 0.3]]
    case = dict(hamiltonian=h, rho0=rho0, bath=bath_spec, dt_out=2.0, t_max=20.0)
    site_baths = [bath_spec, bath_spec] if isinstance(bath_spec, dict) else bath_spec

    times, rhos, _ = solve(
        case, step_fs=4.0, degree=6, arm_rank=12, back_rank=12,
        metric='full', observables=2, max_lags=6, dual_arm_rank=12, dual_back_rank=12,
        bundle_rank=12,
    )
    ref = _dense_lindblad_dimer(h, site_baths, rho0, times, n_fock=8)
    max_err = float(np.max(np.abs(rhos - ref)))
    trace_err = float(np.max(np.abs(np.trace(rhos, axis1=1, axis2=2) - 1.0)))
    herm_err = float(np.max(np.abs(rhos - np.swapaxes(rhos.conj(), 1, 2))))
    assert max_err < 2e-3
    assert trace_err < 1e-13
    assert herm_err < 1e-14


@pytest.mark.parametrize('metric', ['plain', 'local', 'full'])
def test_all_metrics_agree_on_exact_oracle(metric):
    h = [[0.0, 50.0], [50.0, 80.0]]
    rho0 = [[1.0, 0.0], [0.0, 0.0]]
    bath = dict(freq=[140.0], rate=[40.0], hr=[0.07], temp=[77.0])
    case = dict(hamiltonian=h, rho0=rho0, bath=bath, dt_out=2.0, t_max=16.0)
    times, rhos, info = solve(
        case, step_fs=4.0, degree=6, arm_rank=12, back_rank=12,
        metric=metric, observables=2, max_lags=6, dual_arm_rank=12, dual_back_rank=12,
        bundle_rank=12,
    )
    ref = _dense_lindblad_dimer(h, [bath, bath], rho0, times, n_fock=8)
    assert info['metric'] == metric
    assert float(np.max(np.abs(rhos - ref))) < 2e-3
    assert float(np.max(np.abs(np.trace(rhos, axis1=1, axis2=2) - 1.0))) < 1e-13


def test_fast_root_grams_and_vacuum_pinning():
    h = jnp.asarray([[0.0, 40.0, 10.0], [40.0, 60.0, 35.0], [10.0, 35.0, 20.0]], dtype=jnp.float64)
    raw = jnp.asarray([[150.0, 300.0], [50.0, 80.0], [0.08, 0.04], [77.0, 77.0]], dtype=jnp.float64)
    params = gaussian.bath_parameters(raw)
    gates = tuple(gaussian.mode_gates(params, jnp.asarray(8.0), degree=4, adjoint=True))
    prop = tdvp.make_propagator(h)
    roots = comb.canonicalize(comb.shadow_observable_network(jax.random.PRNGKey(3), 3), protect_trace=True)
    arms = comb.initial_arms((15, 15), 3)
    for _ in range(3):
        for s in range(3):
            if s:
                roots[s - 1], roots[s] = comb.shift_right(roots[s - 1], roots[s], protect_trace=True, prefix_sites=s)
            roots[s], arms[s], _ = comb.update_arm(roots[s], arms[s], gates, 8)
        roots = prop(roots, -8.0, 2, 8)

    for s in range(3):
        v = comb.contract_arm(arms[s])
        assert float(jnp.max(jnp.abs(v - jnp.zeros_like(v).at[0].set(1.0)))) == 0.0

    fast = future.root_grams(roots, 8)
    frame = comb.output_frame(roots)
    for s in range(3):
        b = arms[s][0].shape[0]
        rows = []
        for i in range(b):
            local = {k: val[:, i, :] for k, val in roots[s].items()}
            rows.append(comb.contract_matrix(frame[:s] + [local] + frame[s + 1:]).reshape(-1))
        mat = jnp.stack(rows)
        ref = (mat.conj() @ mat.T).real
        assert float(jnp.max(jnp.abs(fast[s][:b, :b] - ref))) < 1e-13


def test_site_specific_variable_mode_counts_and_adaptive_lags():
    h = [[0.0, 50.0, 15.0], [50.0, 80.0, 45.0], [15.0, 45.0, 40.0]]
    rho0 = np.diag([1.0, 0.0, 0.0])
    # Different number of bath modes on each site (1, 3, 2) with fast room-T dephasing
    baths = [
        dict(freq=[140.0], rate=[200.0], hr=[0.25], temp=[300.0]),
        dict(freq=[90.0, 220.0, 410.0], rate=[180.0, 220.0, 250.0], hr=[0.20, 0.12, 0.08], temp=[300.0, 300.0, 300.0]),
        dict(freq=[110.0, 300.0], rate=[200.0, 240.0], hr=[0.22, 0.10], temp=[300.0, 300.0]),
    ]
    case = dict(hamiltonian=h, rho0=rho0, bath=baths, dt_out=4.0, t_max=32.0)

    t_fixed, r_fixed, info_fixed = solve(
        case, step_fs=8.0, degree=4, arm_rank=8, back_rank=8,
        metric='full', observables=2, max_lags=40, stop_tol=0.0,
        dual_arm_rank=8, dual_back_rank=8, bundle_rank=8,
    )
    t_adapt, r_adapt, info_adapt = solve(
        case, step_fs=8.0, degree=4, arm_rank=8, back_rank=8,
        metric='full', observables=2, max_lags=40, stop_tol=5e-3,
        dual_arm_rank=8, dual_back_rank=8, bundle_rank=8,
    )
    assert np.allclose(t_fixed, t_adapt)
    assert not info_fixed['shared_bath']
    assert max(info_adapt['lags_used']) < 40
    assert float(np.max(np.abs(r_fixed - r_adapt))) < 1e-3
    assert float(np.max(np.abs(np.trace(r_adapt, axis1=1, axis2=2) - 1.0))) < 1e-13


def test_tdvp_unitary_trace_and_cbe_invariants():
    rng = np.random.default_rng(11)
    a = rng.standard_normal((6, 6)) + 1j * rng.standard_normal((6, 6))
    h = 35.0 * (a + a.conj().T)
    mpo = tdvp.build_mpo(h)
    v = rng.standard_normal(6) + 1j * rng.standard_normal(6)
    v /= np.linalg.norm(v)
    rho0 = np.outer(v, v.conj())

    # CBE must preserve the state identically while expanding bonds
    roots0 = comb.canonicalize(comb.matrix_network(jnp.asarray(rho0)), protect_trace=True)
    r_envs = [None] * 7
    r_envs[6] = {}
    for s in range(5, 0, -1):
        r_envs[s] = tdvp.update_right_env(r_envs[s + 1], roots0[s], mpo[s])
    q_exp, c_exp = tdvp.expand_bond_cbe(roots0[0], roots0[1], mpo[0], mpo[1], {}, r_envs[2], 8, 3, 1)
    rebuilt = [q_exp, comb.absorb_left(c_exp, roots0[1])] + roots0[2:]
    rho_rebuilt = np.asarray(comb.contract_matrix(comb.output_frame(rebuilt)))
    assert float(np.max(np.abs(rho_rebuilt - rho0))) < 1e-14

    # Unitary accuracy + machine-precision trace even at tiny cap=3
    u = np.asarray(spectral_maps(jnp.asarray(h), jnp.asarray([6.0]))[0])
    ref = u @ rho0 @ u.conj().T
    r_acc = tdvp.apply(list(roots0), mpo, 6.0, center=0, cap=12, k_exp=3, krylov_dim=6)
    got = np.asarray(comb.contract_matrix(comb.output_frame(r_acc)))
    assert float(np.max(np.abs(got - ref))) < 3e-4
    assert abs(np.trace(got) - 1.0) < 1e-13
    assert float(np.max(np.abs(got - got.conj().T))) < 1e-14

    r_tiny = tdvp.apply(list(roots0), mpo, 6.0, center=0, cap=3, k_exp=2, krylov_dim=6)
    got_tiny = np.asarray(comb.contract_matrix(comb.output_frame(r_tiny)))
    assert abs(np.trace(got_tiny) - 1.0) < 1e-13
    assert float(np.max(np.abs(got_tiny - got_tiny.conj().T))) < 1e-14


def test_pluggable_propagator_and_observable():
    h = [[0.0, 55.0, 15.0], [55.0, 90.0, 40.0], [15.0, 40.0, 35.0]]
    rho0 = np.diag([1.0, 0.0, 0.0])
    bath = dict(freq=[130.0, 290.0], rate=[50.0, 70.0], hr=[0.08, 0.04], temp=[77.0, 77.0])
    case = dict(hamiltonian=h, rho0=rho0, bath=bath, dt_out=4.0, t_max=32.0)

    custom_prop = tdvp.make_propagator(jnp.asarray(h), k_exp=3, krylov_dim=8, n_substeps=2)
    def diag_observable(key, n_sites):
        diag = jax.random.normal(key, (n_sites,), dtype=jnp.float64)
        diag = diag - jnp.mean(diag)
        return comb.matrix_network(jnp.diag(diag.astype(jnp.complex128)))

    _, r_default, info_def = solve(
        case, step_fs=8.0, degree=4, arm_rank=8, back_rank=12, metric='full',
        observables=2, max_lags=8, dual_arm_rank=8, dual_back_rank=12, bundle_rank=8,
    )
    _, r_custom, info_cus = solve(
        case, step_fs=8.0, degree=4, arm_rank=8, back_rank=12, metric='full',
        propagator=custom_prop, observable=diag_observable,
        observables=2, max_lags=8, dual_arm_rank=8, dual_back_rank=12, bundle_rank=8,
    )
    assert info_def['backbone_bt'] and info_cus['backbone_bt']
    assert float(np.max(np.abs(r_default - r_custom))) < 5e-4
    assert float(np.max(np.abs(np.trace(r_custom, axis1=1, axis2=2) - 1.0))) < 1e-13
    assert float(np.max(np.abs(r_custom - np.swapaxes(r_custom.conj(), 1, 2)))) < 1e-14


def test_shadow_observable_network_exact():
    for n in (3, 7):
        roots = comb.shadow_observable_network(jax.random.PRNGKey(5), n)
        for root in roots:
            for val in root.values():
                assert val.shape == (1, 1, 1)
        mat = np.asarray(comb.contract_matrix(comb.output_frame(roots)))
        assert float(np.max(np.abs(mat - mat.conj().T))) < 1e-14
        assert abs(np.trace(mat)) < 1e-14
        assert abs(np.linalg.norm(mat) - np.sqrt(n * n - 1.0)) < 1e-13

    h = [[0.0, 50.0, 15.0], [50.0, 80.0, 45.0], [15.0, 45.0, 30.0]]
    rho0 = np.diag([1.0, 0.0, 0.0])
    bath = dict(freq=[140.0, 300.0], rate=[50.0, 80.0], hr=[0.07, 0.04], temp=[77.0, 77.0])
    case = dict(hamiltonian=h, rho0=rho0, bath=bath, dt_out=4.0, t_max=16.0)
    _, rhos, info = solve(
        case, step_fs=8.0, degree=4, arm_rank=8, back_rank=8,
        metric='full', observables=2, max_lags=6,
        dual_arm_rank=6, dual_back_rank=6, bundle_rank=8, backbone_bundle_rank=8,
    )
    assert info['backbone_bt']
    assert float(np.max(np.abs(np.trace(rhos, axis1=1, axis2=2) - 1.0))) < 1e-13
    assert float(np.max(np.abs(rhos - np.swapaxes(rhos.conj(), 1, 2)))) < 1e-14


def test_backbone_bundle_metric_matches_exact_sum_of_squares():
    """Verify uncompressed backbone bundle reproduces exact sum_t |<Z_t, Psi>|^2."""
    n, terms, p_dim = 3, 4, 3
    rng = np.random.default_rng(19)
    # Build random Hermitian-gauge backward backbone MPSs Z_t with physical arm-bundle dim p_dim
    proj_roots = []
    bond_dims = [{0: 1}, {0: 2, 1: 2, 2: 2, 3: 2}, {0: 2, 1: 2, 2: 2, 3: 2}, {3: 1}]
    for s in range(n):
        site_dict = {}
        for l, r in comb.PAIRS:
            partner = (comb.SWAP[l], comb.SWAP[r])
            if (l, r) > partner or (s == 0 and l != 0) or (s == n - 1 and r != 3):
                continue
            sh = (terms, bond_dims[s][l], p_dim, bond_dims[s + 1][r])
            if (l, r) == partner:
                val = jnp.asarray(rng.standard_normal(sh))
            else:
                val = jnp.asarray(rng.standard_normal(sh) + 1j * rng.standard_normal(sh))
            site_dict[l, r] = val
            if (l, r) != partner:
                site_dict[partner] = val.conj()
        proj_roots.append(site_dict)

    # Compress with large cap (exact, no truncation)
    back_tensors, back_heads = future.compress_backbone(proj_roots, cap=64, seed=0)

    # Build a random right-canonical forward backbone state Psi with identity arm overlaps
    psi = []
    for s in range(n):
        root = {}
        for l, r in comb.PAIRS:
            partner = (comb.SWAP[l], comb.SWAP[r])
            if (l, r) > partner or (s == 0 and l != 0) or (s == n - 1 and r != 3):
                continue
            dl = 1 if s == 0 else 2
            dr = 1 if s == n - 1 else 2
            sh = (dl, p_dim, dr)
            if (l, r) == partner:
                val = jnp.asarray(rng.standard_normal(sh))
            else:
                val = jnp.asarray(rng.standard_normal(sh) + 1j * rng.standard_normal(sh))
            root[l, r] = val
            if (l, r) != partner:
                root[partner] = val.conj()
        psi.append(root)
    psi = comb.canonicalize(psi, protect_trace=True)

    # Compute exact brute-force sum_t |<Z_t, Psi>|^2 at bond (1 | 2) on Psi[2]
    # Exact overlap of Z_t with Psi on right suffix [2] and left prefix [0, 1]
    arm_transfers = [jnp.eye(p_dim, dtype=jnp.float64)[1:, :] for _ in range(n)]
    transfer_back = {3: jnp.ones((1, 1), dtype=jnp.float64)}
    reading, weights = tdvp._backbone_step_prep(back_tensors[2], back_heads[2], arm_transfers[2], transfer_back)

    # Compare M @ weight^H @ weight @ M^H against exact sum_t (L_t_gram * <Z_t[2], Psi[2]>)
    left_grams = [{0: jnp.ones((terms, 1, 1), dtype=jnp.float64)}]
    for s in range(n - 1):
        left_grams.append(future._backbone_left_gram_step(left_grams[-1], proj_roots[s]))
    for q in (0, 1, 3):
        blocks = {k: v.reshape(v.shape[0], -1) for k, v in psi[2].items() if k[0] == q}
        mat, _, _ = comb._pack(blocks, 1, real=q in (0, 3))
        seen = mat @ weights[q].conj().T
        got_gram = seen @ seen.conj().T

        # Exact right inner product <Z_t[2], Psi[2]> per row a of Psi[2]
        exact_gram = jnp.zeros_like(got_gram)
        for t in range(terms):
            ov_t = comb.contract('apb,lpb->al', psi[2][q, 3], proj_roots[2][q, 3][t].conj())
            exact_gram = exact_gram + ov_t @ left_grams[2][q][t] @ ov_t.conj().T
        assert float(jnp.max(jnp.abs(got_gram - exact_gram))) < 1e-11

    # Propagate transfer_back to site 1 and verify multi-site contraction + paired (0,1)/(0,2) blocks
    transfer_back = tdvp._backbone_carry(reading, psi[2])
    _, weights1 = tdvp._backbone_step_prep(back_tensors[1], back_heads[1], arm_transfers[1], transfer_back)
    for q in (0, 1, 3):
        blocks = {k: v.reshape(v.shape[0], -1) for k, v in psi[1].items() if k[0] == q}
        mat, _, _ = comb._pack(blocks, 1, real=q in (0, 3))
        seen = mat @ weights1[q].conj().T
        got_gram = seen @ seen.conj().T

        exact_gram = jnp.zeros_like(got_gram)
        for t in range(terms):
            ov_t = jnp.zeros((mat.shape[0], left_grams[1][q].shape[1]), dtype=jnp.complex128)
            for (l_key, r_key), core1 in psi[1].items():
                if l_key != q:
                    continue
                # Suffix overlap at site 2 for charge r_key
                ov2 = comb.contract('bpc,upc->bu', psi[2][r_key, 3], proj_roots[2][r_key, 3][t].conj())
                tmp = comb.contract('apb,bu->apu', core1, ov2)
                ov_t = ov_t + comb.contract('apu,lpu->al', tmp, proj_roots[1][q, r_key][t].conj())
            exact_gram = exact_gram + ov_t @ left_grams[1][q][t] @ ov_t.conj().T
        assert float(jnp.max(jnp.abs(got_gram - exact_gram))) < 1e-11



def test_whiten_metric_bounded_conditioning():
    """Verify whiten_metric bounds full cond(W_m) <= sqrt(max(1, ||M_m||) / reg) on weak/dead modes."""
    d = 15
    v = np.zeros(d - 1); v[0] = 1.0; v[1] = 1e-4
    m0 = np.eye(d); m0[1:, 1:] = np.outer(v, v)            # rank-1 mode
    m1 = np.eye(d); m1[1:, 1:] = 1e-16 * np.outer(v, v)    # near-dead high-freq mode
    m2 = np.eye(d); m2[1:, 1:] = 0.0                        # exact zero mode
    metric = jnp.asarray(np.stack([m0, m1, m2]))
    reg = 1e-4
    w, wi, ready, min_eig = future.whiten_metric(metric, reg=reg)
    assert bool(jnp.all(ready))
    assert float(jnp.min(min_eig)) >= reg * 0.99
    for i in range(3):
        wm, wim = np.asarray(w[i]), np.asarray(wi[i])
        assert float(np.max(np.abs(wm @ wim - np.eye(d)))) < 1e-12
        assert np.linalg.cond(wm) <= 1.05 / np.sqrt(reg)
        assert np.linalg.cond(wm[1:, 1:]) <= 1.05 / np.sqrt(reg)


def test_dual_guide_matches_exact_oracle():
    """Verify optional symmetric P->Q dual_guide matches the exact Lindblad dimer oracle."""
    h = [[0.0, 60.0], [60.0, 90.0]]
    rho0 = [[0.7, 0.25 + 0.1j], [0.25 - 0.1j, 0.3]]
    bath = dict(freq=[150.0], rate=[40.0], hr=[0.08], temp=[77.0])
    case = dict(hamiltonian=h, rho0=rho0, bath=bath, dt_out=2.0, t_max=20.0)
    times, rhos, info = solve(
        case, step_fs=4.0, degree=6, arm_rank=12, back_rank=12,
        metric='full', observables=2, max_lags=6, dual_arm_rank=12, dual_back_rank=12,
        bundle_rank=12, dual_guide=True,
    )
    ref = _dense_lindblad_dimer(h, [bath, bath], rho0, times, n_fock=8)
    assert info['metric'] == 'full'
    assert float(np.max(np.abs(rhos - ref))) < 2e-3
    assert float(np.max(np.abs(np.trace(rhos, axis1=1, axis2=2) - 1.0))) < 1e-13
    assert float(np.max(np.abs(rhos - np.swapaxes(rhos.conj(), 1, 2)))) < 1e-14


def test_wh_identities_and_cut_trace():
    """Verify Wigner-Hermite exact adjoint/trace/readout identities and cut_trace invariants."""
    raw = jnp.asarray([
        [120.0, -85.0, 240.0, 1143.0],
        [45.0, 30.0, 0.0, 10.09],
        [0.12, 0.08, 0.05, 0.1638],
        [77.0, 0.0, 300.0, 300.0],
    ], dtype=jnp.float64)
    params = gaussian.bath_parameters(raw)
    fwd = gaussian.wh_mode_gates(params, jnp.asarray(8.0), degree=6, adjoint=False)
    adj = gaussian.wh_mode_gates(params, jnp.asarray(8.0), degree=6, adjoint=True)
    t_vec = gaussian.wh_trace_vector(6)
    assert float(jnp.max(jnp.abs(adj - fwd.swapaxes(-1, -2).conj()))) < 1e-14
    assert float(jnp.max(jnp.abs(jnp.einsum('a,mab->mb', t_vec, fwd[:, 0].real) - t_vec))) < 1e-14
    assert float(jnp.max(jnp.abs(jnp.einsum('a,mab->mb', t_vec, fwd[:, 3].real) - t_vec))) < 1e-14
    rows = gaussian.wh_coherence_rows(params, jnp.asarray([8.0]), degree=6)[0]
    assert float(jnp.max(jnp.abs(rows - jnp.einsum('a,mab->mb', t_vec.astype(jnp.complex128), fwd[:, 1])))) < 1e-14
    # Strictly bounded Hilbert-Schmidt norms even on strong high-freq displacement
    assert float(jnp.max(jnp.linalg.norm(fwd[:, 3], ord=2, axis=(-2, -1)))) < 1.15
    assert float(jnp.max(jnp.linalg.norm(fwd[:, 1], ord=2, axis=(-2, -1)))) < 1.15

    rng = np.random.default_rng(13)
    mat = jnp.asarray(rng.standard_normal((12, 24)))
    t_col = jnp.asarray(rng.standard_normal((24,)))
    wt = jnp.asarray(rng.standard_normal((10, 24)))
    for w in (None, wt):
        left, right = comb.cut_covector(mat, t_col, cap=6, weight=w)
        assert float(jnp.max(jnp.abs(right @ right.T - jnp.eye(6)))) < 1e-13
        assert float(jnp.linalg.norm((left @ right) @ t_col - mat @ t_col)) < 1e-13
        assert float(jnp.linalg.norm(left @ right)) <= float(jnp.linalg.norm(mat)) + 1e-12


@pytest.mark.parametrize('metric', ['plain', 'full'])
def test_wh_exact_lindblad_dimer_oracle(metric):
    """Verify unified thermal WH basis matches exact Lindblad oracle for both plain and full BT."""
    h = [[0.0, 60.0], [60.0, 90.0]]
    rho0 = [[0.7, 0.25 + 0.1j], [0.25 - 0.1j, 0.3]]
    baths = [
        dict(freq=[150.0], rate=[40.0], hr=[0.08], temp=[77.0]),
        dict(freq=[220.0], rate=[0.0], hr=[0.05], temp=[0.0]),
    ]
    case = dict(hamiltonian=h, rho0=rho0, bath=baths, dt_out=2.0, t_max=20.0)
    times, rhos, info = solve(
        case, step_fs=4.0, degree=6, arm_rank=12, back_rank=12,
        metric=metric, observables=2, max_lags=6, dual_arm_rank=12,
        dual_back_rank=12, bundle_rank=12, basis='wh',
    )
    ref = _dense_lindblad_dimer(h, baths, rho0, times, n_fock=8)
    assert info['basis'] == 'wh'
    assert float(np.max(np.abs(rhos - ref))) < 2e-3
    assert float(np.max(np.abs(np.trace(rhos, axis1=1, axis2=2) - 1.0))) < 1e-13
    assert float(np.max(np.abs(rhos - np.swapaxes(rhos.conj(), 1, 2)))) < 1e-14


def test_tdvp_localized_quench_locality():
    """Verify trace-pinned CBE on a localized state preserves light-cone locality (zero teleportation)."""
    from scipy.linalg import expm
    n_sites = 25
    i0 = n_sites // 2
    v_cm = 83.0 * 8.0655442938
    h = np.diag(np.full(n_sites - 1, v_cm), 1)
    h = h + h.T
    rho0 = np.zeros((n_sites, n_sites), dtype=np.complex128)
    rho0[i0, i0] = 1.0
    mpo = tdvp.build_mpo(h)
    roots = comb.canonicalize(comb.matrix_network(rho0), protect_trace=True)
    for _ in range(5):
        roots = tdvp.apply(roots, mpo, 2.0, center=0, cap=12, k_exp=2, krylov_dim=6)
    rho = np.asarray(comb.contract_matrix(comb.output_frame(roots)))
    p = np.real(np.diag(rho))
    disp = np.arange(n_sites, dtype=np.float64) - float(i0)
    msd = float(p @ (disp ** 2) - (p @ disp) ** 2)
    u = expm(-1j * (h * gaussian.CM_TO_RAD_FS) * 10.0)
    p_ref = np.abs(u[:, i0]) ** 2
    msd_ref = float(p_ref @ (disp ** 2))
    assert float(abs(p[0]) + abs(p[-1])) < 1e-5
    assert abs(msd - msd_ref) < 2e-2
    assert abs(float(np.sum(p)) - 1.0) < 1e-13


def test_custom_gates_full_bt_identity():
    """Verify custom_gates (brownian_pair_gate) with W_Q whitening matches mode_gates to 1e-13."""
    n_sites = 5
    h = np.diag(np.full(n_sites - 1, 120.0), 1)
    h = h + h.T
    rho0 = np.zeros((n_sites, n_sites), dtype=np.complex128)
    rho0[2, 2] = 1.0
    om = np.array([250.0, 1200.0])
    rate = np.array([30.0, 40.0])
    hr = np.array([0.4, 0.15])
    temp = np.array([300.0, 300.0])
    bath = dict(freq=om, rate=rate, hr=hr, temp=temp)
    case = dict(hamiltonian=h, rho0=rho0, bath=bath, dt_out=2.0, t_max=10.0)
    _, rhos_ref, _ = solve(
        case, step_fs=2.0, degree=6, arm_rank=10, back_rank=10,
        metric='full', max_lags=6, dual_arm_rank=6, dual_back_rank=6,
        bundle_rank=10, backbone_bt=True, dual_guide=True,
    )
    coth = 1.0 / np.tanh(om / (2.0 * gaussian.KB_CM_PER_K * temp))
    amp = hr * (om * gaussian.CM_TO_RAD_FS) ** 2
    gf = jnp.stack([
        gaussian.brownian_pair_gate(
            om[k] * gaussian.CM_TO_RAD_FS, rate[k] * gaussian.CM_TO_RAD_FS,
            amp[k] * coth[k], 0.0, amp[k], 0.0, 2.0, degree=6, adjoint=False,
        )
        for k in range(2)
    ], axis=0)
    gb = jnp.stack([
        gaussian.brownian_pair_gate(
            om[k] * gaussian.CM_TO_RAD_FS, rate[k] * gaussian.CM_TO_RAD_FS,
            amp[k] * coth[k], 0.0, amp[k], 0.0, 2.0, degree=6, adjoint=True,
        )
        for k in range(2)
    ], axis=0)
    _, rhos_got, _ = solve(
        case, step_fs=2.0, degree=6, arm_rank=10, back_rank=10,
        metric='full', max_lags=6, dual_arm_rank=6, dual_back_rank=6,
        bundle_rank=10, backbone_bt=True, dual_guide=True,
        custom_gates=(gf, gb), skip_whitening=False,
    )
    assert float(np.max(np.abs(rhos_got - rhos_ref))) < 1e-7


def test_unprotected_plain_svd_exact_and_trace_drift():
    """Verify protect_trace=False matches exact oracle at large rank (incl. interior readout) and drifts at small rank."""
    h = [[0.0, 60.0], [60.0, 90.0]]
    rho0 = [[0.7, 0.25 + 0.1j], [0.25 - 0.1j, 0.3]]
    baths = [
        dict(freq=[150.0], rate=[40.0], hr=[0.08], temp=[77.0]),
        dict(freq=[220.0], rate=[0.0], hr=[0.05], temp=[0.0]),
    ]
    case = dict(hamiltonian=h, rho0=rho0, bath=baths, dt_out=2.0, t_max=20.0)
    ref = _dense_lindblad_dimer(h, baths, rho0, np.arange(0.0, 20.1, 2.0), n_fock=8)

    _, r_big, info_big = solve(
        case, step_fs=4.0, degree=6, arm_rank=20, back_rank=16,
        metric='plain', basis='wh', protect_trace=False,
    )
    assert not info_big['protect_trace']
    assert float(np.max(np.abs(r_big - ref))) < 2e-3
    assert float(np.max(np.abs(np.trace(r_big, axis1=1, axis2=2) - 1.0))) < 1e-6

    _, r_small, _ = solve(
        case, step_fs=4.0, degree=6, arm_rank=2, back_rank=2,
        metric='plain', basis='wh', protect_trace=False,
    )
    assert float(np.max(np.abs(np.trace(r_small, axis1=1, axis2=2) - 1.0))) > 1e-4

    with pytest.raises(ValueError, match='protect_trace'):
        solve(case, step_fs=4.0, degree=6, arm_rank=8, back_rank=8, metric='full', basis='wh', protect_trace=False)


def test_fock_basis_and_tebd_exact_oracles():
    """Verify thermal-anchored Fock basis and 2nd-order swap-network TEBD against exact Lindblad/expm oracles."""
    from scipy.linalg import expm
    from tnbt import tebd

    h = [[0.0, 60.0], [60.0, 90.0]]
    rho0 = [[0.7, 0.25 + 0.1j], [0.25 - 0.1j, 0.3]]
    baths = [
        dict(freq=[150.0], rate=[40.0], hr=[0.08], temp=[77.0]),
        dict(freq=[220.0], rate=[0.0], hr=[0.05], temp=[0.0]),
    ]
    case = dict(hamiltonian=h, rho0=rho0, bath=baths, dt_out=2.0, t_max=20.0)
    ref = _dense_lindblad_dimer(h, baths, rho0, np.arange(0.0, 20.1, 2.0), n_fock=8)

    for metric in ('plain', 'full'):
        _, r_fock, info = solve(
            case, step_fs=4.0, degree=6, arm_rank=12, back_rank=12,
            metric=metric, basis='fock', skip_whitening=True, max_lags=6,
            dual_arm_rank=12, dual_back_rank=12, bundle_rank=12,
        )
        assert info['basis'] == 'fock'
        assert float(np.max(np.abs(r_fock - ref))) < 2e-3
        assert float(np.max(np.abs(np.trace(r_fock, axis1=1, axis2=2) - 1.0))) < 1e-13

    # 5-site dense all-to-all closed TEBD O(dt^2) convergence + trace/Hermiticity
    rng = np.random.default_rng(7)
    a = rng.normal(size=(5, 5)) * 60.0
    h5 = 0.5 * (a + a.T)
    psi = rng.normal(size=5) + 1j * rng.normal(size=5)
    psi /= np.linalg.norm(psi)
    rho5 = np.outer(psi, psi.conj())
    u5 = expm(-1j * h5 * gaussian.CM_TO_RAD_FS * 8.0)
    ref5 = u5 @ rho5 @ u5.conj().T
    errs = []
    for nsub in (1, 2):
        prop = tebd.make_propagator(h5, n_substeps=nsub, protect_trace=True)
        roots = comb.canonicalize(comb.matrix_network(rho5), protect_trace=True)
        roots = prop(roots, 8.0, 0, cap=16)
        got = np.asarray(comb.observe(comb.output_frame(roots), jnp.eye(5, dtype=jnp.complex128)))
        assert abs(float(np.trace(got).real) - 1.0) < 1e-13
        assert float(np.max(np.abs(got - got.conj().T))) < 1e-14
        errs.append(float(np.max(np.abs(got - ref5))))
    assert errs[0] < 5e-3 and errs[1] < errs[0] / 3.5

    # Open dimer TEBD + BT vs exact Lindblad oracle
    _, r_tebd, _ = solve(
        case, step_fs=4.0, degree=6, arm_rank=10, back_rank=10, metric='full',
        skip_whitening=True, max_lags=6, dual_arm_rank=10, dual_back_rank=10,
        bundle_rank=10, propagator=tebd.make_propagator(h, n_substeps=1, protect_trace=True),
    )
    assert float(np.max(np.abs(r_tebd - ref))) < 2e-3
    assert float(np.max(np.abs(np.trace(r_tebd, axis1=1, axis2=2) - 1.0))) < 1e-13


def test_biorthogonal_dual_basis_invariants():
    """Verify generic biorthogonal adjoint `(S G S^-1)^H` + pullback across Fock, whitening, guide, and custom_gates."""
    raw = jnp.asarray([
        [150.0, 220.0],
        [0.0, 40.0],
        [0.08, 0.05],
        [0.0, 77.0],
    ], dtype=jnp.float64)
    params = gaussian.bath_parameters(raw)
    nb = 5
    d = nb * nb
    s_mat, s_inv = gaussian.fock_to_ortho(params, degree=nb)
    eye = jnp.broadcast_to(jnp.eye(d), (2, d, d))
    assert float(jnp.max(jnp.abs(s_mat @ s_inv - eye))) < 1e-14
    assert float(jnp.max(jnp.abs(s_inv @ s_mat - eye))) < 1e-14
    e0 = jnp.zeros((2, d)).at[:, 0].set(1.0)
    assert float(jnp.max(jnp.abs(s_mat[:, 0, :] - e0))) < 1e-14

    g_fwd = gaussian.fock_mode_gates(params, jnp.asarray(4.0), degree=nb, adjoint=False)
    g_naive = gaussian.fock_mode_gates(params, jnp.asarray(4.0), degree=nb, adjoint=True)
    g_dual = gaussian.dual_basis_maps(g_fwd, s_mat, s_inv)

    # Unitary mode (index 0, rate=0): biorthogonal dual is strictly isometric (norm == 1); naive exceeds 1.
    for q in range(4):
        assert abs(float(jnp.linalg.norm(g_dual[0, q], ord=2)) - 1.0) < 1e-12
    assert float(jnp.linalg.norm(g_naive[0, 1], ord=2)) > 1.05

    # Exact biorthogonal pairing <d_g | S G_fwd c> == <G_dual d_g | S c>
    rng = np.random.default_rng(23)
    dg = jnp.asarray(rng.standard_normal((2, d)) + 1j * rng.standard_normal((2, d)))
    cf = jnp.asarray(rng.standard_normal((2, d)) + 1j * rng.standard_normal((2, d)))
    for q in range(4):
        lhs = jnp.einsum('ma,mab,mbc,mc->m', dg.conj(), s_mat, g_fwd[:, q], cf)
        rhs = jnp.einsum('mb,mab,mac,mc->m', dg.conj(), g_dual[:, q].conj(), s_mat, cf)
        assert float(jnp.max(jnp.abs(lhs - rhs))) < 1e-13

    # End-to-end exact Lindblad dimer oracle: biorthogonal vs euclidean, whitening on/off, dual_guide, custom_gates
    h = [[0.0, 60.0], [60.0, 90.0]]
    rho0 = [[0.7, 0.25 + 0.1j], [0.25 - 0.1j, 0.3]]
    bath = dict(freq=[150.0], rate=[0.0], hr=[0.08], temp=[0.0])
    case = dict(hamiltonian=h, rho0=rho0, bath=bath, dt_out=4.0, t_max=20.0)
    ref = _dense_lindblad_dimer(h, [bath, bath], rho0, np.arange(0.0, 20.1, 4.0), n_fock=8)

    for dm in ('biorthogonal', 'euclidean'):
        for skip_w in (True, False):
            _, r_out, info = solve(
                case, step_fs=4.0, degree=nb, arm_rank=12, back_rank=12,
                metric='full', basis='fock', skip_whitening=skip_w, max_lags=6,
                dual_arm_rank=10, dual_back_rank=10, bundle_rank=10,
                dual_metric=dm, dual_guide=(dm == 'biorthogonal' and not skip_w),
            )
            assert info['dual_metric'] == dm
            assert float(np.max(np.abs(r_out - ref))) < 2.5e-3
            assert float(np.max(np.abs(np.trace(r_out, axis1=1, axis2=2) - 1.0))) < 1e-13

    # Explicit custom dual_transform matches automatic Fock biorthogonal identically
    p1 = gaussian.bath_parameters(jnp.asarray([[150.0], [0.0], [0.08], [0.0]], dtype=jnp.float64))
    s1, si1 = gaussian.fock_to_ortho(p1, degree=nb)
    gf1 = gaussian.fock_mode_gates(p1, jnp.asarray(4.0), degree=nb, adjoint=False)
    gb1 = gaussian.fock_mode_gates(p1, jnp.asarray(4.0), degree=nb, adjoint=True)
    _, r_auto, _ = solve(
        case, step_fs=4.0, degree=nb, arm_rank=10, back_rank=10, metric='full',
        basis='fock', skip_whitening=False, max_lags=6, dual_arm_rank=8,
        dual_back_rank=8, bundle_rank=8, dual_metric='biorthogonal',
    )
    _, r_custom, _ = solve(
        case, step_fs=4.0, degree=nb, arm_rank=10, back_rank=10, metric='full',
        skip_whitening=False, max_lags=6, dual_arm_rank=8,
        dual_back_rank=8, bundle_rank=8, custom_gates=(gf1, gb1),
        dual_metric='biorthogonal', dual_transform=(s1, si1),
    )
    assert float(np.max(np.abs(r_auto - r_custom))) < 1e-12

    with pytest.raises(ValueError, match='dual_metric'):
        solve(case, step_fs=4.0, degree=nb, metric='full', basis='fock', dual_metric='invalid')
