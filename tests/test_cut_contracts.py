"""Physical cut and input contracts from the TNBT release review."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.jax_checks import finish_dispatch
from tnbt import LocalMetric, bath, bt, solve, solve_manybody
from tnbt.tn import comb_1ex, comb_multi, comb_pauli, sector_cut, sector_electronic, sector_sweep
from tnbt.tn.arm import bundle_overlap


@pytest.mark.parametrize('shape', [(16, 9), (64, 7), (7, 64)])
def test_truncated_svd_preserves_empty_sector_rows(shape):
    rng = np.random.default_rng(151)
    matrix = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    empty = [0, 2, 4]
    matrix[empty] = 0.
    left, right = bt.cut(jnp.asarray(matrix), cap=3, active=True)
    np.testing.assert_array_equal(np.asarray(left)[empty], 0.)
    singular = np.linalg.svd(matrix, compute_uv=False)
    tol = max(shape) * np.finfo(matrix.dtype).eps
    np.testing.assert_allclose(np.linalg.norm(matrix - left @ right), np.linalg.norm(singular[3:]), rtol=tol)
    np.testing.assert_allclose(right @ right.conj().T, np.eye(3), atol=tol, rtol=0.)


def test_pauli_primal_arm_marginal_uses_hilbert_schmidt_metric():
    a = comb_pauli.pauli_alpha(2)
    left = jnp.zeros((1, 4, 2, 2)).at[0, 0, 0, 0].set(1).at[0, 3, 1, 1].set(a)
    right = jnp.zeros((2, 4, 1, 1)).at[0, 0, 0, 0].set(1).at[1, 3, 0, 0].set(a)
    grams, _ = comb_pauli.root_grams((left, right), 2, primal=True)
    np.testing.assert_allclose(grams[0], np.eye(2) / 4, atol=1e-15)


def test_cached_guide_matches_target_geometry_and_controls():
    h = np.diag([0., 10.])
    b = dict(freq=[230.], rate=[20.], hr=[0.22], temp=[0.])
    case = dict(hamiltonian=h, rho0=np.eye(2)/2, bath=b, dt_out=4., t_max=4.)
    params = [bath.bath_parameters(bath.normalize_bath(b, 2)[0][0])]
    observables = [np.diag([1., -1.])]
    kw = dict(step_fs=4., degree=2, arm_rank=2, back_rank=2, k_exp=0)
    weights = dict(max_lags=1, dual_arm_rank=2, dual_back_rank=2, bundle_rank=2, backbone_bundle_rank=2)
    metrics = bath.metric('bargmann', params, True, 2, n_sites=2)
    gates = bath.step_gates('bargmann', params, True, 4., 2, n_sites=2, adjoint=True, metrics=metrics)
    step = comb_1ex.bind_backbone(comb_1ex.make_tdvp_propagator(h, k_exp=0))
    guide = comb_1ex.build_future(gates, metrics, step, 4., observables=observables, **weights)

    def guided_step(roots, arms, duration, center, rank, *, exact, back_bundle, arm_transfers):
        if duration == -2.:
            assert back_bundle is guide['back_bundle']
            for basis, arm, transfer in zip(guide['back_arm_bases'], arms, arm_transfers):
                np.testing.assert_allclose(transfer, bundle_overlap(basis, arm), rtol=0., atol=1e-14)
        return step(roots, arms, duration, center, rank, exact=exact,
                    back_bundle=back_bundle, arm_transfers=arm_transfers)

    comb_1ex.build_future(gates, metrics, guided_step, 4., observables=observables, guide=guide, **weights)
    reference = solve(case, observables=observables, **kw, **weights)[1]
    _, supplied, info = solve(case, future_metric=guide, **kw)
    np.testing.assert_allclose(supplied, reference, atol=1e-14)
    assert 'application_preparation' in info
    _, _, transferred = solve(case | {'t_max': 0.}, future_metric=guide, **(kw | {'step_fs': 2.}))
    assert transferred['training_step_fs'] == 4. and transferred['step_fs'] == 2.
    with pytest.raises(ValueError, match='future_metric'):
        solve(case, future_metric=guide, observability='none', **kw)
    with pytest.raises(ValueError, match='dimensions'):
        solve(case, future_metric=guide, **(kw | {'degree': 3}))
    mpo = comb_pauli.build_ising_mpo(2, 0., 0.)
    with pytest.raises(ValueError, match='future_metric'):
        solve_manybody(mpo, mpo, comb_pauli.all_excited_roots(2), 0., 1., future_metric=guide, observability='trace_only')


def test_custom_gates_preserve_rephased_hermitian_coordinates():
    b = dict(freq=[230.], rate=[20.], hr=[.22], temp=[0.])
    params = [bath.bath_parameters(bath.normalize_bath(b, 2)[0][0])]
    g = bath.step_gates('bargmann', params, True, 8., 1, n_sites=2)[0]
    s = jnp.diag(jnp.array([1., 1j, 1.]))
    inv = s.conj().T
    case = dict(hamiltonian=np.array([[0.,60.],[60.,95.]]), rho0=np.full((2,2),.5),
                bath=b, dt_out=8., t_max=16.)
    kw = dict(observability='none', step_fs=8., degree=1, back_rank=8, arm_rank=8, k_exp=0)
    native = solve(case, **kw)[1]
    changed = solve(case, custom_gates=(inv @ g @ s, None), custom_metric=(s, inv), **kw)[1]
    np.testing.assert_allclose(changed, native, atol=1e-13, rtol=0)
    with pytest.raises(ValueError, match='Fock'):
        solve(case | {'bath': None}, basis='fock', custom_gates=(g, None), **kw)


def test_compiled_infeasible_constraints_fail_at_public_cut():
    def truncate(m, exact):
        return bt.cut(m, cap=1, exact=exact)
    with pytest.raises((ValueError, jax.errors.JaxRuntimeError), match='independent exact constraints'):
        finish_dispatch(jax.jit(truncate), jnp.eye(3), jnp.eye(3)[:2])


def test_weighted_cut_at_a_three_branch_center():
    """A three-leaf tree supplies its physical cut directly to BT."""
    rng = np.random.default_rng(19)
    leaves = [np.linalg.qr(rng.normal(size=(d + 2, d)))[0] for d in (5, 3, 2)]
    center = rng.normal(size=(5, 3, 2))
    channels = rng.normal(size=(3, 7))
    trace = rng.normal(size=7)
    matrix = center.reshape(5, 6).T
    a, b, c = leaves
    weight = channels @ a
    exact = a.T @ trace
    left, right = bt.cut(matrix, cap=2, exact=exact, weight=weight)
    reduced = np.asarray(left @ right).T.reshape(center.shape)
    error = np.einsum('pa,qb,rc,abc->pqr', a, b, c, center - reduced)
    np.testing.assert_allclose(np.einsum('p,pqr->qr', trace, error), 0., atol=1e-13)

    # The protected row consumes one direction. The remaining optimum is
    # the rank-one approximation of the weighted perpendicular block.
    unit = exact / np.linalg.norm(exact)
    residual = matrix - np.outer(matrix @ unit, unit)
    sigma = np.linalg.svd(residual @ weight.T, compute_uv=False)
    observed = np.einsum('kp,pqr->kqr', channels, error)
    np.testing.assert_allclose(np.linalg.norm(observed), np.linalg.norm(sigma[1:]), rtol=1e-13)


def test_backbone_only_guide_transports_the_actual_bath_overlap():
    from tnbt.tn import comb
    r0 = jnp.zeros((1, 4, 1, 1)).at[0, 0, 0, 0].set(1.)
    r1 = jnp.zeros((1, 4, 2, 1)).at[0, 1, 0, 0].set(1.)
    # The same physical bath vector in two virtual gauges.
    traces = []
    for perm in ([0, 1], [1, 0]):
        indices = jnp.asarray(perm)
        roots = (r0, r1[:, :, indices, :])
        arms = ((), (jnp.eye(2)[indices, :, None],))
        grams, _ = comb_pauli.root_grams(roots, 2)
        guide = comb.fit_samples(
            [((roots, arms), grams)], 2, 2,
            lambda samples, overlaps: comb_pauli._project_and_compress_backbone(
                samples, overlaps, 2, 2, 0, False),
            arm_bt=False, backbone_bt=True,
        )
        assert guide['bundles'] is None
        transfer = comb.initial_overlaps(guide, arms)[1]
        tensors, heads = guide['back_bundle']
        _, weight = comb_pauli._backbone_step_prep(tensors[1], heads[1], transfer, jnp.ones((1, 1)))
        traces.append(np.linalg.norm(weight @ roots[1].reshape(-1)))
    assert traces[0] > 0.
    np.testing.assert_allclose(traces[1], traces[0], atol=1e-14)


@pytest.mark.parametrize('batched', [False, True])
def test_optical_backbone_only_guide_updates_arm_overlaps(monkeypatch, batched):
    h = np.array([[0., 60.], [60., 95.]])
    b = dict(freq=[230.], rate=[20.], hr=[.22], temp=[0.])
    prep = comb_multi.prepare_propagator(h, b, 4., degree=2)
    vacuum = comb_multi.vacuum_network(2)
    states = [(comb_multi.kick_ket(vacuum, mu), prep['boundaries'][0])
              for mu in (np.array([1., .3]), np.array([.2, 1.]))]
    guide = comb_multi.build_observability_from_states(states, prep['mode_counts'], bundle_rank=2)
    guide['bundles'] = None
    roots, arms = comb_multi.stack_states(states, arm_rank=2) if batched else states[0]
    observed = []
    electronic = sector_sweep.apply

    def record(*args, **options):
        observed.append(tuple(options['overlaps']))
        return electronic(*args, **options)

    monkeypatch.setattr(sector_sweep, 'apply', record)
    roots, arms = comb_multi.evolve_state(roots, arms, h, b, 1, 4., arm_rank=2, back_rank=2,
                                         k_exp=0, fut=guide, prebuilt=prep, batched=batched)
    overlap = jax.vmap(bundle_overlap, in_axes=(None, 0)) if batched else bundle_overlap
    for basis, arm, width, actual in zip(guide['back_arm_bases'], arms, comb_multi.arm_widths(roots), observed[-1]):
        expected = overlap(basis, arm)[..., :width]
        # Compare the physical lanes of a possibly padded compute panel.
        if batched:
            actual = actual[:expected.shape[0]]
        np.testing.assert_allclose(actual, np.broadcast_to(expected, actual.shape), rtol=0., atol=1e-13)


def test_complex_trace_covector_is_evaluated_in_its_physical_frame():
    """A rank-one arm split and both unweighted readouts preserve tᴴ c."""
    from tnbt.tn import arm

    s = jnp.diag(jnp.array([1., 1j]))
    inv = s.conj().T
    physical_trace = jnp.ones(2) / jnp.sqrt(2.)
    trace = s.conj().T @ physical_trace
    center = jnp.diag(jnp.array([2., 1.], dtype=s.dtype))
    core = inv.T[:, :, None]
    packed = jnp.pad(core[None], ((0, 0), (0, 0), (0, 0), (0, 1)))
    gates = jnp.broadcast_to(jnp.eye(2, dtype=s.dtype), (1, 4, 2, 2))
    centers, reduced, _, log_tau = arm.advance_gaussian_arm(
        (center,), packed, gates, (0,), cap=1, exact=trace,
        metric=LocalMetric(s, inv, trace_vec=trace), hermitian=False,
    )
    expected = center @ physical_trace
    actual = centers[0] @ reduced[0, :, :, 0] @ trace.conj()
    np.testing.assert_allclose(actual, expected, rtol=0., atol=1e-14)
    np.testing.assert_allclose(centers[0][:, 0] * jnp.exp(log_tau), expected, rtol=0., atol=1e-14)

    roots = [{(0, 3): jnp.diag(center).reshape(1, 2, 1)}]
    frame = comb_1ex.output_frame(roots, [(core,)], [trace])
    pauli = jnp.zeros((1, 4, 2, 1), dtype=s.dtype).at[0, 0, :, 0].set(jnp.diag(center))
    reduced_pauli = comb_pauli.reduced_frame([pauli], [(core,)], [(trace,)])
    np.testing.assert_allclose(frame[0][0, 3][0, 0], expected.sum(), rtol=0., atol=1e-14)
    np.testing.assert_allclose(reduced_pauli[0][0, 0, 0], expected.sum(), rtol=0., atol=1e-14)


def test_fixed_signature_expander_preserves_physical_and_weighted_cuts():
    """Extension hooks can delegate complete sectors and budgeted returns to the adapter."""
    from functools import partial, wraps

    h = np.array([[0., 65., 10.], [65., 115., -30.], [10., -30., 40.]])
    v = np.array([1., 2j, -1.]) / np.sqrt(6.)
    case = dict(hamiltonian=h, rho0=np.outer(v, v.conj()), dt_out=4., t_max=8.,
                bath=dict(freq=[170.], rate=[19.], hr=[.12], temp=[80.]))
    options = dict(step_fs=4., degree=3, arm_rank=2, back_rank=2, observability='full',
                   observables=[np.diag([1., 0., -1.])], max_lags=2, stop_tol=0.,
                   dual_arm_rank=2, dual_back_rank=2, bundle_rank=2, backbone_bundle_rank=2)
    calls, returns = [], []

    def fixed(left, right, w_l, w_r, el, er, cap, extra, prefix, *, exact):
        calls.append(extra)
        return comb_1ex.split_right(left, exact=exact, prefix_sites=prefix)

    @wraps(fixed)
    def delegated(*args, **kwargs):
        return fixed(*args, **kwargs)

    def explicit(left, right, w_l, w_r, el, er, cap, extra, prefix, *, exact, full, selected=None):
        if selected is not None:
            returns.append(1)
            return selected
        return comb_1ex.split_right(left, exact=exact, prefix_sites=prefix, full=full, budget=cap)

    _, actual, _ = solve(case, expander=partial(delegated), **options)
    _, expected, info = solve(case, expander=explicit, **options)
    assert calls and returns and info['backbone_bt']
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)


def test_tdvp_startup_is_invariant_under_backbone_padding():
    mpo = comb_pauli.build_ising_mpo(3, .8, 1., h_z=.2)
    compact = comb_pauli.canonicalize(comb_pauli.all_polarized_roots(3), exact=None)
    padded = [
        jnp.pad(a, ((0, 2 if i else 0), (0, 0), (0, 0), (0, 2 if i < 2 else 0)))
        for i, a in enumerate(compact)
    ]

    def state(roots):
        evolved = comb_pauli.apply_tdvp(roots, mpo, .25, 0, cap=3, k_exp=2, krylov_dim=8, exact=None)
        a, b, c = comb_pauli.vacuum_frame(evolved)
        return jnp.einsum('pa,aqb,br->pqr', a[0], b, c[..., 0])

    np.testing.assert_allclose(state(compact), state(padded), atol=1e-12, rtol=0)


def test_fractional_readout_uses_the_same_trace_as_a_full_step():
    b = dict(freq=[200.], rate=[15.], hr=[0.], temp=[0.])
    rho = np.full((2, 2), .5)
    case = dict(hamiltonian=np.zeros((2, 2)), rho0=rho, bath=b, dt_out=1., t_max=2.)
    eye = jnp.eye(3)
    metric = LocalMetric(eye / 2, eye * 2, eye[0] / 2, eye[0] * 2)
    _, trajectory, _ = solve(case, degree=1, step_fs=2., observability='none', custom_metric=metric)
    np.testing.assert_allclose(trajectory, np.broadcast_to(rho, trajectory.shape), rtol=0., atol=1e-14)


def test_closed_optical_evolution_has_no_arm_support_buffer(monkeypatch):
    from tnbt import linear_absorption, solve_2des
    from tnbt.evolve import tdvp

    def unexpected_probes(*args):
        raise AssertionError('The full electronic Hilbert space fits at every bond.')

    monkeypatch.setattr(tdvp, 'gaussian_probes', unexpected_probes)
    h = np.array([[0., 50.], [50., 120.]])
    mu = np.array([1., .1])
    empty = dict(freq=[], rate=[], hr=[], temp=[])
    options = dict(frame_freq=0., observability='trace_only')
    t, corr, _ = linear_absorption(h, None, mu, 2, 4., **options)
    energies, orbitals = np.linalg.eigh(h * bath.CM_TO_RAD_FS)
    expected = np.exp(-1j * t[:, None] * energies) @ abs(orbitals.T @ mu)**2
    np.testing.assert_allclose(corr, expected, atol=1e-12, rtol=0.)
    a = solve_2des(h, empty, mu, 1, 1, 1, 4., **options)[3]
    b = solve_2des(h, None, mu, 1, 1, 1, 4., **options)[3]
    for path in a:
        np.testing.assert_allclose(a[path], b[path], atol=1e-14, rtol=0.)



def test_gaussian_arm_preserves_a_small_component_of_the_constrained_action():
    from tnbt.tn import comb_1ex

    center = jnp.array([[1e-18, 1.], [1., 0.]])[:, :, None]
    root = {(0, 0): center}
    arm = (jnp.eye(2)[:, :, None],)
    gates = (jnp.broadcast_to(jnp.eye(2), (4, 2, 2)),)
    updated, _, _, log_scale = comb_1ex.update_arm(root, arm, gates, 2, exact='e0')
    np.testing.assert_allclose(updated[0, 0][:, 0, :] * jnp.exp(log_scale),
                               center[:, 0, :], rtol=8 * np.finfo(float).eps, atol=0)


def test_complex_bond_generator_matches_dense_ket_and_bra_action():
    """Rectangular blocks, complex hopping phases, and spectator charges share one packed action."""
    from scipy.linalg import expm

    rng = np.random.default_rng(49)
    charges = ((0, 0), (0, 1), (1, 0))
    shapes = ((2, 2), (2, 1), (1, 3))
    n = sum(l * r for l, r in shapes)
    stops = np.cumsum([0, *(l * r for l, r in shapes)])
    slices = [slice(stops[i], stops[i+1]) for i in range(len(charges))]
    state = {q: rng.normal(size=s) + 1j*rng.normal(size=s) for q, s in zip(charges, shapes)}
    dense = np.zeros((n, n), dtype=complex)
    plan = sector_electronic.electronic_plan((1, 1))
    all_charges = sector_electronic.charge_edges((1, 1))[0]
    bond = max(max(s) for s in shapes)
    roots = np.zeros((len(all_charges), bond, bond), complex)
    envs = []
    for leg, sign in ((0, 1), (1, -1)):
        left = np.zeros((4, len(all_charges), bond, 2, bond), complex)
        right = np.zeros_like(left)
        for i, (q, (l, r)) in enumerate(zip(charges, shapes)):
            a, b = rng.normal(size=(l, l)), rng.normal(size=(r, r))
            a, b = a+a.T, b+b.T
            iq = all_charges.index(q)
            roots[iq, :l, :r] = state[q]
            left[3, iq, :l, 0, :l], right[0, iq, :r, 0, :r] = a, b
            dense[slices[i], slices[i]] += sign * (np.kron(a, np.eye(r)) + np.kron(np.eye(l), b))
            for j in range(i):
                p = charges[j]
                if q[1-leg] != p[1-leg]:
                    continue
                m, k = shapes[j]
                a = rng.normal(size=(l, 2, m)) + 1j*rng.normal(size=(l, 2, m))
                b = rng.normal(size=(r, 2, k)) + 1j*rng.normal(size=(r, 2, k))
                ip = all_charges.index(p)
                left[2, iq, :l, :, :m], right[2, iq, :r, :, :k] = a, b
                left[1, ip, :m, :, :l], right[1, ip, :k, :, :r] = a.conj().transpose(2,1,0), b.conj().transpose(2,1,0)
                term = sign * sum(np.kron(a[:, u], b[:, u]) for u in range(2))
                dense[slices[i], slices[j]] += term
                dense[slices[j], slices[i]] += term.conj().T
        envs.append((jnp.asarray(left), jnp.asarray(right)))
    (lk, rk), (lb, rb) = envs
    out = sector_electronic.evolve_bond(jnp.asarray(roots), (lk, lb), (rk, rb), .08, plan,
            jnp.array([q in state for q in all_charges]), krylov_dim=n, conserve=False)
    flat = np.concatenate([state[k].ravel() for k in charges])
    np.testing.assert_allclose(np.concatenate([out[all_charges.index(q), :l, :r].ravel()
                                               for q, (l, r) in zip(charges, shapes)]),
                               expm(-.08j*dense) @ flat, atol=2e-13, rtol=0)


def test_diagonal_bond_krylov_increment_uses_the_ordinary_generator():
    from scipy.linalg import expm

    h = np.array([[1., 1j], [-1j, 1.]])
    rho = np.array([[1., .3], [-.2j, -.1]])
    null = np.array([1., 1j]) / np.sqrt(2)
    plan = sector_electronic.electronic_plan((1, 1))
    state = jnp.zeros((4, 2, 2), dtype=complex).at[-1].set(rho)
    env = jnp.zeros((4, 4, 2, 1, 2), dtype=complex)
    left = env.at[3, -1, :, 0, :].set(h)
    for dim in (1, 4):
        result = sector_electronic.evolve_bond(state, (left, env), (env, env), .4, plan,
                jnp.array([False, False, False, True]), krylov_dim=dim, conserve=True)[-1]
        np.testing.assert_allclose(result, expm(-.4j * h) @ rho, rtol=0, atol=2e-14)
        np.testing.assert_allclose(null.conj() @ result, null.conj() @ rho, rtol=0, atol=2e-14)


def test_sector_cut_pins_the_complex_trace_even_for_zero_state_action():
    rng = np.random.default_rng(96)
    rows = jnp.array([1., 1j]) / np.sqrt(2)
    _, identity = comb_multi._identity_cuts([rows, rows], jnp.asarray(comb_multi._identity_weights(2, 1)))[0]
    t0, t1 = np.asarray(identity[0])
    trace = np.concatenate((np.outer(t0, [1, 0]).ravel(), np.outer(t1, [1, 0, 0]).ravel()))
    matrix = rng.normal(size=(4, 10)) + 1j*rng.normal(size=(4, 10))
    weight = rng.normal(size=(3, 10)) + 1j*rng.normal(size=(3, 10))
    for source in (matrix, matrix - np.outer(matrix @ trace, trace.conj())):
        center, frame = sector_cut._cut_frame(
            jnp.asarray(source), None, jnp.asarray(trace), jnp.asarray(True), jnp.asarray(weight),
            weight_rows=jnp.int32(3), height=jnp.int32(4), width=jnp.int32(10), allocated=jnp.int32(2),
            columns=jnp.int32(10), count=None, budget=0, cap=2)
        np.testing.assert_allclose(frame[0], trace.conj(), atol=1e-14)
        np.testing.assert_allclose(center @ frame @ trace, source @ trace, atol=1e-13)


def test_charge_batched_cbe_matches_dense_residual_and_zero_padding():
    from tnbt.evolve import tdvp

    rng = np.random.default_rng(63)
    def draw(shape):
        return rng.normal(size=shape) + 1j*rng.normal(size=shape)

    q, _ = np.linalg.qr(draw((9, 2)))
    state = np.pad(q, ((0, 0), (0, 3)))
    direct, left, right = draw((9, 5)), draw((2, 9, 4)), draw((2, 4, 6))
    stream = tdvp.gaussian_probes(jnp.array([19], dtype=jnp.uint32), 24, 7, jnp.complex128)

    def projector(state, direct, left, right):
        f = tdvp._grow_cbe(state[None], direct[None], left[None], right[None],
                                 jnp.array([True]), True, stream, capacity=5, count=5, samples=9)[0]
        return np.asarray(f @ f.conj().T)

    cand = np.concatenate((direct, *(l @ r for l, r in zip(left, right))), axis=1)
    residual = cand - q @ (q.conj().T @ cand)
    u = np.linalg.svd(residual, full_matrices=False)[0][:, :3]
    expected = q @ q.conj().T + u @ u.conj().T
    np.testing.assert_allclose(projector(state, direct, left, right), expected, atol=2e-13, rtol=0)

    # Interspersed zero storage coordinates preserve the independent samples
    # assigned to each physical channel, even when its two factors are rescaled.
    rows, inner, cols = [0, 2, 3, 4, 6, 7, 10, 11, 13], [0, 2, 3, 6], [0, 1, 3, 5, 6, 8]
    stored = np.zeros((15, 7), complex)
    stored[rows, :5] = state
    d = np.zeros((15, 8), complex)
    d[np.ix_(rows, [0, 2, 4, 5, 7])] = direct
    l, r = np.zeros((2, 15, 7), complex), np.zeros((2, 7, 9), complex)
    l[np.ix_([0, 1], rows, inner)] = 1.e150 * left
    r[np.ix_([0, 1], inner, cols)] = 1.e-150 * right
    embedded = np.zeros((15, 15), complex)
    embedded[np.ix_(rows, rows)] = expected
    np.testing.assert_allclose(projector(stored, d, l, r), embedded, atol=2e-13, rtol=0)

    # A single 64-term dot can cancel inside its backward error, even though
    # its input and output physical spaces each have only two coordinates.
    l = jnp.ones((1, 1, 2, 64), dtype=q.dtype).at[:, :, 1].set(0)
    r = jnp.tile(jnp.array([1., -1.]), 32).at[-1].add(6e-14).reshape(1, 1, 64, 1)
    f = tdvp._grow_cbe(jnp.zeros((1, 2, 1), dtype=q.dtype), jnp.zeros((1, 2, 0), dtype=q.dtype),
                             l, r, jnp.array([True]), True, stream, capacity=1, count=1, samples=1)
    np.testing.assert_array_equal(f, 0.)


def test_cbe_residual_rank_is_scale_invariant():
    from tnbt.evolve import tdvp

    q = jnp.eye(5)[:, :1]
    a = jnp.diag(jnp.asarray([0., 3., 2., 1., 0.]))
    for scale in (1.e-200, 1.e200):
        u = tdvp.orthogonal_expand(q, scale * a, 2, None)
        np.testing.assert_allclose(u @ u.T, np.diag([0., 1., 1., 0., 0.]), atol=1.e-14)
        f = tdvp.orthogonal_expand(q, scale * a, 2, None, cand_r=jnp.eye(5) / scale)
        np.testing.assert_allclose(f @ f.T, u @ u.T, atol=1.e-14)
