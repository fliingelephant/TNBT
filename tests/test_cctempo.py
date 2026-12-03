"""CCTEMPO integration against a direct Feynman–Vernon sum on short histories."""
from itertools import product

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm

from tnbt import bath
from tnbt.cctempo import CCTEMPO, SingleExcitation, Superradiance
from tnbt.tn import comb_1ex, temporal


@pytest.mark.parametrize('manybody', [False, True])
def test_temporal_backbones_against_history_sum(manybody):
    dt, steps, memory = 8., 3, 1
    spec = dict(freq=[43.], rate=[4.], hr=[.4], temp=[77.])
    if manybody:
        rate = .018
        sm = np.array([[0., 0.], [1., 0.]])
        jump = np.kron(sm, np.eye(2)) + np.kron(np.eye(2), sm)
        square = jump.T @ jump
        generator = rate * (np.kron(jump, jump) -
                            .5 * (np.kron(square, np.eye(4)) + np.kron(np.eye(4), square.T)))
        detuning = np.array([.011, -.004])
        occupation = 1 - np.array(list(product((0, 1), repeat=2)))
        h = np.diag(occupation @ detuning)
        generator = generator - 1j * (np.kron(h, np.eye(4)) - np.kron(np.eye(4), h))
        half = expm(generator * dt / 2)
        rho = np.diag([1., 0., 0., 0.])
        system = Superradiance(2, rate, detuning, channel_tolerance=1e-12)
    else:
        h = np.array([[0., -92.], [-92., 115.]])
        psi = np.array([1., .45j])
        rho = np.outer(psi, psi.conj()) / np.vdot(psi, psi)
        u = expm(-1j * h * bath.CM_TO_RAD_FS * dt / 2)
        half = np.kron(u, u.conj())
        occupation = np.eye(2)
        system = SingleExcitation(h, rho)

    # A system path fixes the independent bath force on each site for each time bin.
    n = len(rho)
    indices = np.arange(n*n)
    ket, bra = occupation[indices // n], occupation[indices % n]
    eta = np.asarray(temporal.influence_coefficients(spec, dt, memory))
    full, first = half @ half, half @ rho.ravel()
    expected = [rho]
    for count in range(1, steps + 1):
        paths = np.asarray(list(product(indices, repeat=count)))
        amplitude = first[paths[:, 0]].astype(complex)
        for t in range(count):
            qt = paths[:, t]
            if t:
                amplitude *= full[qt, paths[:, t-1]]
            for past in range(max(0, t-memory), t+1):
                k, coeff = paths[:, past], eta[t-past]
                force = coeff * ket[k] - coeff.conj() * bra[k]
                amplitude *= np.exp(-np.sum((ket[qt] - bra[qt]) * force, axis=1))
        total = np.zeros(n*n, complex)
        np.add.at(total, paths[:, -1], amplitude)
        expected.append((half @ total).reshape(n, n))

    experiment = CCTEMPO(system, spec, step_fs=dt, t_max_fs=dt*steps, memory_lags=memory)
    for policy in ('none', 'trace_only', 'full'):
        guide = (experiment.observability(shadows=2, dual_arm_rank=3, dual_back_rank=8,
                                          bundle_rank=4, backbone_bundle_rank=8)
                 if policy == 'full' else None)
        ts, result = experiment.evolve(arm_rank=3, back_rank=12, observability=policy, guide=guide)
        np.testing.assert_array_equal(ts, np.arange(steps+1)*dt)
        if manybody:
            trace, pops, nex, strength = result
            diagonal = np.asarray(expected).diagonal(axis1=1, axis2=2).real
            np.testing.assert_allclose(pops, diagonal @ occupation, atol=3e-11)
            np.testing.assert_allclose(strength, np.einsum('tij,ji->t', expected, square), atol=3e-11)
            np.testing.assert_allclose(nex, pops.sum(axis=1), atol=1e-12)
        else:
            np.testing.assert_allclose(result, expected, atol=3e-11)


def test_full_memory_and_scoring_grid_are_independent():
    system = SingleExcitation(jnp.zeros((1, 1)), jnp.ones((1, 1)))
    experiment = CCTEMPO(system, dict(freq=[50.], rate=[0.], hr=[.1], temp=[4.]),
                         step_fs=4., t_max_fs=24.)
    assert experiment.memory == 5
    with pytest.raises(ValueError, match='memory'):
        experiment.observability(max_lags=4)
    ts, rho = experiment.evolve(arm_rank=2, back_rank=2, dt_out_fs=8.)
    np.testing.assert_array_equal(ts, [0., 8., 16., 24.])
    np.testing.assert_allclose(rho, 1., atol=1e-12)


def test_near_identity_electronic_step_at_saturated_rank():
    """A vanishing electronic step preserves a rank-capped, history-entangled state."""
    rng = np.random.default_rng(778)
    n, dt = 5, 1e-9
    x = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    h = x + x.conj().T
    z = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    rho = z @ z.conj().T
    rho /= np.trace(rho)
    roots = comb_1ex.matrix_network(rho)
    for site in roots:
        for (left, right), tensor in tuple(site.items()):
            partner = comb_1ex.SWAP[left], comb_1ex.SWAP[right]
            if (left, right) > partner:
                continue
            history = rng.normal(size=3)
            history[0] = 1.
            if (left, right) != partner:
                history = history + 1j * np.r_[0., rng.normal(size=2)]
            site[left, right] = tensor * history[None, :, None]
            site[partner] = site[left, right].conj()
    roots = comb_1ex.canonicalize(roots, cap=2, exact='e0')
    before = comb_1ex.contract_matrix(comb_1ex.output_frame(roots))
    system = SingleExcitation(h / bath.CM_TO_RAD_FS, rho)
    experiment = CCTEMPO(system, None, step_fs=dt, t_max_fs=dt)
    roots = experiment._electronic(roots, False, False, 2, 'e0')
    computed = comb_1ex.contract_matrix(comb_1ex.output_frame(roots))
    u = expm(-1j * dt * h)
    np.testing.assert_allclose(computed, u @ before @ u.conj().T, atol=2e-9, rtol=0)


def test_full_electronic_channel_and_adjoint_for_complex_hamiltonian():
    n = 4
    grid = np.arange(1, n*n+1).reshape(n, n)
    x = np.sin(grid**2/8) + 1j*np.cos(grid/3)
    h = x + x.conj().T
    rho = x @ x.conj().T
    rho /= np.trace(rho)
    dt = .31
    experiment = CCTEMPO(SingleExcitation(h / bath.CM_TO_RAD_FS, rho), None,
                         step_fs=dt, t_max_fs=dt)
    roots = comb_1ex.canonicalize(comb_1ex.matrix_network(rho), exact=None)
    u = expm(-1j * dt * h)
    for adjoint, target in ((False, u @ rho @ u.conj().T), (True, u.conj().T @ rho @ u)):
        out = experiment._electronic(roots, False, adjoint, 32, None)
        np.testing.assert_allclose(comb_1ex.contract_matrix(comb_1ex.output_frame(out)),
                                   target, atol=2e-13, rtol=0)
    # Exact Hilbert-Schmidt adjoint pairing <A | T(B)> == <T†(A) | B>
    rng = np.random.default_rng(19)
    a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    a = a + a.conj().T
    roots_a = comb_1ex.canonicalize(comb_1ex.matrix_network(a), exact=None)
    tb = comb_1ex.contract_matrix(comb_1ex.output_frame(experiment._electronic(roots, False, False, 32, None)))
    tda = comb_1ex.contract_matrix(comb_1ex.output_frame(experiment._electronic(roots_a, False, True, 32, None)))
    np.testing.assert_allclose(np.vdot(a, tb), np.vdot(tda, rho), atol=1e-13, rtol=0)


def test_apply_pauli_maintains_canonical_left_gauge_and_symmetry():
    from tnbt.tn import collective_channel, comb_pauli, temporal_backbone
    n, rate, dt = 4, 1. / 50000., 500.
    mpo = collective_channel.prepare(n, rate, dt, tol=1e-8)
    roots = comb_pauli.canonicalize(
        [jnp.asarray([1., 0., 0., 1.])[None, :, None, None]] * n, cap=6, exact='e0', arm_dims=(2,) * n)
    # Check L->R prefix is strictly left-isometric on its active support for both row-pinned and action-pinned cuts.
    for exact_mode in ('e0', 'action'):
        carry = jnp.ones((1, 1, 1))
        left_env = jnp.ones((1, 1))
        for s in range(n - 1):
            iso, carry = temporal_backbone._apply_fwd_site(roots[s], mpo[s], carry, 12, exact_mode)
            left_env = jnp.einsum('ac,apib,cpid->bd', left_env, iso, iso)
            active = jnp.any(carry != 0, axis=(1, 2))
            np.testing.assert_allclose(left_env, jnp.diag(active.astype(left_env.dtype)), atol=1e-12)
    # Check N=4 identical-dot evolution preserves symmetry, positivity, trace, and gamma consistency.
    spec = dict(freq=[40.], rate=[5.], hr=[.15], temp=[4.])
    trajs = {}
    for gamma in (1.0, 0.5):
        exp = CCTEMPO(Superradiance(n, rate, channel_tolerance=1e-7, gamma=gamma), spec,
                      step_fs=dt, t_max_fs=4 * dt, memory_lags=2)
        guide = exp.observability(dual_arm_rank=3, dual_back_rank=6, bundle_rank=4, backbone_bundle_rank=6)
        _, (tr, pops, nex, _) = exp.evolve(arm_rank=3, back_rank=6, observability='full', guide=guide)
        np.testing.assert_allclose(tr, 1.0, atol=1e-5)
        assert float(np.min(pops)) >= -1e-12
        assert float(np.max(np.abs(pops - pops.mean(axis=1, keepdims=True)))) < 5e-4
        np.testing.assert_allclose(nex, pops.sum(axis=1), atol=1e-12)
        trajs[gamma] = nex
    np.testing.assert_allclose(trajs[1.0], trajs[0.5], atol=2e-3)


def test_default_guide_lags_dense_early_and_full_horizon():
    from tnbt.cctempo import _default_guide_lags
    assert _default_guide_lags(0) == [0]
    assert _default_guide_lags(9) == list(range(10))
    lags_124 = _default_guide_lags(124)
    assert lags_124[:17] == list(range(17))
    assert lags_124[-1] == 124
    assert lags_124 == sorted(set(lags_124))
    assert 20 <= len(lags_124) <= 28


def test_action_pinned_pauli_cctempo_dicke_ordering_and_comb_trace():
    """Action-pinned Pauli CCTEMPO achieves strict SVD -> trace-pinned -> TNBT ordering on N=4 Dicke."""
    from benchmarks.qd_superradiance.models import exact_dicke_reference
    from tnbt import solve_manybody
    from tnbt.tn import comb_pauli

    exp = CCTEMPO(Superradiance(4, 1. / 50000., gamma=1.0), None, step_fs=500., t_max_fs=20000., memory_lags=0)
    guide = exp.observability(dual_arm_rank=4, dual_back_rank=8, bundle_rank=8, backbone_bundle_rank=12)
    assert guide['lags'][0] == 0
    errors = {}
    for policy in ('none', 'trace_only', 'full'):
        t, (tr, _, nex, _) = exp.evolve(arm_rank=1, back_rank=4, observability=policy,
                                        guide=guide if policy == 'full' else None)
        ref, _ = exact_dicke_reference(4, 50., t / 1000.)
        errors[policy] = float(np.max(np.abs(nex - ref)))
        if policy != 'none':
            np.testing.assert_allclose(tr, 1.0, atol=5e-6)
    assert errors['full'] < errors['trace_only'] < errors['none']
    assert errors['trace_only'] < 0.008

    # Tight channel tolerance verifies trace conservation to channel accuracy under action pinning.
    tight = CCTEMPO(Superradiance(4, 1. / 50000., gamma=1.0, channel_tolerance=1e-12), None,
                    step_fs=500., t_max_fs=5000., memory_lags=0)
    _, (tr_tight, _, _, _) = tight.evolve(arm_rank=1, back_rank=4, observability='trace_only')
    np.testing.assert_allclose(tr_tight, 1.0, atol=1e-11)

    # N=4 QD Comb (TDVP) preserves trace to machine precision and matches Dicke ladder.
    mpo_f = comb_pauli.build_superradiance_mpo(4, 1. / 50000., adjoint=False)
    mpo_a = comb_pauli.build_superradiance_mpo(4, 1. / 50000., adjoint=True)
    ts, (tr_c, _, nex_c, _), _ = solve_manybody(
        mpo_f, mpo_a, comb_pauli.all_excited_roots(4), 5000., 500.,
        observe=comb_pauli.observe_superradiance, back_rank=8, observability='trace_only',
    )
    ref_c, _ = exact_dicke_reference(4, 50., ts / 1000.)
    np.testing.assert_allclose(tr_c, 1.0, atol=1e-13)
    np.testing.assert_allclose(nex_c, ref_c, atol=5e-4)


def test_common_intermediate_caps_and_arm_only_guide_safety(monkeypatch):
    """All tiers share identical intermediate caps, and arm-only guides evolve safely."""
    from tnbt.tn import exciton_channel, temporal_backbone

    h = np.array([[0., 80., -15.], [80., 110., 45.], [-15., 45., 35.]])
    rho0 = np.diag([1., 0., 0.])
    spec = dict(freq=[43.], rate=[10.], hr=[.2], temp=[77.])
    exp_1ex = CCTEMPO(SingleExcitation(h, rho0), spec, step_fs=8., t_max_fs=24., memory_lags=2)
    guide_1ex = exp_1ex.observability(shadows=2, dual_arm_rank=3, dual_back_rank=3, bundle_rank=4, backbone_bundle_rank=4)

    seen_1ex = {}
    orig_half = exciton_channel._apply_half
    for policy in ('none', 'trace_only', 'full'):
        caps = []
        monkeypatch.setattr(exciton_channel, '_apply_half',
                            lambda roots, ops, cap, trace_ops: (caps.append(cap), orig_half(roots, ops, cap, trace_ops))[1])
        exp_1ex.evolve(arm_rank=2, back_rank=2, observability=policy, guide=guide_1ex if policy == 'full' else None)
        seen_1ex[policy] = caps
    monkeypatch.setattr(exciton_channel, '_apply_half', orig_half)
    assert seen_1ex['none'] == seen_1ex['trace_only'] == seen_1ex['full']

    exp_qd = CCTEMPO(Superradiance(3, 1. / 50000., gamma=1.0), spec, step_fs=500., t_max_fs=1500., memory_lags=2)
    guide_qd = exp_qd.observability(dual_arm_rank=3, dual_back_rank=4, bundle_rank=4, backbone_bundle_rank=4)
    seen_qd = {}
    orig_apply_pauli = temporal_backbone.apply_pauli
    for policy in ('none', 'trace_only', 'full'):
        caps = []
        def record_pauli(roots, mpo, cap, exact, **kw):
            caps.append(cap)
            return orig_apply_pauli(roots, mpo, cap, exact, **kw)
        monkeypatch.setattr(temporal_backbone, 'apply_pauli', record_pauli)
        exp_qd.evolve(arm_rank=2, back_rank=3, observability=policy, guide=guide_qd if policy == 'full' else None)
        seen_qd[policy] = caps
    monkeypatch.setattr(temporal_backbone, 'apply_pauli', orig_apply_pauli)
    assert seen_qd['none'] == seen_qd['trace_only'] == seen_qd['full']

    # Arm-only guide (back_bundle=None, electronic_bundle=None) must not crash on either backbone.
    arm_1ex = dict(guide_1ex, back_bundle=None, electronic_bundle=None)
    _, rho_arm = exp_1ex.evolve(arm_rank=2, back_rank=2, observability='full', guide=arm_1ex)
    assert np.isfinite(rho_arm).all()
    np.testing.assert_allclose(np.trace(rho_arm, axis1=1, axis2=2), 1.0, atol=1e-12)

    arm_qd = dict(guide_qd, back_bundle=None, electronic_bundle=None)
    _, (tr_qd, pops_qd, _, _) = exp_qd.evolve(arm_rank=2, back_rank=3, observability='full', guide=arm_qd)
    assert np.isfinite(pops_qd).all()
    np.testing.assert_allclose(tr_qd, 1.0, atol=1e-5)

    # Backbone-only guide (bundles=None, back_bundle & back_arm_bases valid) must work on both backbones.
    back_1ex = dict(guide_1ex, bundles=None)
    _, rho_back = exp_1ex.evolve(arm_rank=2, back_rank=2, observability='full', guide=back_1ex)
    assert np.isfinite(rho_back).all()
    np.testing.assert_allclose(np.trace(rho_back, axis1=1, axis2=2), 1.0, atol=1e-12)

    back_qd = dict(guide_qd, bundles=None)
    _, (tr_bqd, pops_bqd, _, _) = exp_qd.evolve(arm_rank=2, back_rank=3, observability='full', guide=back_qd)
    assert np.isfinite(pops_bqd).all()
    np.testing.assert_allclose(tr_bqd, 1.0, atol=1e-5)


def test_prefix_only_guide_matches_full_memory_fit_and_covers_lag_zero(monkeypatch):
    """Short-horizon guides fit only their supported prefix and match full-memory fitting to machine precision."""
    from tnbt.tn import comb

    h = np.array([[0., 80., -15.], [80., 110., 45.], [-15., 45., 35.]])
    rho0 = np.diag([1., 0., 0.])
    spec = dict(freq=[43., 160.], rate=[10., 25.], hr=[.25, .12], temp=[77., 77.])
    exp = CCTEMPO(SingleExcitation(h, rho0), spec, step_fs=8., t_max_fs=80., memory_lags=9)
    lags = [0, 1, 2, 3]

    orig_fit = comb.fit_samples
    fitted_lengths = []
    def record_fit(samples, *args, **kwargs):
        materialized = list(samples)
        fitted_lengths.append(len(materialized[0][0][1][0]))
        return orig_fit(iter(materialized), *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(comb, 'fit_samples', record_fit)
        g_short = exp.observability(shadows=2, seed=0, guide_lags=lags, dual_arm_rank=4,
                                    dual_back_rank=3, bundle_rank=6, backbone_bundle_rank=6)
    assert fitted_lengths == [3, 4]
    assert g_short['lags'][0] == 0
    assert all(len(core) == exp.memory and len(head) == exp.memory for core, head in g_short['bundles'])
    assert all(len(core) == exp.memory for core in g_short['electronic_arm_bases'])

    vac = temporal.initial_tooth(exp.memory, 4, adjoint=True)
    def full_memory_fit(samples, *args, **kwargs):
        padded = []
        for (roots, chains), grams, w in samples:
            d = len(chains[0])
            full_chains = [jnp.concatenate((c, vac[d:])) if d < exp.memory else c for c in chains]
            padded.append(((roots, full_chains), grams, w))
        return orig_fit(iter(padded), *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(comb, 'fit_samples', full_memory_fit)
        g_full = exp.observability(shadows=2, seed=0, guide_lags=lags, dual_arm_rank=4,
                                   dual_back_rank=3, bundle_rank=6, backbone_bundle_rank=6)

    _, rho_short = exp.evolve(arm_rank=3, back_rank=3, observability='full', guide=g_short)
    _, rho_full = exp.evolve(arm_rank=3, back_rank=3, observability='full', guide=g_full)
    np.testing.assert_allclose(rho_short, rho_full, atol=1e-14, rtol=0)

