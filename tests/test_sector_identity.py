"""Physical Schmidt frames and electronic null modes of diagonal optical sectors."""
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tnbt.evolve import tdvp
from tnbt.tn import comb_multi as multi, sector_electronic as electronic, sector_sweep
from tnbt.tn.sector_layout import root_shapes


def sector_trace(roots, rows):
    boundary = {(0, 0): np.ones(1, complex)}
    for root, row in zip(roots, rows):
        following = {}
        for (p, q), core in root.items():
            if p in boundary and q[0] == q[1]:
                val = np.einsum('a,aib,i->b', boundary[p], core, row[:core.shape[1]])
                following[q] = following.get(q, 0) + val
        boundary = following
    return next(iter(boundary.values()))[0]


@pytest.mark.parametrize('n_ex', [1, 2])
@pytest.mark.parametrize('extra', [0, 2])
def test_sector_identity_in_each_site_and_bond(monkeypatch, n_ex, extra):
    n, dim, cap = 4, 2, 3
    rng = np.random.default_rng(521)
    template = multi.ensure_sectors(multi.identity_network(n, n_ex))
    roots = []
    for s, site in enumerate(template):
        shape = (1 if s == 0 else 2, dim, 1 if s == n-1 else 2)
        roots.append({k: jnp.asarray(rng.normal(size=shape) + 1j*rng.normal(size=shape)) for k in site})
    u = rng.normal(size=(n, dim)) + 1j*rng.normal(size=(n, dim))
    u /= np.linalg.norm(u, axis=1)[:, None]
    rows = tuple(map(jnp.asarray, u.conj()))
    cuts = multi._identity_cuts(rows, jnp.asarray(multi._identity_weights(n, n_ex)))
    trace = sector_trace(roots, rows)
    roots = multi.canonicalize(roots, identities=cuts)
    np.testing.assert_allclose(sector_trace(roots, rows), trace, rtol=2e-14)

    h = rng.normal(size=(n,n)) + 1j*rng.normal(size=(n,n))
    mpo = multi.build_mpo(100 * (h + h.conj().T))
    arms = tuple(jnp.eye(dim, dtype=complex)[None, :, :, None] for _ in range(n))
    sector = (n_ex, n_ex)
    charges, edges = electronic.charge_edges(sector)
    plan = electronic.electronic_plan(sector)
    panel = jax.tree.map(lambda x: x[None], arms)
    spaces = jax.tree.map(lambda x: x[0], multi._physical_plan((dim,)*n, sector, cap)(panel))
    probes = sector_sweep.bond_probes(root_shapes(roots), arms, cap, extra, jnp.complex128) if extra else None
    site_positions = iter((*range(n), *reversed(range(n))))
    bond_positions = iter((*range(1, n), *reversed(range(1, n))))

    @jax.jit
    def site_velocity(state, el, er, op):
        def propagate(dt):
            return electronic.evolve_site(state, el, op.value, er, dt, plan, op.edges, krylov_dim=2, conserve=True)
        return jax.jvp(propagate, (0.,), (1.,))[1]

    @jax.jit
    def bond_velocity(state, el, er, op):
        def propagate(dt):
            return electronic.evolve_bond(state, el, er, dt, plan, op.left, krylov_dim=2, conserve=True)
        return jax.jvp(propagate, (0.,), (1.,))[1]

    bind = tdvp.make_1site_sweep
    def checking_sweep(**ops):
        def inspect(step, bond):
            def checked(local, state, left, right, dt):
                i = next(bond_positions if bond else site_positions)
                boundary = i if bond else i+1
                analytic = np.zeros(state.shape[1:], complex)
                for index, (p, q) in enumerate(((q, q) for q in charges) if bond else edges):
                    if p[0] == p[1] and q[0] == q[1]:
                        value = math.sqrt(math.comb(i, p[0])*math.comb(n-boundary, n_ex-q[0])/math.comb(n, n_ex))
                        if bond:
                            analytic[index, 0, 0] = value
                        else:
                            analytic[index, 0, :dim, 0] = value*u[i]
                np.testing.assert_allclose(np.linalg.norm(analytic), 1., atol=2e-15)
                el, er = jax.tree.map(lambda e: e[0], (left, right))
                velocity = (bond_velocity if bond else site_velocity)(analytic, el, er, local.op)
                assert np.linalg.norm(velocity) < 2e-14
                return step(local, state, left, right, dt)
            return checked
        ops['evolve_site_fn'] = inspect(ops['evolve_site_fn'], False)
        ops['evolve_bond_fn'] = inspect(ops['evolve_bond_fn'], True)
        return bind(**ops)

    # Observe every actual center frame, including sites inside stationary runs.
    original = tdvp.sweep_sites
    monkeypatch.setattr(tdvp, 'sweep_sites', lambda f, c, xs, *, scan: original(f, c, xs, scan=False))
    monkeypatch.setattr(tdvp, 'make_1site_sweep', checking_sweep)
    monkeypatch.setattr(sector_sweep, '_sweep', sector_sweep._sweep.__wrapped__)
    result = multi.apply_tdvp(roots, mpo, 2., 0, cap, probes=probes, k_exp=extra, krylov_dim=4,
                              spaces=spaces, identities=cuts)
    np.testing.assert_allclose(sector_trace(result, rows), trace, rtol=3e-14, atol=1e-13)
    assert next(site_positions, None) is next(bond_positions, None) is None


@pytest.mark.parametrize('basis', ['bargmann', 'wh', 'fock'])
def test_adjoint_fixes_the_identity_with_a_driven_bath(basis):
    h = np.array([[40., 70.+10j, -25.], [70.-10j, -10., 30.], [-25., 30., 35.]])
    bath = dict(freq=[120.], rate=[15.], hr=[.3], temp=[200.])
    prep = multi.prepare_propagator(h, bath, 4., degree=4, basis=basis)
    roots = multi.identity_network(3, 1)
    primal, identity = prep['boundaries']
    # Give the input arm a second physical direction. Its identity need not be
    # parallel to the pulled-back thermal preparation, or occupy slot zero.
    arms, seed = [], []
    rng = np.random.default_rng(481)
    for site, arm in zip(roots, identity):
        t = np.asarray(arm[0,0,:,0])
        second = rng.normal(size=t.size) + 1j*rng.normal(size=t.size)
        second -= t * np.vdot(t, second)
        rotation, _ = np.linalg.qr(rng.normal(size=(2,2)) + 1j*rng.normal(size=(2,2)))
        gauge = np.diag([2., .7]) @ rotation
        vectors = gauge @ np.stack((t, second / np.linalg.norm(second)))
        arms.append(jnp.asarray(vectors)[None,:,:,None])
        seed.append({k: v * np.linalg.inv(gauge)[0][None,:,None] for k,v in site.items()})
    out_r, out_a = multi.evolve_state(seed, arms, h, bath, 2, 4., degree=4, arm_rank=2, back_rank=1,
                                      k_exp=2, krylov_dim=3, adjoint=True, basis=basis, prebuilt=prep)
    target = np.einsum('i,j,k->ijk', *(np.asarray(a[0,0,:,0]) for a in identity))
    for ket in range(3):
        for bra in range(3):
            value = np.ones(1, complex)
            for s,(site,arm) in enumerate(zip(out_r,out_a)):
                l = (int(ket < s), int(bra < s))
                r = (int(ket <= s), int(bra <= s))
                core = np.einsum('aib,ip->apb', site[l,r], arm[0,:,:,0])
                value = np.tensordot(value, core, axes=(-1,0))
            np.testing.assert_allclose(value[...,0], target if ket == bra else 0., atol=3e-14)
    # Overlap with the exact unit product identity and its norm detect a changed state.
    norm = multi.comb_inner(out_r,out_a,out_r,out_a)
    overlap = multi.comb_inner(roots,identity,out_r,out_a)
    np.testing.assert_allclose([norm,overlap], [3.,3.], atol=8e-13, rtol=0.)
    mu = np.array([.5+1.j, -.3, .8j]); vac = multi.vacuum_network(3)
    rho = multi.kick_bra(multi.kick_ket(vac,mu),mu)
    direct = multi.comb_inner(out_r,out_a,rho,primal,prep['pair_mats'],prep['log_scales'])
    np.testing.assert_allclose(direct, np.vdot(mu,mu), atol=1e-13)


@pytest.mark.parametrize('basis', ['bargmann', 'wh', 'fock'])
def test_waiting_trace_after_a_nonzero_pump_delay_and_on_a_dark_lane(basis):
    from tnbt.basis import evaluation_rows
    from tnbt.tn import arm as arm_ops

    h = np.array([[10., 62., -9.], [62., -85., 43.], [-9., 43., 25.]])
    b = dict(freq=[130.], rate=[11.], hr=[.27], temp=[120.])
    prep = multi.prepare_propagator(h, b, 4., degree=4, basis=basis)
    vac = multi.vacuum_network(3)
    seed = multi.kick_ket(vac, np.array([1., .3j, -.2]))
    opts = dict(degree=4, arm_rank=3, back_rank=2, k_exp=2, krylov_dim=4, prebuilt=prep, basis=basis)
    pump, arms = multi.evolve_state(seed, prep['boundaries'][0], h, b, 1, 4., **opts)
    waiting = multi.kick_bra(pump, np.array([.1j, -.6, .3]))
    dark = multi.kick_bra(multi.kick_ket(vac, np.eye(3)[0]), np.eye(3)[1])
    states = [(waiting, arms), (dark, prep['boundaries'][0])]

    def physical(state):
        r, a = state
        traces = [arm_ops.contract_arm(site, evaluation_rows(metric.trace_vec))
                  for site, metric in zip(a, prep['leg_metrics'])]
        return sector_trace(r, traces)

    expected = np.array([physical(state) for state in states])
    assert abs(expected[0].imag) > 1e-3 and expected[1] == 0
    r, a = multi.stack_states(states)
    end = multi.evolve_state(r, a, h, b, 2, 4., batched=True, **opts)
    measured = [physical(jax.tree.map(lambda x: x[i], end)) for i in range(2)]
    np.testing.assert_allclose(measured, expected, atol=4e-14, rtol=3e-14)


def test_zero_pullback_disables_only_the_affected_partial_identities():
    rows = [jnp.array([[1., 0.], [0., 1.]]), jnp.array([[0., 0.], [0., 1.]]), jnp.ones((2,1))]
    cuts = multi._identity_cuts(rows, multi._identity_weights(3, 1))
    assert not np.any(cuts[1][0][0]) and not np.any(cuts[1][1][0])
    assert not np.any(cuts[2][0][0]) and not np.any(cuts[0][1][0])
    assert np.any(cuts[0][0][0]) and np.any(cuts[2][1][0])
    assert all(np.any(x[1]) for pair in cuts for x in pair)


def test_arm_exit_assembles_the_small_population_action_in_the_actual_frame():
    q = ((0, 0), (0, 0))
    root = {q: jnp.array([[[1.], [1e15]], [[-2.], [-3e15]]], dtype=complex)}
    factors = {q: jnp.eye(2, dtype=complex)}
    center = jnp.array([[0., 1e15], [0., -3e15]], dtype=complex)
    before = (jnp.array([1., 0.]), jnp.log(2.))
    after = (jnp.array([1., 2e-16j]), jnp.log(4.))
    out = multi.leave_arm(root, factors, (center,), (0,), (before, after))[q]
    np.testing.assert_array_equal(out[:,1,0], root[q][:,1,0])
    np.testing.assert_allclose(4*(out[:,:,0] @ after[0]), [2., -4.], rtol=2e-15)
