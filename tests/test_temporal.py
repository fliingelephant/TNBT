import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad_vec

from tnbt import bath
from tnbt.tn import temporal


def history_operator(eta, charge):
    """Explicit Feynman–Vernon shift on sampled future paths."""
    length = len(eta) - 1
    paths = list(itertools.product((0, -1, 1), repeat=length))
    ket, bra = divmod(charge, 2)
    field = ket * eta - bra * eta.conj()
    shift = np.zeros((len(paths), len(paths)), complex)
    for i, path in enumerate(paths):
        before = (ket - bra, *path[:-1]) if length else ()
        shift[i, paths.index(before)] = np.exp(-(ket-bra)*field[0] - np.dot(path, field[1:]))
    evaluation = np.array([[1, 0, 0], [1, np.sqrt(2), 1j*np.sqrt(2)],
                           [1, np.sqrt(2), -1j*np.sqrt(2)]])
    grid = np.ones((1, 1))
    for _ in range(length):
        grid = np.kron(grid, evaluation)
    return np.linalg.solve(grid, shift @ grid)


def expanded(centers, tooth):
    tip = np.eye(tooth.shape[-1], 1)
    for core in np.asarray(tooth)[::-1]:
        tip = (core @ tip).reshape(core.shape[0], -1)
    return [np.asarray(center) @ tip for center in centers]


@pytest.mark.parametrize('length', [1, 2, 3])
def test_discrete_adjoint_and_forward_against_paths(length):
    rng = np.random.default_rng(16)
    eta = np.array([.07-.11j, .05-.04j, -.03+.03j, .01-.04j])[:length+1]
    inp = rng.normal(size=(length, 3, 3, 3)) + 1j*rng.normal(size=(length, 3, 3, 3))
    charges = (0, 1, 2, 3)
    centers = tuple(rng.normal(size=(4, 3)) + 1j*rng.normal(size=(4, 3)) for _ in charges)
    exact = [history_operator(eta, q) for q in charges]
    raw = expanded(centers, inp)
    for adjoint in (False, True):
        roots, out, _ = temporal.advance(centers, inp, temporal.influence_maps(eta),
                                         charges=charges, rank=3**length, adjoint=adjoint)
        for actual, v, op in zip(expanded(roots, out), raw, exact):
            np.testing.assert_allclose(actual, v @ (op.conj() if adjoint else op.T),
                                       rtol=3e-13, atol=1e-11)


def test_physical_guide_pairs_with_anchored_history():
    length = 3
    eta = np.array([.04-.10j, .03-.07j, .05+.04j, -.01+.02j])
    physical = temporal.physical_maps(temporal.influence_maps(eta))
    rows = np.asarray(physical.rows)[:3]
    np.testing.assert_allclose(rows @ rows.conj().T, np.eye(3), atol=3e-16)
    transform = np.array([[1, 0, 0], [np.sqrt(2), 2, 0], [0, 0, 2]])
    tensor_transform = np.kron(np.kron(transform, transform), transform)
    rng = np.random.default_rng(62)
    tooth = rng.normal(size=(length, 2, 3, 2))
    charges = (0, 1, 2, 3)
    centers = tuple(rng.normal(size=(2, 2)) + 1j*rng.normal(size=(2, 2)) for _ in charges)
    roots, updated, _ = temporal.advance(centers, tooth, physical, charges=charges,
                                         rank=3**length, adjoint=True)
    pulled = expanded(roots, temporal.anchored_covectors(updated))
    for q, row, actual in zip(charges, expanded(centers, tooth), pulled):
        forward = history_operator(eta, q)
        # Row multiplication represents a column covector transposed.
        expected = (row @ tensor_transform) @ forward.conj()
        np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=3e-12)


def test_finite_memory_coherence_and_integrated_thermal_bath():
    dt = 4.
    raw = dict(freq=np.array([38., 185.]), rate=np.array([4., 32.]),
               hr=np.array([.11, .06]), temp=np.array([80., 0.]))
    omega = raw['freq'] * bath.CM_TO_RAD_FS
    nbar = np.zeros(2)
    nbar[0] = 1/np.expm1(raw['freq'][0]/(bath.KB_CM_PER_K*raw['temp'][0]))
    weights = omega**2 * raw['hr']
    def correlation(t):
        phases = np.exp((-raw['rate'] * bath.CM_TO_RAD_FS/2 - 1j*omega) * t)
        return weights @ ((nbar+1)*phases + nbar*phases.conj())
    for length in (0, 3):
        eta = np.asarray(temporal.influence_coefficients(raw, dt, length))
        expected = [quad_vec(lambda t: (dt-t)*correlation(t), 0, dt)[0]]
        for lag in range(1, length + 1):
            expected.append(quad_vec(lambda t: (dt-abs(t))*correlation(lag*dt+t),
                                     -dt, dt, points=[0.])[0])
        np.testing.assert_allclose(eta, expected, atol=1e-16)
        row = (jnp.eye(1, 2, dtype=complex),)
        tooth = temporal.initial_tooth(length, 2)
        maps = temporal.influence_maps(eta)
        for n in range(1, 7):
            row, tooth, _ = temporal.advance(row, tooth, maps, charges=(1,), rank=2)
            phase = n*eta[0] + sum((n-m)*eta[m] for m in range(1, min(length, n-1)+1))
            np.testing.assert_allclose(row[0] @ temporal.closure(tooth),
                                       [np.exp(-phase.conj())], atol=3e-14)


def test_active_cuts_preserve_trace_and_target_through_entire_tooth():
    rng = np.random.default_rng(86)
    length, rank = 3, 2
    raw = rng.normal(size=(length, rank, 3, rank))
    # Real branches 0 and 3 and a conjugate-paired coherence packed as branch 1.
    charges = (0, 3, 1)
    centers = tuple(rng.normal(size=(4, rank)) * (1+1j if q == 1 else 1.) for q in charges)
    eta = np.array([.2+.01j, .18-.04j, .16-.03j, .14-.02j])
    maps = temporal.influence_maps(eta)
    exact = [v @ history_operator(eta, q).T for v, q in zip(expanded(centers, raw), charges)]
    directions = rng.normal(size=(length, 3))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    guide = jnp.asarray(directions[:, None, :, None]), jnp.ones((length, 1, 1))
    roots, out, transfer = temporal.advance(centers, raw, maps, charges=charges, rank=rank,
                                             pin_trace=True, guide=guide, hermitian=True)
    direction = np.kron(np.kron(directions[0], directions[1]), directions[2])
    represented = expanded(roots, out)
    for c, a, ref in zip(roots, represented, exact):
        np.testing.assert_allclose(c @ temporal.closure(out), ref[:, 0], atol=3e-13)
        np.testing.assert_allclose(a @ direction, ref @ direction, atol=3e-13)
        np.testing.assert_allclose(c @ transfer[0].conj(), ref @ direction, atol=3e-13)
    assert any(np.linalg.norm(a-b) > 1e-3 for a, b in zip(represented, exact))
    free, tooth, _ = temporal.advance(centers, raw, maps, charges=charges, rank=rank, hermitian=True)
    for c, represented in zip(free, expanded(free, tooth)):
        np.testing.assert_allclose(c @ temporal.closure(tooth), represented[:, 0], atol=3e-13)
    assert np.linalg.norm(temporal.closure(tooth)-np.eye(1, rank)[0]) > 1e-3
    with pytest.raises(ValueError, match='every active'):
        temporal.advance(centers, raw, maps, charges=charges, rank=rank, guide=(guide[0][:-1], guide[1][:-1]))


def test_site_batch_matches_separate_teeth():
    eta = temporal.influence_coefficients(bath.RationalBath(jnp.array([-.1-.2j]),
                                                               jnp.array([.02]), .01), 1., 4)
    maps = temporal.influence_maps(eta)
    a = temporal.initial_tooth(4, 3)
    rows = (jnp.arange(12.).reshape(4, 3),)
    def step(c, x):
        return temporal.advance(c, x, maps, charges=(3,), rank=3, pin_trace=True)[:2]
    batched = jax.vmap(step)(tuple(jnp.stack([v, -v]) for v in rows), jnp.stack([a, a]))
    first = step(rows, a)
    for actual, ref in zip(jax.tree.leaves(batched), jax.tree.leaves(first)):
        np.testing.assert_allclose(actual[0], ref, rtol=2e-13, atol=2e-13)
