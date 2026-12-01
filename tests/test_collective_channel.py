import itertools
from functools import reduce

import numpy as np
from scipy.linalg import expm

from tnbt.tn import collective_channel


def dense_mpo(mpo):
    partial = {0: np.ones((1, 1))}
    for site in mpo:
        partial = {b: sum(np.kron(left, np.asarray(site[a, b])) for a, left in partial.items())
                   for b in range(site.shape[1])}
    return partial[0]


def test_collective_channel_matches_hilbert_space_with_detunings():
    n, rate, dt = 3, .018, .75
    detunings = [-.45, .1, .26]
    half, full = collective_channel.prepare(n, rate, dt, detunings)
    eye = np.eye(2)
    excited = np.diag([1., 0.])
    lowering = np.array([[0., 0.], [1., 0.]])
    paulis = (eye, np.array([[0., 1.], [1., 0.]]), np.array([[0., -1j], [1j, 0.]]),
              np.diag([1., -1.]))
    basis = np.stack([reduce(np.kron, sites) for sites in itertools.product(paulis, repeat=n)]) / 2**(n/2)
    jump = sum(reduce(np.kron, [lowering if s == i else eye for s in range(n)]) for i in range(n))
    h = sum(detunings[i] * reduce(np.kron, [excited if s == i else eye for s in range(n)])
            for i in range(n))
    rate_op = jump.T @ jump
    actions = -1j * (h @ basis - basis @ h) + rate * (
        jump @ basis @ jump.T - (rate_op @ basis + basis @ rate_op)/2)
    generator = np.einsum('aij,bji->ab', basis, actions).real
    for cores, time in [(half, dt/2), (full, dt)]:
        actual = dense_mpo(cores)
        expected = expm(time * generator)
        np.testing.assert_allclose(actual, expected, atol=7e-13, rtol=7e-13)
        np.testing.assert_allclose(actual[0], np.eye(1, 4**n)[0], atol=5e-13)
        adjoint = dense_mpo([w.swapaxes(2, 3) for w in cores])
        np.testing.assert_allclose(adjoint, expected.T, atol=7e-13, rtol=7e-13)


def test_single_dot_channel_and_identity():
    for rate in [0., 2.]:
        half, full = collective_channel.prepare(1, rate, 2.5)
        for (core,), time in [(half, 1.25), (full, 2.5)]:
            decay = np.exp(-rate * time)
            expected = np.diag([1., np.sqrt(decay), np.sqrt(decay), decay])
            expected[3, 0] = decay-1.
            np.testing.assert_allclose(core[0, 0], expected, atol=1e-12)
