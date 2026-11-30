"""Independent checks on Hilbert-space propagation and wavepacket detector cuts."""
from functools import reduce

import numpy as np
import pytest
from scipy.linalg import expm

from tnbt.vibronic import (HBAR_EV_FS, VibronicHamiltonian, combine, electronic_apply,
                           electronic_density, fit_guide, inner, product_state)


def amplitudes(state):
    chain = np.asarray(state[0])
    for core in state[1:]:
        chain = np.tensordot(chain, np.asarray(core), axes=(-1, 0))
    return chain.ravel()


@pytest.mark.parametrize('method', ['one-site', 'two-site'])
def test_shared_coordinates_ancilla_and_adjoint(method):
    x = np.array([[0., 1.], [1., 0.]])
    y = np.array([[0., -1j], [1j, 0.]])
    z = np.diag([1., -1.])
    e = np.eye(2)
    n = np.arange(3.)
    q = np.diag(np.sqrt(n[1:] / 2), 1)
    q += q.T
    local = (((e, .13*z), (z, .21*x)), ((e, np.diag(.2*n)), (y, -.17*q)))
    h = VibronicHamiltonian(.18*y, local, ancillas=(2, 1))
    dense = np.kron(.18*y, np.eye(12))
    for j, terms in enumerate(local):
        for coupling, operator in terms:
            factors = [coupling, np.eye(4), np.eye(3)]
            factors[j+1] = np.kron(operator, np.eye((2, 1)[j]))
            dense = dense + reduce(np.kron, factors)
    source = product_state([1j, .2], (np.diag(np.sqrt([.65, .35])), [1, 0, 0]))
    expected = expm(-.19j*dense/HBAR_EV_FS) @ amplitudes(source)
    final = h.step(source, .19, 12, krylov=24, method=method)
    assert all(core.dtype == np.complex128 for core in final)
    np.testing.assert_allclose(amplitudes(final), expected, atol=3e-12)
    a = expected.reshape(2, -1)
    np.testing.assert_allclose(electronic_density(final), a @ a.conj().T, atol=3e-12)
    recovered = h.step(final, -.19, 12, krylov=24, method=method)
    np.testing.assert_allclose(amplitudes(recovered), amplitudes(source), atol=5e-12)
    projection = np.array([[.3j, 1.]])
    projected = electronic_apply(final, projection)
    np.testing.assert_allclose(amplitudes(projected), (projection @ a).ravel(), atol=3e-12)


def test_one_site_expands_across_spectator_for_distant_interstate_force():
    x = np.array([[0., 1.], [1., 0.]])
    zero = np.zeros((2, 2))
    e = np.eye(2)
    h = VibronicHamiltonian(zero, (((e, zero),), ((x, x),)))
    source = product_state([1, 0], ([1, 0], [1, 0]))
    final = amplitudes(h.step(source, .24, 2, expansion=2))
    expected = np.zeros(8, dtype=complex)
    expected[[0, 5]] = [np.cos(.24/HBAR_EV_FS), -1j*np.sin(.24/HBAR_EV_FS)]
    np.testing.assert_allclose(final, expected, atol=4e-12)


def test_measurement_factors_select_observed_branch_of_coherent_sum():
    first = product_state([1, 0], ([1, 0],))
    second = product_state([0, 1], ([0, 1j],))
    detector = electronic_apply(second, np.diag([0, 1j]))
    guide = fit_guide([detector], [1.], 1)
    free = combine([first, second], [2., 1j], 1)
    guided = combine([first, second], [2., 1j], 1, guide=guide)
    assert abs(inner(detector, free)) < 1e-12
    np.testing.assert_allclose(inner(detector, guided), 1., atol=1e-12)
    exact = combine([first, second], [2., 1j], 2)
    compressed = combine((exact,), (1.,), 1, guide=guide)
    assert compressed[0].shape[-1] == 1
    np.testing.assert_allclose(inner(detector, compressed), 1., atol=1e-12)
    np.testing.assert_allclose(amplitudes(exact), 2*amplitudes(first) + 1j*amplitudes(second), atol=1e-12)


@pytest.mark.parametrize('method', ['one-site', 'two-site'])
def test_guided_sweep_preserves_weak_complex_readout_after_basis_rotation(method):
    # Both suffixes have identical component magnitudes. The relative phase
    # distinguishes a weak detected branch from a unit-amplitude dark branch.
    v = np.array([1., 1j]) / np.sqrt(2)
    dark = product_state([1, 0], (v, v))
    bright = product_state([0, 1], (v.conj(), v.conj()))
    amplitude = 1.e-9 * np.exp(.71j)
    state = combine((dark, bright), (1., amplitude), 2)
    h = VibronicHamiltonian(np.zeros((2, 2)), (((np.eye(2), np.zeros((2, 2))),),) * 2)
    guide = fit_guide((bright,), (1.e-40,), 1)
    free = h.step(state, .1, 1, expansion=2, method=method)
    measured = h.step(state, .1, 1, expansion=2, method=method, guide=guide)
    assert abs(inner(bright, free)) < 1.e-14
    np.testing.assert_allclose(inner(bright, measured), amplitude, rtol=2.e-5, atol=1.e-20)


@pytest.mark.parametrize('method', ['one-site', 'two-site'])
def test_bond_rank_schedule_tracks_nuclear_cut_positions(method):
    e = np.array([1j, 1.])/np.sqrt(2)
    left = product_state(e, ([1, 0], [1, 0], [1, 0]))
    right = product_state(e, ([0, 1], [0, 1], [1, 0]))
    caps = (1, 2, 1)
    entangled = combine((left, right), (.8, .6j), caps)
    assert tuple(core.shape[-1] for core in entangled[:-1]) == caps
    z = np.diag([.1, -.1])
    h = VibronicHamiltonian(np.zeros((2,2)), (((np.eye(2), z),),) * 3)
    evolved = h.step(entangled, .25, caps, method=method, expansion=2)
    expected = (np.exp(-.25j*.3/HBAR_EV_FS) * .8*amplitudes(left)
                + np.exp(.25j*.1/HBAR_EV_FS) * .6j*amplitudes(right))
    np.testing.assert_allclose(amplitudes(evolved), expected, atol=3e-12)
    assert tuple(core.shape[-1] for core in evolved[:-1]) == caps
    limited = combine((entangled,), (1.,), (2, 1, 2))
    np.testing.assert_allclose(amplitudes(limited), .8*amplitudes(left), atol=3e-12)
    with pytest.raises(ValueError, match='3 positive bond ranks'):
        h.step(entangled, .25, (1, 2))
