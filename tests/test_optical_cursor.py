"""A checkpoint restores the open Strang state and never renormalizes an optical history."""
import jax
import numpy as np
import pytest

from tnbt.checkpoint import OpticalCheckpoint
from tnbt.material import FrenkelMaterial


def test_ground_evolution_accepts_an_arm_with_one_live_coordinate():
    h = np.diag([20., 10., -30.]) + np.diag([40., 50.], 1) + np.diag([40., 50.], -1)
    bath = dict(freq=[160.], rate=[20.], hr=[.15], temp=[77.])
    material = FrenkelMaterial(h, bath, 2., degree=2, k_exp=1)
    ground = material.boundary()
    evolved = material.evolve(ground, [1], (2, 1))[1]
    np.testing.assert_allclose(material.inner(material.boundary(adjoint=True), evolved), 1., atol=2e-14)


def test_checkpoint_fingerprint_identifies_the_prepared_gates_after_input_mutation():
    bath = dict(freq=[150.], rate=[40.], hr=np.array([.1]), temp=[77.])
    first = FrenkelMaterial(np.eye(2), bath, 4., degree=2)
    bath['hr'][0] = .95
    second = FrenkelMaterial(np.eye(2), bath, 4., degree=2)
    assert first.fingerprint != second.fingerprint
    assert np.max(abs(first.prep['gates_fwd'][0] - second.prep['gates_fwd'][0])) > .01


def test_checkpoint_keeps_one_copy_of_shared_detector_arrays(tmp_path):
    journal = OpticalCheckpoint(tmp_path / 'guide.npz', 'test')
    detector = np.eye(4, dtype=np.complex128)
    journal.save({(np.int64(0), np.int64(1)): [detector, detector]})
    with np.load(journal.path, allow_pickle=False) as archive:
        assert set(archive.files) == {'manifest', 'arr_0'}
    first, second = journal.load()[0, 1]
    assert first is second
    np.testing.assert_array_equal(first, detector)


def test_odd_trajectory_batch_accepts_single_pass_observation_steps():
    material = FrenkelMaterial(np.zeros((1, 1)), None, 1.)
    states = material.pack([material.boundary() for _ in range(3)])
    frames = material.evolve(states, iter([0]), (1, 1), batched=True)
    assert set(frames) == {0}
    np.testing.assert_array_equal(next(iter(frames[0][0][0].values())).ravel(), np.ones(3))


@pytest.mark.parametrize('lanes', [1, 2, 4, 8, 21])
def test_disorder_draws_and_trajectory_lanes_follow_their_own_hamiltonian(lanes):
    from scipy.linalg import expm
    from tnbt import bath
    from tnbt.optical import KET_UP

    h = np.array([[30., 12.-7j], [12.+7j, -20.]])
    shifts = np.array([[13., -4.], [-3., 19.]])
    material = FrenkelMaterial(h, None, 2., frame_freq=0., site_energy_shifts=shifts, k_exp=0)
    dipoles = np.random.default_rng(692).normal(size=(lanes, 2, 2)).astype(complex)
    dipoles[:, 1, 0] += 1j
    seeds = [material.apply(material.boundary(), KET_UP, mu) for mu in dipoles]
    detectors = material.detectors([material.apply(material.boundary(adjoint=True), KET_UP, mu)
                                    for mu in np.eye(2)])
    expected = np.stack([dipoles[:, i] @ expm(-2j*bath.CM_TO_RAD_FS*(h+np.diag(shift))).T
                         for i, shift in enumerate(shifts)])
    state = material.evolve(material.pack(seeds), [1], (1, 2), batched=True)[1]
    values = material.read(detectors, state, batched=True)
    assert values.shape == (2, lanes, 2)
    np.testing.assert_allclose(values, expected, rtol=2e-13, atol=2e-13)
    if lanes == 1:
        scalar = material.evolve(seeds[0], [1], (1, 2))[1]
        np.testing.assert_allclose(material.read(detectors, scalar), expected[:, 0], rtol=2e-13, atol=2e-13)


@pytest.mark.parametrize('ensemble', (False, True))
def test_open_wait_resume_equals_uninterrupted_weighted_evolution(tmp_path, ensemble):
    from tnbt.optical import KET_UP, BRA_UP
    h = np.array([[5.,70.,-10.],[70.,-65.,31.],[-10.,31.,15.]])
    mu = np.array([.3j, .8, -.25j])
    bath = dict(freq=[110.,250.],rate=[11.,0.],hr=[.2,.1],temp=[293.,293.])
    shifts = np.array([[0.,0.,0.],[15.,-3.,12.]]) if ensemble else None
    material = FrenkelMaterial(h,bath,3.,basis='wh',degree=4,k_exp=2,krylov_dim=4,site_energy_shifts=shifts)
    pump = material.apply(material.boundary(),KET_UP,mu)
    delays = material.evolve(pump,[0,1,2],(2,2))
    seeds = [material.apply(delays[i],BRA_UP,mu) for i in (0,1,2)]
    packed = material.pack(seeds)
    identity = material.boundary(1,adjoint=True)
    detector = material.apply(material.apply(material.boundary(adjoint=True),KET_UP,mu),BRA_UP,mu)
    pilots = material.evolve(detector,[0,1],(2,2),adjoint=True)
    guide = material.fit(list(pilots.values()), [.5,.5], 3)
    records = material.stream(packed,range(4),(2,2),guide=guide,batched=True)
    start, _, at_two, final = records
    journal = OpticalCheckpoint(tmp_path/'waiting.npz',material.fingerprint)
    with journal.locked():
        journal.save({'cursor':at_two[2]})
        with pytest.raises(BlockingIOError):
            with journal.locked():
                pass
    cursor = journal.load()['cursor']
    for stored, live in zip(jax.tree.leaves(cursor), jax.tree.leaves(at_two[2]), strict=True):
        np.testing.assert_array_equal(stored, live)
    resumed = list(material.stream(packed,range(4),(2,2),guide=guide,batched=True,resume=cursor))
    assert [r[0] for r in resumed] == [3]
    # Each SVD can choose phases in its virtual frame. Compare all nine
    # electronic amplitudes against the physical trace and independent bath probes.
    vacuum, trace_arms = material.boundary(adjoint=True)
    rng = np.random.default_rng(967)
    for probe in range(3):
        arms = []
        for a in trace_arms:
            if probe:
                v = rng.normal(size=a.shape) + 1j*rng.normal(size=a.shape)
                a = v / np.linalg.norm(v, axis=-2, keepdims=True)
            arms.append(a)
        readers = []
        for ket in np.eye(3):
            for bra in np.eye(3):
                charged = material.apply((vacuum, tuple(arms)), KET_UP, ket)
                readers.append(material.apply(charged, BRA_UP, bra))
        bank = material.detectors(readers)
        np.testing.assert_allclose(material.read(bank, resumed[0][1], batched=True),
                                   material.read(bank, final[1], batched=True), atol=4e-14, rtol=4e-14)
    for resumed_lane, initial_lane in zip(material.unpack(resumed[0][1],3),material.unpack(start[1],3)):
        np.testing.assert_allclose(material.inner(identity,resumed_lane), material.inner(identity,initial_lane),
                                   atol=1e-13,rtol=1e-13)
    with pytest.raises(ValueError,match='different optical'):
        OpticalCheckpoint(journal.path,'other model').load()
