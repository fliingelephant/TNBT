"""Four-slot rotational averages, real pooled detector fits and resumable observations."""
from itertools import product

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tnbt import FrenkelMaterial, isotropic_2des, polarization_plan, solve_2des, stratified_frames, stream_measurements


def test_ordered_complex_fields_and_double_crossed_rotation_tensor():
    rng = np.random.default_rng(182)
    lab = rng.normal(size=(4, 3)) + 1j*rng.normal(size=(4, 3))
    angles = np.deg2rad([45., -45., 90., 0.])
    dc = np.column_stack([np.cos(angles), np.sin(angles), np.zeros(4)])
    names, groups = polarization_plan({'lab': lab, 'dc': 'double_crossed'})
    rotations = Rotation.create_group('I').as_matrix()
    for ch, sample in enumerate((lab, dc)):
        fields = np.einsum('rij,nj->nri', rotations, sample)
        for family in (0, 1):
            ordered = fields.copy()
            ordered[[family, 3]] = ordered[[family, 3]].conj()
            exact = np.einsum('ri,rj,rk,rl->ijkl', *ordered)/len(rotations)
            value = sum(det.weights[ch, family]*np.einsum('i,j,k,l->ijkl', g.first, g.second, det.third, det.fourth)
                        for g in groups for det in g.readouts)
            np.testing.assert_allclose(value, exact, rtol=4e-14, atol=4e-15)


def test_strata_are_reproducible_across_shards_and_unbiased_on_complete_blocks():
    ids = np.array([11, 10, 8, 7, 9, 6, 5, 0, 3, 2, 4, 1])
    frame = stratified_frames(ids, 81)
    np.testing.assert_array_equal(frame, np.concatenate([stratified_frames(shard, 81) for shard in np.array_split(ids, 4)]))
    for block in range(2):
        np.testing.assert_array_equal(np.sort(frame[ids//6 == block]), np.arange(6))
    # Identical disorder isolates orientation averaging. Separate scalar draws also
    # check which physical frame is assigned to each lane of the material batch.
    h = np.array([[25., 58.], [58., -15.]])
    mu = np.array([[.76, .21, -.48], [-.32, .63, .35]])
    opts = dict(polarization=('parallel', 'cross', 'double_crossed'), degree=2, observability='trace_only',
              pathways=('R1', 'R3'), k_exp=0, back_rank=4)
    args = (h, None, mu, 1, 1, 1, 2.)
    *_, ref, _ = isotropic_2des(*args, **opts)
    *_, got, _, info = isotropic_2des(*args, site_energy_shifts=np.zeros((6, 2)), draw_ids=ids[:6],
                                    orientation_seed=81, return_info=True, **opts)
    np.testing.assert_array_equal(info['frames'], frame[:6])
    for pol, rs in got.items():
        for name, x in rs.items():
            np.testing.assert_allclose(x.mean(axis=0), ref[pol][name], atol=3e-14)


def test_resuming_an_interrupted_population_chunk_preserves_every_signed_sample(tmp_path, monkeypatch):
    from tnbt.checkpoint import OpticalCheckpoint

    h = np.array([[18., 71.], [71., -31.]])
    b = dict(freq=[160.], rate=[17.], hr=[.13], temp=[260.])
    args = (h, b, np.array([[1., .4j], [.6, .5], [.2j, -.7], [.3, .9]]), 1, 4, 1, 3.)
    kw = dict(degree=2, arm_rank=2, back_rank=2, bundle_rank=3, observability='full',
            t1_batch_size=2, k_exp=1, q_samples=2, t2_pilot_samples=2, basis='wh')
    ref = solve_2des(*args, **kw)[3]
    stream = FrenkelMaterial.stream
    save = OpticalCheckpoint.save
    committed = {}

    def remember(journal, block):
        save(journal, block)
        if journal.path.name.startswith('block-'):
            committed.update(block)

    def interrupt(self, *a, **k):
        for t, state, cursor in stream(self, *a, **k):
            yield t, state, cursor
            if committed and t == 2:
                raise InterruptedError('end of allocation')
    with monkeypatch.context() as m:
        m.setattr(FrenkelMaterial, 'stream', interrupt)
        m.setattr(OpticalCheckpoint, 'save', remember)
        with pytest.raises(InterruptedError):
            solve_2des(*args, checkpoint=tmp_path, checkpoint_stride=2, **kw)
    result = solve_2des(*args, checkpoint=tmp_path, checkpoint_stride=2, **kw)[3]
    for (_, name), values in committed['values'].items():
        np.testing.assert_array_equal(result[name][:, committed['wait_indices'], :], values)
    for s in result:
        # Independent H100 guide fits and electronic scatters can differ at FP64 roundoff.
        np.testing.assert_allclose(result[s], ref[s], rtol=2e-13, atol=2e-14)
    with monkeypatch.context() as m:
        m.setattr(FrenkelMaterial, 'stream', lambda *a, **k: pytest.fail('replayed a completed trajectory'))
        loaded = solve_2des(*args, checkpoint=tmp_path, **kw)[3]
        for s in result:
            np.testing.assert_array_equal(loaded[s], result[s])
    with pytest.raises(ValueError, match='different optical'):
        solve_2des(*args, checkpoint=tmp_path, **(kw|{'arm_rank': 3}))


def test_opaque_observation_stream_releases_states_and_keeps_native_cursors():
    class State:
        def __init__(self, t): self.clock = t
    calls = []

    def evolve():
        for t in (1, 3, 4):
            calls.append(t)
            yield t, State(t), ('open', t)
    stream = stream_measurements(evolve(), lambda t, state: {'signal': np.array([state.clock, 2*t])})
    t, read, cursor = next(stream)
    assert calls == [1] and cursor == ('open', 1)
    np.testing.assert_array_equal(read['signal'], [1, 2])
    assert [i[0] for i in stream] == [3, 4]


def test_pooled_guides_and_weak_crossed_esa_match_dense_independent_cartesian_oracle():
    from tests.test_spectroscopy import _fock_oracle_3site

    h = np.array([[20., 55.], [55., -35.]])
    mu = np.array([[.9, .28, .15], [-.042, .033, .019]])
    b = dict(freq=[140.], rate=[15.], hr=[.06], temp=[140.])
    channels = ('parallel', 'cross', 'magic_angle', 'double_crossed')
    dt = 2.
    times = np.array([0., dt])
    paths = ('R1', 'R2', 'R3', 'R4', 'R5', 'R6')
    _, _, _, got, _, info = isotropic_2des(h, b, mu, 1, 1, 1, dt, polarization=channels, frame_freq=0.,
        basis='fock', degree=2, arm_rank=8, back_rank=8, bundle_rank=4, k_exp=1, q_samples=2,
        t2_pilot_samples=2, t3_pilot_samples=1, observability='full', return_info=True)
    assert len(info['sources']) == 18
    for g in info['sources']:
        assert [p['direction'] for p in g['passes']] == ['primal', 'adjoint']
        p = g['passes'][-1]
        samples = p['segments']['wait_1_1']
        assert set(samples['readouts']) == set(range(p['pooled_readouts']))
        assert min(samples['weights']) > 0.
    weights = np.array([[1, 1, 1], [4, -1, -1], [1, 0, 0], [0, 1, -1]], float)/np.array([15, 30, 9, 12])[:, None]
    ref = {name: np.zeros((4, 2, 2, 2), complex) for name in paths}
    for i, j, k, l in product(range(3), repeat=4):
        measure = weights@np.array([i == j and k == l, i == k and j == l, i == l and j == k])
        if np.any(measure):
            _, dense = _fock_oracle_3site(h, b, mu[:, [i, j, k, l]].T, times, times, times, n_fock=2)
            for name in paths:
                ref[name] += measure[:, None, None, None]*dense[name]
    for ch, pol in enumerate(channels):
        for name in paths:
            expected = ref[name][ch]
            fraction = 2e-5 if name in ('R3', 'R6') else 5e-7
            np.testing.assert_allclose(got[pol][name], expected, rtol=0, atol=1e-13 + fraction*np.max(abs(expected)))
    assert np.max(np.abs(ref['R3'][1])) < .02*np.max(np.abs(ref['R1'][0]))
    for name in paths:
        np.testing.assert_allclose((got['parallel'][name]+2*got['cross'][name])/3, got['magic_angle'][name], atol=2e-14)

    # A Fock oscillator has four Liouville coordinates here. Rank two really
    # cuts the bath and backbone, so all three channels must use the same fit.
    *_, limited, _ = isotropic_2des(
        h, b, mu, 1, 1, 1, dt, polarization=channels[:3], frame_freq=0., basis='fock', degree=2,
        arm_rank=2, back_rank=2, bundle_rank=4, k_exp=1, q_samples=2, t2_pilot_samples=2,
        t3_pilot_samples=1, observability='full')
    for name in paths:
        np.testing.assert_allclose((limited['parallel'][name] + 2*limited['cross'][name])/3,
                                   limited['magic_angle'][name], atol=2e-15, rtol=0)
    for name in ('R3', 'R6'):
        expected = ref[name][1]
        np.testing.assert_allclose(limited['cross'][name], expected, atol=1.2e-5*np.max(abs(expected)), rtol=0)


def test_prepared_material_uses_the_same_trace_contract_as_the_public_solvers():
    from tnbt import Pump, Readout, linear_absorption, linear_response, response_2des

    h = np.array([[40., 89.], [89., -51.]])
    bath = dict(freq=[120., 280.], hr=[.3, .2], rate=[17., 21.], temp=[293., 120.])
    mu = np.array([1., -.41])
    source = Pump(mu, mu, (Readout(mu, mu, np.ones((1, 2))),))
    material_options = dict(degree=2, basis='wh', k_exp=1)
    material = FrenkelMaterial(h, bath, 6., **material_options)
    signals = {}
    for mode in ('none', 'trace_only'):
        opts = dict(arm_rank=1, back_rank=2, observability=mode)
        curve = linear_response(material, mu, 2, **opts)[1]
        scalar = linear_absorption(h, bath, mu, 2, 6., **material_options, **opts)[1]
        np.testing.assert_allclose(curve, scalar, atol=2e-13, rtol=2e-13)
        paths = ('R1', 'R3')
        direct = response_2des(material, [source], 'oriented', 2, 2, 2, pathways=paths, **opts)[3]['oriented']
        public = solve_2des(h, bath, mu, 2, 2, 2, 6., pathways=paths, **material_options, **opts)[3]
        for p in paths:
            np.testing.assert_allclose(direct[p], public[p], atol=2e-13, rtol=2e-13)
        signals[mode] = curve, direct['R1']
    for a, b in zip(signals['none'], signals['trace_only']):
        assert np.max(abs(a - b)) > 1e-7


@pytest.mark.parametrize('basis', ['bargmann', 'wh', 'fock'])
def test_free_ground_wait_dense_sparse_and_ground_only_restart(tmp_path, monkeypatch, basis):
    from tnbt.checkpoint import OpticalCheckpoint

    h = np.array([[63., 47.], [47., -12.]])
    bath = dict(freq=[160.], rate=[31.], hr=[.24], temp=[205.])
    args = (h, bath, np.array([[1., .4j], [.6, .5], [.2j, -.7], [.3, .9]]), 2, 7, 2, 4.)
    opts = dict(degree=2, arm_rank=2, back_rank=3, k_exp=1, observability='trace_only',
                pathways=('R2', 'R5'), t1_save=[2], t3_save=[2], basis=basis)
    dense = solve_2des(*args, **opts)[3]
    ids = [1, 3, 4, 7]
    ground = FrenkelMaterial.ground
    gaps = []

    def record(*a, **kw):
        gaps.append(a[2])
        return ground(*a, **kw)

    monkeypatch.setattr(FrenkelMaterial, 'ground', record)
    sparse = solve_2des(*args, t2_save=ids, **opts)[3]
    assert gaps == [1, 2, 1, 3]
    for name in sparse:
        np.testing.assert_allclose(sparse[name], dense[name][:, ids, :], atol=2e-14, rtol=2e-13)
        assert abs(sparse[name][0, -1, 0] - sparse[name][0, 0, 0]) > 1e-6

    save = OpticalCheckpoint.save
    def interrupt(journal, payload):
        save(journal, payload)
        if journal.path.name == 'cursor.npz' and payload['blocks'] == 1:
            step, electronic, running_ground = payload['resume']
            assert step == 3 and electronic is None and running_ground is not None
            raise InterruptedError
    gaps.clear()
    with monkeypatch.context() as m:
        m.setattr(OpticalCheckpoint, 'save', interrupt)
        with pytest.raises(InterruptedError):
            solve_2des(*args, t2_save=ids, checkpoint=tmp_path, checkpoint_stride=2, dual_iters=0, **opts)
    assert gaps == [1, 2]
    gaps.clear()
    resumed = solve_2des(*args, t2_save=ids, checkpoint=tmp_path, checkpoint_stride=2, **opts)[3]
    assert gaps == [1, 3]
    for name in sparse:
        np.testing.assert_allclose(resumed[name], sparse[name], atol=2e-14, rtol=2e-13)
