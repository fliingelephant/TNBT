"""Resume finite-horizon optical training from its open cursor and original sample measure."""
import numpy as np
import pytest

from tnbt import Pump, Readout, response_2des, solve_2des
from tnbt.checkpoint import OpticalCheckpoint, OpticalPreparation


class ScalarMaterial:
    """A composable scalar evolution with distinct observed and open coordinates."""
    step_fs = 1.
    frame = 0.
    dtype = np.complex128
    ensemble_shape = ()
    fingerprint = 'scalar-weighted-optics'
    restore_array = staticmethod(np.asarray)
    stage = None

    def __init__(self):
        self.streams = []
        self.fits = 0
        self.banks = 0

    def with_observability(self, mode):
        return self

    def supports_sector(self, ket, bra):
        return max(ket, bra) <= 2

    def boundary(self, n=0, *, adjoint=False):
        return np.asarray(1.+.1*n+(.05j if adjoint else 0.))

    def apply(self, state, operator, dipole, *, adjoint=False):
        mu = dipole[0] if operator.side == 'ket' else dipole[0].conjugate()
        return state*(mu if operator.raise_excitation != adjoint else mu.conjugate())

    def dagger(self, state, *, adjoint=False):
        return np.conj(state)

    def pack(self, states):
        return np.stack(states)

    def unpack(self, state, count):
        return list(state[:count])

    def stream(self, state, steps, ranks, *, adjoint=False, guide=None, batched=False, resume=None):
        requested = set(steps)
        start, opened = (0, state) if resume is None else resume
        self.streams.append((self.stage, start if resume is not None else None))
        delta = (.01 if adjoint else -.015)*1j + (guide['factor']*.013 if guide else 0)
        if resume is None and 0 in requested:
            yield 0, opened, (0, opened)
        for t in range(start+1, max(requested)+1):
            opened = opened*(1+delta) + .003j*t
            if t in requested:
                yield t, .96*opened+.02j*t, (t, opened)

    def evolve(self, state, steps, ranks, **options):
        return {t: frame for t, frame, _ in self.stream(state, steps, ranks, **options)}

    def ground(self, state, step, *, adjoint=False, orthogonalize=False):
        return state*np.exp((.014j if adjoint else -.014j)*step)

    def fit(self, states, weights, bundle_rank, *, backbone_bt, adjoint_guide):
        self.fits += 1
        return {'factor': np.asarray(np.dot(weights, states)/sum(weights))}

    def detectors(self, states):
        self.banks += 1
        return np.asarray(states)

    def read(self, detectors, state, *, batched):
        return np.asarray(state)[..., None]*detectors.conj()


@pytest.mark.parametrize(('mode', 'stage', 'resume_stage'), [
    ('full', 'preparation/pass-0/wait-population', 'pass-0/wait-population'),
    ('full', 'preparation/pass-1/detector-1', 'pass-1/detector-1'),
    ('trace_only', 'preparation/detector-0', 'detector-0'),
    ('full', 'prepared/pump', 'pump'),
])
def test_resuming_training_uses_the_native_cursor_and_same_weighted_frames(
        tmp_path, monkeypatch, mode, stage, resume_stage):
    mat = ScalarMaterial()
    prep_evolve = OpticalPreparation.evolve
    def record(prep, name, *args, **kwargs):
        mat.stage = name
        try:
            return prep_evolve(prep, name, *args, **kwargs)
        finally:
            mat.stage = None
    monkeypatch.setattr(OpticalPreparation, 'evolve', record)
    first, second = np.asarray([.7+.4j]), np.asarray([.4-.1j])
    source = Pump(first, second, (Readout(first, second, np.ones((1, 2))),
                                  Readout(second, first, np.array([[.4, -.6]]))))
    args = (mat, [source], 'ordered', 6, 6, 6)
    opts = dict(pathways=('R1','R2','R3','R4'), t1_save=[0, 3, 6], t2_guide=[0, 6], t2_save=[0, 2, 6],
                t3_save=[0, 2, 6], observability=mode, dual_iters=2 if stage == 'prepared/pump' else 1, q_samples=2,
                t2_pilot_samples=2, t3_pilot_samples=1, t1_batch_size=2, return_info=True)
    reference = response_2des(*args, **opts)
    expected_fits, expected_banks = mat.fits, mat.banks
    mat.streams.clear()
    mat.fits = mat.banks = 0
    save = OpticalCheckpoint.save
    target = tmp_path/'source-0'/stage/'cursor.npz'
    def interrupt(checkpoint, payload):
        save(checkpoint, payload)
        if checkpoint.path == target and payload['resume'] is not None and payload['resume'][0] == 4:
            raise InterruptedError('allocation ended after a committed interior cursor')
    with monkeypatch.context() as patch:
        patch.setattr(OpticalCheckpoint, 'save', interrupt)
        with pytest.raises(InterruptedError):
            response_2des(*args, checkpoint=tmp_path, checkpoint_stride=2, **opts)
    assert not (tmp_path/'source-0/training.npz').exists()
    completed = {name for name, _ in mat.streams if name != resume_stage}
    mat.streams.clear()
    if stage == 'preparation/pass-0/wait-population':
        with pytest.raises(ValueError, match='different optical'):
            response_2des(*args, checkpoint=tmp_path, **(opts | {'observability': 'trace_only'}))
        assert not mat.streams and target.exists()
    resumed = response_2des(*args, checkpoint=tmp_path, checkpoint_stride=3, **opts)
    assert (resume_stage, 4) in mat.streams
    assert not completed.intersection(name for name, _ in mat.streams)
    assert mat.fits == expected_fits
    assert mat.banks == expected_banks
    assert resumed[-1] == reference[-1]
    for path, value in reference[3]['ordered'].items():
        np.testing.assert_array_equal(resumed[3]['ordered'][path], value)
    assert not (tmp_path/'source-0/preparation').exists()
    assert len(list((tmp_path/'source-0/prepared').glob('detector-*.npz'))) == 4
    with np.load(tmp_path/'source-0/training.npz', allow_pickle=False) as file:
        # Only each final fitted guide may add an array leaf to this manifest.
        assert len(file.files) <= 3


def test_frenkel_full_training_resume_preserves_a_guided_population_and_esa(tmp_path, monkeypatch):
    h = np.array([[12., 62.+7j], [62.-7j, -49.]])
    bath = dict(freq=[150.], rate=[25.], hr=[.14], temp=[185.])
    args = (h, bath, np.array([.7+.2j, -.4]), 2, 4, 2, 3.)
    opts = dict(degree=2, arm_rank=2, back_rank=2, k_exp=1, q_samples=2, t2_pilot_samples=2,
                t3_pilot_samples=1, dual_iters=1, t1_batch_size=2, pathways=('R1','R3'),
                t2_save=[0,4], return_info=True)
    expected = solve_2des(*args, **opts)
    save = OpticalCheckpoint.save
    path = tmp_path/'source-0/preparation/pass-0/wait-population/cursor.npz'
    def interrupt(journal, payload):
        save(journal, payload)
        if journal.path == path and payload['resume'] is not None and payload['resume'][0] == 2:
            raise InterruptedError
    with monkeypatch.context() as patch:
        patch.setattr(OpticalCheckpoint, 'save', interrupt)
        with pytest.raises(InterruptedError):
            solve_2des(*args, **opts, checkpoint=tmp_path, checkpoint_stride=2)
    actual = solve_2des(*args, **opts, checkpoint=tmp_path, checkpoint_stride=2)
    for path in ('R1','R3'):
        np.testing.assert_allclose(actual[3][path], expected[3][path], atol=3e-14, rtol=3e-13)
    assert actual[-1]['passes'] == expected[-1]['passes']


def test_resuming_partial_18e58d7_per_probe_detectors_reuses_saved_probes(tmp_path, monkeypatch):
    """Existing 18e58d7 checkpoints store per-probe detector-{j}-{s}.npz files.

    When resuming with some or all probes already saved (and training.npz absent),
    completed detectors must be reused without recomputation while missing probes
    (including any open per-probe cursor) finish cleanly.
    """
    mat = ScalarMaterial()
    prep_evolve = OpticalPreparation.evolve

    def record(prep, name, *args, **kwargs):
        mat.stage = name
        try:
            return prep_evolve(prep, name, *args, **kwargs)
        finally:
            mat.stage = None

    monkeypatch.setattr(OpticalPreparation, 'evolve', record)
    first, second = np.asarray([.7+.4j]), np.asarray([.4-.1j])
    source = Pump(first, second, (Readout(first, second, np.ones((1, 2))),
                                  Readout(second, first, np.array([[.4, -.6]]))))
    args = (mat, [source], 'ordered', 6, 6, 6)
    opts = dict(pathways=('R1', 'R2', 'R3', 'R4'), t1_save=[0, 3, 6], t2_guide=[0, 6], t2_save=[0, 2, 6],
                t3_save=[0, 2, 6], observability='full', dual_iters=1, q_samples=2,
                t2_pilot_samples=2, t3_pilot_samples=1, t1_batch_size=2, return_info=True)
    reference = response_2des(*args, **opts)

    # Interrupt right after all 4 detectors are saved (simulating lock-a8b10: 4/4 detectors, no training.npz)
    save = OpticalCheckpoint.save
    def stop_before_fit(checkpoint, payload):
        if checkpoint.path.name == 'fit-wait_1_1.npz' and 'pass-1' in checkpoint.path.parts:
            raise InterruptedError('stop after detectors before fit-wait_1_1')
        save(checkpoint, payload)

    mat.streams.clear()
    mat.banks = 0
    with monkeypatch.context() as patch:
        patch.setattr(OpticalCheckpoint, 'save', stop_before_fit)
        with pytest.raises(InterruptedError):
            response_2des(*args, checkpoint=tmp_path, checkpoint_stride=2, **opts)
    assert not (tmp_path / 'source-0/training.npz').exists()
    assert len(list((tmp_path / 'source-0/prepared').glob('detector-*.npz'))) == 4
    assert len(list((tmp_path / 'source-0/preparation/pass-1').glob('detector-*.npz'))) == 4

    # Case A: All detectors already saved -> zero detector streams or bank recomputations on resume.
    mat.streams.clear()
    mat.banks = 0
    resumed_all = response_2des(*args, checkpoint=tmp_path, checkpoint_stride=2, **opts)
    assert not any(name and 'detector' in name for name, _ in mat.streams)
    assert mat.banks == 0
    for path, value in reference[3]['ordered'].items():
        np.testing.assert_array_equal(resumed_all[3]['ordered'][path], value)

    # Case B: Partial checkpoint (3/4 detectors saved, 1 probe missing -> e.g. lock-dt1 5/6)
    tmp_partial = tmp_path / 'partial'
    mat.streams.clear()
    mat.banks = 0
    with monkeypatch.context() as patch:
        patch.setattr(OpticalCheckpoint, 'save', stop_before_fit)
        with pytest.raises(InterruptedError):
            response_2des(*args, checkpoint=tmp_partial, checkpoint_stride=2, **opts)
    # Remove one probe (j=1, s=1) to simulate 3/4 finished probes under 18e58d7
    (tmp_partial / 'source-0/prepared/detector-1-1.npz').unlink()
    (tmp_partial / 'source-0/preparation/pass-1/detector-1-1.npz').unlink()
    mat.streams.clear()
    mat.banks = 0
    resumed_partial = response_2des(*args, checkpoint=tmp_partial, checkpoint_stride=2, **opts)
    det_streams = [name for name, _ in mat.streams if name and 'detector' in name]
    assert det_streams == ['pass-1/detector-1-1']
    assert mat.banks == 1
    for path, value in reference[3]['ordered'].items():
        np.testing.assert_allclose(resumed_partial[3]['ordered'][path], value, atol=1e-15, rtol=1e-14)
