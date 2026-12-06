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


def _track_stages(monkeypatch, mat):
    prep_evolve = OpticalPreparation.evolve

    def record(prep, name, *args, **kwargs):
        mat.stage = name
        try:
            return prep_evolve(prep, name, *args, **kwargs)
        finally:
            mat.stage = None

    monkeypatch.setattr(OpticalPreparation, 'evolve', record)


@pytest.mark.parametrize(('mode', 'stage', 'resume_stage'), [
    ('full', 'preparation/pass-0/wait-population', 'pass-0/wait-population'),
    ('full', 'preparation/pass-1/detector-0_1-1', 'pass-1/detector-0_1-1'),
    ('trace_only', 'preparation/detector-0_1-0', 'detector-0_1-0'),
    ('full', 'prepared/pump', 'pump'),
])
def test_resuming_training_uses_the_native_cursor_and_same_weighted_frames(
        tmp_path, monkeypatch, mode, stage, resume_stage):
    mat = ScalarMaterial()
    _track_stages(monkeypatch, mat)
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
    resumed = response_2des(*args, checkpoint=tmp_path, checkpoint_stride=3, keep_prepared=True, **opts)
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
    # Re-entering an already-complete source without keep_prepared clears disposable prepared files and replays.
    replayed = response_2des(*args, checkpoint=tmp_path, checkpoint_stride=3, **opts)
    assert not (tmp_path/'source-0/prepared').exists()
    assert not (tmp_path/'source-0/training.npz').exists()
    for path, value in reference[3]['ordered'].items():
        np.testing.assert_array_equal(replayed[3]['ordered'][path], value)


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
    _track_stages(monkeypatch, mat)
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


@pytest.mark.parametrize('mode', ['trace_only', 'full'])
@pytest.mark.parametrize('stop_probe', [0, 1])
def test_interrupted_three_probe_detector_batch_preserves_lane_identity(tmp_path, monkeypatch, mode, stop_probe):
    """Interrupting a 3-probe batch after probe 0 or 1 commits must never misassign remaining lanes."""
    first, second = np.asarray([.7 + .4j]), np.asarray([.4 - .1j])
    wt = np.ones((1, 2))
    source = Pump(first, second, tuple(
        Readout(first * (j + .3j), second * (j + .1 - .2j), wt) for j in (1, 2, 3)
    ))
    opts = dict(pathways=('R1', 'R3'), t1_save=[0, 1], t2_save=[0, 1], t3_save=[0, 1], t2_guide=[0, 1],
                observability=mode, dual_iters=1, q_samples=2, t2_pilot_samples=2,
                t3_pilot_samples=1, t1_batch_size=1)
    plain = response_2des(ScalarMaterial(), [source], ('ordered',), 1, 1, 1, **opts)[3]['ordered']

    save = OpticalCheckpoint.save
    def interrupt(journal, payload):
        save(journal, payload)
        if journal.path.name == f'detector-{stop_probe}-0.npz' and 'preparation' in journal.path.parts:
            raise InterruptedError(journal.path)

    with monkeypatch.context() as patch:
        patch.setattr(OpticalCheckpoint, 'save', interrupt)
        with pytest.raises(InterruptedError):
            response_2des(ScalarMaterial(), [source], ('ordered',), 1, 1, 1,
                          checkpoint=tmp_path, checkpoint_stride=1, **opts)
    resumed = response_2des(ScalarMaterial(), [source], ('ordered',), 1, 1, 1,
                            checkpoint=tmp_path, checkpoint_stride=1, **opts)[3]['ordered']
    for k, expected in plain.items():
        np.testing.assert_allclose(resumed[k], expected, atol=1e-15, rtol=1e-14)


def test_frenkel_unpack_rejects_mismatched_batch_width():
    from tnbt import FrenkelMaterial
    material = FrenkelMaterial(np.zeros((2, 2)), None, 2., k_exp=0)
    packed = material.pack([material.boundary() for _ in range(3)])
    assert len(material.unpack(packed, 3)) == 3
    with pytest.raises(ValueError, match='batch width'):
        material.unpack(packed, 2)


def test_per_sector_rank_dispatch_and_origin_guide_coverage(tmp_path, monkeypatch):
    """Per-sector ranks route to each sector cleanly, and _thin covers the (t1=0, T2=0) origin."""
    mat = ScalarMaterial()
    recorded = []
    orig_stream = ScalarMaterial.stream
    def record_stream(self, state, steps, ranks, **kw):
        recorded.append((self.stage, ranks, kw.get('adjoint', False)))
        return orig_stream(self, state, steps, ranks, **kw)
    monkeypatch.setattr(ScalarMaterial, 'stream', record_stream)
    _track_stages(monkeypatch, mat)
    first, second = np.asarray([.7 + .4j]), np.asarray([.4 - .1j])
    source = Pump(first, second, (Readout(first, second, np.ones((1, 2))),))
    sector_ranks = {(2, 1): (5, 7)}
    dual_sector_ranks = {(1, 1): (4, 6), (2, 1): (3, 5)}
    *_, info = response_2des(
        mat, [source], ('ordered',), 20, 20, 20,
        arm_rank=2, back_rank=3, sector_ranks=sector_ranks, dual_sector_ranks=dual_sector_ranks,
        pathways=('R1', 'R3'), t1_save=[0, 20], t2_save=[0, 1, 5, 10, 20], t3_save=[0, 20],
        t2_guide=[0, 1, 5, 10, 20], observability='full', dual_iters=2,
        q_samples=10, t2_pilot_samples=4, t3_pilot_samples=2, t1_batch_size=2, return_info=True,
    )
    by_stage = {stage: ranks for stage, ranks, _ in recorded if stage is not None}
    assert by_stage['pass-0/pump'] == (2, 3)
    assert by_stage['pass-0/wait-population'] == (4, 6)
    assert by_stage['pass-0/detection-0'] == (2, 3)
    assert by_stage['pass-0/detection-1'] == (3, 5)
    assert by_stage['pass-1/detector-0-0'] == (2, 3)
    assert by_stage['pass-1/detector-0-1'] == (3, 5)
    assert by_stage['pass-3/detector-0-0'] == (2, 3)
    assert by_stage['pass-3/detector-0-1'] == (5, 7)
    assert by_stage['pump'] == (2, 3)
    # Wait production stream has stage=None, adjoint=False, and uses (1, 1) production rank (2, 3).
    assert any(stage is None and ranks == (2, 3) and not adj for stage, ranks, adj in recorded)

    # Origin (t1=0, T2=0) must be included in detection_2_1 guide segments on nonuniform waiting grids.
    det_2_1 = info[0]['passes'][0]['segments']['detection_2_1']
    assert any(t[0] == 0. and t[1] == 0. for t in det_2_1['times_fs'])
    assert min(det_2_1['weights']) > 0.
    assert info[0]['passes'][0]['sector_ranks'] == {'1_0': [2, 3], '1_1': [2, 3], '2_1': [5, 7]}

    # Detector-only (2, 1) refinement in trace_only preserves (1, 0) readouts identically and changes checkpoint key.
    h = np.array([[18., 71.], [71., -31.]])
    b = dict(freq=[160.], rate=[17.], hr=[.13], temp=[260.])
    mu = np.array([.7 + .2j, -.4])
    kw = dict(degree=2, arm_rank=2, back_rank=2, k_exp=1, basis='wh', observability='trace_only',
              pathways=('R1', 'R2', 'R3', 'R4', 'R5', 'R6'), t1_batch_size=2)
    base = solve_2des(h, b, mu, 2, 2, 2, 3., checkpoint=tmp_path, **kw)[3]
    refined = solve_2des(h, b, mu, 2, 2, 2, 3., sector_ranks={(2, 1): (4, 4)}, **kw)[3]
    for path in ('R1', 'R2', 'R4', 'R5'):
        np.testing.assert_array_equal(refined[path], base[path])
    with pytest.raises(ValueError, match='different optical'):
        solve_2des(h, b, mu, 2, 2, 2, 3., checkpoint=tmp_path, sector_ranks={(2, 1): (4, 4)}, **kw)


def test_optical_memory_sizing_reader_bank_tiling_and_host_detectors(tmp_path):
    import jax
    from tnbt import FrenkelMaterial
    from tnbt.optical import KET_UP
    from tnbt.optical_memory import ReaderBank, pilot_batch_limit, tree_nbytes
    from tnbt.tn import comb_multi as comb

    h = np.array([[18., 71.], [71., -31.]])
    b = dict(freq=[160., 280.], rate=[17., 30.], hr=[.13, .08], temp=[260., 260.])
    shifts = np.array([[0., 0.], [25., -15.]])
    mat = FrenkelMaterial(h, b, 2., degree=2, basis='bargmann', site_energy_shifts=shifts, k_exp=1)

    seed = mat.boundary(0, adjoint=True)
    raw_bytes = tree_nbytes(seed)
    est_bytes = mat.state_bytes(seed, (8, 10))
    assert est_bytes > 16 * raw_bytes
    assert pilot_batch_limit(mat, [seed], (8, 10), budget_bytes=est_bytes * 5) == 5

    # Verify default host reader budget uses Slurm MiB (not decimal MB) and handles --mem=0.
    from tnbt.optical_memory import _GIB, _MIB, _default_host_reader_budget_bytes
    old_slurm = __import__('os').environ.get('SLURM_MEM_PER_NODE')
    try:
        __import__('os').environ['SLURM_MEM_PER_NODE'] = '65536'
        assert _default_host_reader_budget_bytes() <= 65536 * _MIB - 40 * _GIB
        __import__('os').environ['SLURM_MEM_PER_NODE'] = '0'
        assert _default_host_reader_budget_bytes() >= 0
    finally:
        if old_slurm is None:
            __import__('os').environ.pop('SLURM_MEM_PER_NODE', None)
        else:
            __import__('os').environ['SLURM_MEM_PER_NODE'] = old_slurm

    # Verify opaque tuple reader fitting within tile_budget does not fail looking for .shape.
    class _TupleMaterial(ScalarMaterial):
        def read(self, detectors, state, *, batched):
            return np.asarray(state)[..., None] * detectors[0].conj()

    tuple_mat = _TupleMaterial()
    tuple_bank = ReaderBank(OpticalPreparation(None, 'k', tuple_mat, 1), tuple_mat, on_gpu=True,
                            resident_budget_bytes=1, tile_budget_bytes=10**9)
    tuple_bank.put((0, 0), (np.ones(2, dtype=np.complex128), np.ones(1)))
    tuple_bank.prepare_production([(0, 0)])
    out_tuple = tuple_bank.read((0, 0), [('R1', np.array([2. + 0j]))], batched=True, width=1)['R1']
    np.testing.assert_allclose(out_tuple, np.array([[2., 2.]]))

    # Verify host detector packing preserves complex128 dipole promotion on a complex64 material,
    # and single-draw unpack returns owned C-order copies (base is None).
    h64 = np.array([[10., 20.], [20., -10.]], dtype=np.float32)
    m64 = FrenkelMaterial(h64, None, 2., degree=2, basis='bargmann',
                          site_energy_shifts=np.zeros((2, 2), dtype=np.float32), k_exp=0, dtype=np.complex64)
    det_frame = m64.apply(m64.boundary(0, adjoint=True), KET_UP, np.array([16777217.0, -16777216.0], dtype=np.complex128))
    host_det = m64.detectors([jax.tree.map(np.asarray, det_frame)])
    ket_one = m64.apply(m64.boundary(0), KET_UP, np.array([1.0, 1.0], dtype=np.complex128))
    np.testing.assert_allclose(np.asarray(m64.read(host_det, ket_one)).ravel(), [1.0, 1.0], atol=1e-12)

    m_single = FrenkelMaterial(h, b, 2., degree=2, basis='bargmann', k_exp=1)
    packed_single = m_single.pack([m_single.boundary(0), m_single.boundary(0)])
    unpacked_single = m_single.unpack(jax.tree.map(np.asarray, packed_single), 2)
    for leaf in jax.tree.leaves(unpacked_single[0]):
        assert leaf.flags['C_CONTIGUOUS'] and leaf.base is None

    # Evolve 4 frames on a 2-draw ensemble and compare host-packed detectors vs JAX prepare_bra_batch.
    det_seed = mat.apply(seed, KET_UP, np.array([0.8, -0.5]))
    frames = mat.evolve(det_seed, [0, 1, 2, 3], (2, 2), adjoint=True)
    host_frames = [jax.tree.map(np.asarray, frames[t]) for t in range(4)]
    det_host = mat.detectors(host_frames)
    det_jax = jax.vmap(lambda xs: comb.prepare_bra_batch(
        xs, mat.prep['pair_mats'], mat.prep['log_scales']))(host_frames)
    for a, b_arr in zip(jax.tree.leaves(det_host), jax.tree.leaves(det_jax), strict=True):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b_arr), atol=1e-14, rtol=0)

    # Verify ReaderBank residency, host streaming, t3 tiling, and disk streaming match identically.
    ket_states = [mat.apply(mat.boundary(0), KET_UP, np.array([0.6, 0.3])) for _ in range(3)]
    ket_batched = mat.pack(ket_states)
    unpacked_host = mat.unpack(jax.tree.map(np.asarray, ket_batched), 3)
    for leaf in jax.tree.leaves(unpacked_host[0]):
        assert leaf.flags['C_CONTIGUOUS'] and leaf.base is None
    expected = np.asarray(mat.read(det_host, ket_batched, batched=True))[..., :2, :]

    products = OpticalPreparation(tmp_path / 'prepared', 'test-key', mat, 2)
    for cfg in (
        dict(resident_budget_bytes=10**12, tile_budget_bytes=10**12, host_budget_bytes=10**12),
        dict(resident_budget_bytes=1, tile_budget_bytes=10**12, host_budget_bytes=10**12),
        dict(resident_budget_bytes=1, tile_budget_bytes=1, host_budget_bytes=10**12),
        dict(resident_budget_bytes=1, tile_budget_bytes=1, host_budget_bytes=1),
    ):
        bank = ReaderBank(products, mat, on_gpu=True, **cfg)
        bank.put((0, 0), det_host)
        assert (0, 0) not in bank._store  # evicted from RAM on GPU when checkpointed
        assert bank.exists((0, 0))
        bank.prepare_production([(0, 0)])
        got = np.asarray(jax.device_get(bank.read((0, 0), [('R1', ket_batched)], batched=True, width=2)['R1']))
        np.testing.assert_allclose(got, expected, atol=1e-14, rtol=0)
        bank.release()
        assert not bank._sizes and not bank._verified

    # Default keep_prepared=False clears prepared/ and training.npz after completion while preserving replay.
    first, second = np.asarray([.7 + .4j]), np.asarray([.4 - .1j])
    source = Pump(first, second, (Readout(first, second, np.ones((1, 2))),))
    clean_dir = tmp_path / 'auto-clean'
    opts = dict(pathways=('R1',), t1_save=[0, 2], t2_save=[0, 2], t3_save=[0, 2], t2_guide=[0, 2],
                observability='full', dual_iters=1, q_samples=2, t2_pilot_samples=2, t3_pilot_samples=1,
                t1_batch_size=2)
    first_run = response_2des(ScalarMaterial(), [source], ('ordered',), 2, 2, 2, checkpoint=clean_dir, **opts)
    assert not (clean_dir / 'source-0/prepared').exists()
    assert not (clean_dir / 'source-0/training.npz').exists()
    replay = response_2des(ScalarMaterial(), [source], ('ordered',), 2, 2, 2, checkpoint=clean_dir, **opts)
    np.testing.assert_array_equal(replay[3]['ordered']['R1'], first_run[3]['ordered']['R1'])


def test_step3_thin_before_kick_merged_pass1_wait_cursor_skip_batched_inner_and_real_mpo(tmp_path, monkeypatch):
    import jax
    from tnbt import FrenkelMaterial
    from tnbt.optical import KET_UP
    from tnbt.tn import comb_multi as comb

    # 1. _thin runs BEFORE third-pulse kick and pass-1 (1,1) waits merge across sectors (1,0) and (2,1).
    mat = ScalarMaterial()
    adjoint_kicks = 0
    orig_apply = ScalarMaterial.apply
    def count_apply(self, state, operator, dipole, *, adjoint=False):
        nonlocal adjoint_kicks
        if adjoint:
            adjoint_kicks += 1
        return orig_apply(self, state, operator, dipole, adjoint=adjoint)
    monkeypatch.setattr(ScalarMaterial, 'apply', count_apply)
    _track_stages(monkeypatch, mat)
    first, second = np.asarray([.7 + .4j]), np.asarray([.4 - .1j])
    source = Pump(first, second, (Readout(first, second, np.ones((1, 2))),
                                  Readout(second, first, np.array([[.4, -.6]]))))
    response_2des(mat, [source], ('ordered',), 8, 4, 8, pathways=('R1', 'R3', 'R4', 'R6'),
                  t1_save=[0, 8], t2_save=[0, 4], t3_save=[0, 8], t2_guide=[0, 4],
                  observability='full', dual_iters=1, q_samples=9, t2_pilot_samples=2,
                  t3_pilot_samples=1, t1_batch_size=2)
    wait_streams = [name for name, _ in mat.streams if name and 'pass-1/wait-population' in name]
    assert len(wait_streams) == 1
    # 2 readouts x 2 sectors x 2 thinned wait seeds = 8 detector third-pulse kicks (not 2x2x9=36),
    # plus 2 readouts x 4 pathways x 2 thinned wait times = 16 second-pulse kicks => 24 total.
    assert adjoint_kicks == 24

    # 2. build_mpo keeps float64 for real H and complex128 for complex off-diagonal H,
    #    and real-root apply_tdvp with a real MPO still evolves complex amplitudes accurately.
    h_real = np.array([[10., 40., -5.], [40., -15., 30.], [-5., 30., 20.]])
    h_cplx = h_real + np.array([[0., 3j, 0.], [-3j, 0., 0.], [0., 0., 0.]])
    mpo_real = comb.build_mpo(h_real)
    assert mpo_real[0][0, 3].dtype == np.float64
    assert comb.build_mpo(h_cplx)[0][0, 3].dtype == np.complex128
    real_roots = comb.kick_ket(comb.vacuum_network(3, dtype=np.float64), np.array([1.0, 0.0, 0.0]), create=True)
    cplx_roots = jax.tree.map(lambda x: x.astype(np.complex128), real_roots)
    r_out = comb.apply_tdvp(real_roots, mpo_real, 2.0, 0, cap=4, probes=None, k_exp=0, krylov_dim=4)
    c_out = comb.apply_tdvp(cplx_roots, mpo_real, 2.0, 0, cap=4, probes=None, k_exp=0, krylov_dim=4)
    for a, b_arr in zip(jax.tree.leaves(r_out), jax.tree.leaves(c_out), strict=True):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b_arr), atol=1e-13, rtol=1e-13)

    # Also verify conserved (1,1) TDVP with real Hamiltonian and real center tensors preserves imaginary parts.
    h2 = np.array([[20.0, 140.0], [140.0, -75.0]])
    mpo2 = comb.build_mpo(h2)
    r11 = comb.kick_bra(comb.kick_ket(comb.vacuum_network(2, dtype=np.float64), np.array([1.0, 0.5]), create=True),
                        np.array([1.0, 0.5]), create=True)
    c11 = jax.tree.map(lambda x: x.astype(np.complex128), r11)
    cuts2 = comb._identity_cuts([jax.numpy.ones(1), jax.numpy.ones(1)], comb._identity_weights(2, 1))
    r11_out = comb.apply_tdvp(r11, mpo2, 3.0, 0, cap=4, probes=None, k_exp=0, krylov_dim=6, identities=cuts2)
    c11_out = comb.apply_tdvp(c11, mpo2, 3.0, 0, cap=4, probes=None, k_exp=0, krylov_dim=6, identities=cuts2)
    for a, b_arr in zip(jax.tree.leaves(r11_out), jax.tree.leaves(c11_out), strict=True):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b_arr), atol=1e-13, rtol=1e-13)

    # 3. Cursor-only boundary emits state=None and skips closing electronic half-sweep while preserving resume.
    baths = [
        dict(freq=[140., 240.], rate=[15., 20.], hr=[.1, .05], temp=[260., 260.]),
        dict(freq=[160.], rate=[18.], hr=[.12], temp=[260.]),
        dict(freq=[140., 240.], rate=[15., 20.], hr=[.1, .05], temp=[260., 260.]),
    ]
    shifts = np.array([[0., 0., 0.], [20., -10., 5.]])
    fm = FrenkelMaterial(h_real, baths, 2., degree=2, basis='bargmann', site_energy_shifts=shifts, k_exp=1)
    seed = fm.apply(fm.boundary(), KET_UP, np.array([0.7, -0.4, 0.3]))
    records = list(fm.stream(seed, (0, 4), (2, 2), cursor_steps=(2,)))
    assert [r[0] for r in records] == [0, 2, 4]
    assert records[1][1] is None
    resumed = list(fm.stream(seed, (0, 4), (2, 2), resume=records[1][2]))
    assert [r[0] for r in resumed] == [4]
    for a, b_arr in zip(jax.tree.leaves(resumed[0][1]), jax.tree.leaves(records[2][1]), strict=True):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b_arr), atol=1e-14, rtol=0)

    # 4. Batched site arm overlaps in detector_inner match sequential site-by-site contraction on heterogeneous modes.
    det_seed = fm.apply(fm.boundary(0, adjoint=True), KET_UP, np.array([0.5, 0.6, -0.2]))
    det_frames = fm.evolve(det_seed, [0, 1, 2], (2, 2), adjoint=True)
    bank = fm.detectors([jax.tree.map(np.asarray, det_frames[t]) for t in range(3)])
    ket_batch = fm.pack([records[0][1], records[2][1]])
    batched_val = np.asarray(fm.read(bank, ket_batch, batched=True))
    # Compute reference sequentially site by site via _scaled_arm_overlap + _root_overlap.
    def seq_inner(det, roots, arms):
        bra_roots, bra_arms, scales = det
        arm_k = comb._kernel(comb._kernel(comb._scaled_arm_overlap, True, (0, None, None, None)),
                             True, (None, 0, None, None))
        root_k = comb._kernel(comb._kernel(comb._root_overlap, True, (0, 0, None, 0)),
                              True, (0, None, 0, 0))
        shape = (2, 3)
        env = {(0, 0): jax.numpy.ones(shape + (1, 1), dtype=fm.dtype)}
        log_s = jax.numpy.zeros(shape, dtype=np.float64)
        for i in range(3):
            ov, al = arm_k(bra_arms[i], arms[i], None, scales[i])
            env, rl = root_k(env, bra_roots[i], roots[i],
                             ov[..., :next(iter(bra_roots[i].values())).shape[-2],
                                :next(iter(roots[i].values())).shape[-2]])
            log_s = log_s + al + rl
        return comb._restore_scale(sum((v[..., 0, 0] for v in env.values()),
                                       jax.numpy.zeros(shape, dtype=fm.dtype)), log_s)
    expected = np.asarray(jax.vmap(seq_inner)(bank, *ket_batch))
    np.testing.assert_allclose(batched_val, expected, atol=1e-14, rtol=1e-14)


def test_reader_bank_prepare_production_reclaims_host_heap_before_budgeting(tmp_path, monkeypatch):
    """GPU production prep trims fragmented host heaps before sizing host reader residency."""
    from tnbt import optical_memory

    calls = []
    monkeypatch.setattr(optical_memory, 'release_host_memory', lambda: calls.append('trim'))
    mat = ScalarMaterial()
    products = OpticalPreparation(tmp_path / 'prepared', 'k', mat, 4)
    bank = optical_memory.ReaderBank(products, mat, on_gpu=True, resident_budget_bytes=1, host_budget_bytes=10**9)
    bank.put((0, 0), np.ones((2,), dtype=np.complex128))
    bank.prepare_production([(0, 0)])
    assert calls == ['trim']
    bank.release()
    assert calls == ['trim', 'trim']


def test_blas3_detector_inner_many_and_conj_ket_parity():
    """BLAS-3 batched detector_inner_many + conj_ket matches legacy _inner and adjoint_state."""
    import jax
    from tnbt import FrenkelMaterial
    from tnbt.optical import BRA_UP, KET_UP
    from tnbt.tn import comb_multi as comb

    h_real = np.array([[100., 60., -15.], [60., -40., 45.], [-15., 45., 25.]])
    baths = [
        dict(freq=[120., 220.], rate=[20., 15.], hr=[.1, .08], temp=[260., 260.]),
        dict(freq=[160.], rate=[18.], hr=[.12], temp=[260.]),
        dict(freq=[140., 240.], rate=[15., 20.], hr=[.1, .05], temp=[260., 260.]),
    ]
    shifts = np.array([[0., 0., 0.], [20., -10., 5.]])
    fm = FrenkelMaterial(h_real, baths, 2., degree=2, basis='bargmann', site_energy_shifts=shifts, k_exp=1)
    det_seed = fm.apply(fm.boundary(0, adjoint=True), KET_UP, np.array([0.5, 0.6, -0.2]))
    det_frames = fm.evolve(det_seed, [0, 1, 2], (2, 2), adjoint=True)
    bank = fm.detectors([jax.tree.map(np.asarray, det_frames[t]) for t in range(3)])

    s0 = fm.apply(fm.boundary(), KET_UP, np.array([0.7, -0.4, 0.3]))
    s1 = fm.apply(fm.boundary(), BRA_UP, np.array([-0.2, 0.8, 0.5]))
    k_a = fm.evolve(s0, [0, 2], (2, 2))
    k_b = fm.evolve(s1, [0, 2], (2, 2))
    batch_a = fm.pack([k_a[0], k_a[2]])
    batch_b = fm.pack([k_b[0], k_b[2]])
    dag_b_full = fm.dagger(batch_b)
    dag_b_roots = fm.dagger_roots(batch_b)

    ref_a = np.asarray(fm.read(bank, batch_a, batched=True))
    ref_b = np.asarray(fm.read(bank, dag_b_full, batched=True))
    got_a, got_b = fm.read_many(
        bank,
        [(batch_a[0], batch_a[1], False), (dag_b_roots[0], dag_b_roots[1], True)],
        batched=True,
    )
    np.testing.assert_allclose(np.asarray(got_a), ref_a, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(np.asarray(got_b), ref_b, rtol=1e-13, atol=1e-14)

    # Also test unbatched (batched=False) path.
    ref_u = np.asarray(fm.read(bank, fm.dagger(k_b[2]), batched=False))
    dr_u = fm.dagger_roots(k_b[2])
    (got_u,) = fm.read_many(bank, [(dr_u[0], dr_u[1], True)], batched=False)
    np.testing.assert_allclose(np.asarray(got_u), ref_u, rtol=1e-13, atol=1e-14)

    # Verify workspace-aware pilot sizing scales monotonically with rank, draws, and Backbone.pack width.
    ws_small = fm.pilot_workspace_bytes(k_a[0], (2, 2))
    ws_big = fm.pilot_workspace_bytes(k_a[0], (8, 16))
    assert ws_big > ws_small > 0
    fm1 = FrenkelMaterial(h_real, baths, 2., degree=2, basis='bargmann', k_exp=1)
    k_a1 = jax.tree.map(lambda x: x[0], k_a[0])
    assert ws_small == 2 * fm1.pilot_workspace_bytes(k_a1, (2, 2))
    # A wide double-kicked seed must reflect quadratic Backbone.pack width scaling.
    wide_roots = [{k: np.zeros((32, v.shape[-2], 32), dtype=v.dtype) for k, v in site.items()} for site in k_a[0][0]]
    ws_wide = fm.pilot_workspace_bytes((wide_roots, k_a[0][1]), (2, 2))
    assert ws_wide > 10 * ws_small


def test_stop_anytime_staged_resume_and_free_waiting_observables(tmp_path):
    """Staged stop_at_t2 + resume matches uninterrupted run bit-for-bit and extracts exact rho_diag/RDM."""
    import jax
    from tnbt import FrenkelMaterial
    from tnbt.optical import response_2des
    from tnbt.polarization import Pump, Readout

    h = np.array([[100., 60., -15.], [60., -40., 45.], [-15., 45., 25.]])
    baths = [dict(freq=[120., 220.], rate=[20., 15.], hr=[.1, .08], temp=[260., 260.])] * 3
    fm = FrenkelMaterial(h, baths, 2., degree=2, basis='bargmann', k_exp=1)
    mu = np.array([0.7, -0.4, 0.3])
    src = [Pump(mu, mu, (Readout(mu, mu, np.ones((1, 2))),))]

    diag_ref = {}
    t1_r, t2_r, t3_r, out_ref, _, rep_ref = response_2des(
        fm, src, ('MA',), 2, 4, 2, arm_rank=2, back_rank=2, observability='trace_only',
        dual_iters=0, t1_batch_size=2, return_info=True, diagnostics=diag_ref,
    )

    # Now run with t2_stage_stride=2 (2 batches of t1 since len(t1)=3, t1_batch_size=2),
    # stopping at t2 step 2 (4 fs), verifying prefix snapshot, then resuming to step 4 (8 fs).
    ckpt = tmp_path / 'staged_ckpt'
    snaps = []
    diag_part = {}
    _, _, _, out_part, _, rep_part = response_2des(
        fm, src, ('MA',), 2, 4, 2, arm_rank=2, back_rank=2, observability='trace_only',
        dual_iters=0, t1_batch_size=2, checkpoint=ckpt, checkpoint_stride=1,
        t2_stage_stride=2, stop_at_t2=1, return_info=True, diagnostics=diag_part,
        on_stage=lambda n, r, d, done: snaps.append((n, done)),
    )
    assert rep_part[0]['stopped_early'] is True
    assert rep_part[0]['complete_t2'] == 2
    assert snaps == [(2, False)]
    for k in out_ref['MA']:
        np.testing.assert_allclose(out_part['MA'][k][:, :2, :], out_ref['MA'][k][:, :2, :], atol=1e-13, rtol=1e-13)

    # Re-running with the same already-satisfied stop_at_t2=1 must be idempotent (no advance).
    diag_idem = {}
    _, _, _, out_idem, _, rep_idem = response_2des(
        fm, src, ('MA',), 2, 4, 2, arm_rank=2, back_rank=2, observability='trace_only',
        dual_iters=0, t1_batch_size=2, checkpoint=ckpt, checkpoint_stride=3,
        t2_stage_stride=2, stop_at_t2=1, return_info=True, diagnostics=diag_idem,
    )
    assert rep_idem[0]['stopped_early'] is True and rep_idem[0]['complete_t2'] == 2
    for k in out_ref['MA']:
        np.testing.assert_allclose(out_idem['MA'][k][:, :2, :], out_ref['MA'][k][:, :2, :], atol=1e-13, rtol=1e-13)

    # Mid-stride stop_at_t2=2 must stop at exact wait index 3 (t2=0,1,2) and ignore any orphaned future cursor.
    orphan = ckpt / 'source-0' / 'batch-0-cursor-w4.npz'
    orphan.write_bytes(b'stale')
    _, _, _, out_mid, _, rep_mid = response_2des(
        fm, src, ('MA',), 2, 4, 2, arm_rank=2, back_rank=2, observability='trace_only',
        dual_iters=0, t1_batch_size=2, checkpoint=ckpt, checkpoint_stride=3,
        t2_stage_stride=2, stop_at_t2=2, return_info=True, diagnostics={},
    )
    assert rep_mid[0]['stopped_early'] is True and rep_mid[0]['complete_t2'] == 3
    for k in out_ref['MA']:
        np.testing.assert_allclose(out_mid['MA'][k][:, :3, :], out_ref['MA'][k][:, :3, :], atol=1e-13, rtol=1e-13)

    # Resume the same checkpoint to full horizon (t2=0..4).
    diag_full = {}
    _, _, _, out_res, _, rep_res = response_2des(
        fm, src, ('MA',), 2, 4, 2, arm_rank=2, back_rank=2, observability='trace_only',
        dual_iters=0, t1_batch_size=2, checkpoint=ckpt, checkpoint_stride=3,
        t2_stage_stride=2, return_info=True, diagnostics=diag_full,
    )
    assert rep_res[0]['stopped_early'] is False
    assert rep_res[0]['complete_t2'] == len(t2_r)
    for k in out_ref['MA']:
        np.testing.assert_allclose(out_res['MA'][k], out_ref['MA'][k], atol=1e-13, rtol=1e-13)
    # Free rho_diag and rdm_t1_0 match across uninterrupted vs resumed runs and preserve trace.
    rd_ref = diag_ref['sources'][0]['rho_diag']
    rd_res = diag_full['sources'][0]['rho_diag']
    rdm_res = diag_full['sources'][0]['rdm_t1_0']
    np.testing.assert_allclose(rd_res, rd_ref, atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(rd_res[0].sum(axis=-1), (mu ** 2).sum(), atol=1e-12)
    np.testing.assert_allclose(np.diagonal(rdm_res, axis1=-2, axis2=-1), rd_res[0], atol=1e-13)
    np.testing.assert_allclose(rdm_res, np.swapaxes(rdm_res.conj(), -1, -2), atol=1e-13)

    # Step-0 resume (stop_at_t2=0 -> full) must NOT double t2=0 signal.
    ckpt0 = tmp_path / 'step0_ckpt'
    _, _, _, _, _, rep0 = response_2des(
        fm, src, ('MA',), 2, 4, 2, arm_rank=2, back_rank=2, observability='trace_only',
        dual_iters=0, t1_batch_size=3, checkpoint=ckpt0, checkpoint_stride=1,
        stop_at_t2=0, return_info=True, diagnostics={},
    )
    assert rep0[0]['stopped_early'] is True and rep0[0]['complete_t2'] == 1
    _, _, _, out0, _, rep0_full = response_2des(
        fm, src, ('MA',), 2, 4, 2, arm_rank=2, back_rank=2, observability='trace_only',
        dual_iters=0, t1_batch_size=3, checkpoint=ckpt0, checkpoint_stride=1,
        return_info=True, diagnostics={},
    )
    assert rep0_full[0]['stopped_early'] is False
    for k in out_ref['MA']:
        np.testing.assert_allclose(out0['MA'][k], out_ref['MA'][k], atol=1e-13, rtol=1e-13)

    # T2=0 zero-length waiting must still populate exact non-zero rho_diag and rdm_t1_0.
    diag_t0 = {}
    response_2des(
        fm, src, ('MA',), 2, 0, 2, arm_rank=2, back_rank=2, observability='trace_only',
        dual_iters=0, t1_batch_size=3, diagnostics=diag_t0,
    )
    np.testing.assert_allclose(diag_t0['sources'][0]['rho_diag'][0, 0].sum(), (mu ** 2).sum(), atol=1e-12)
    np.testing.assert_allclose(diag_t0['sources'][0]['rdm_t1_0'][0], rd_ref[0, 0] * 0 + diag_ref['sources'][0]['rdm_t1_0'][0], atol=1e-13)

    # Resuming a no-diagnostics checkpoint with diagnostics enabled must omit incomplete diagnostics rather than emit zeros.
    ckpt_nod = tmp_path / 'nod_ckpt'
    response_2des(
        fm, src, ('MA',), 2, 4, 2, arm_rank=2, back_rank=2, observability='trace_only',
        dual_iters=0, t1_batch_size=3, checkpoint=ckpt_nod, checkpoint_stride=1, stop_at_t2=1,
    )
    diag_inc = {}
    response_2des(
        fm, src, ('MA',), 2, 4, 2, arm_rank=2, back_rank=2, observability='trace_only',
        dual_iters=0, t1_batch_size=3, checkpoint=ckpt_nod, checkpoint_stride=1, diagnostics=diag_inc,
    )
    assert 0 not in diag_inc['sources']


def test_runtime_ffi_flop_pricing_and_jit_timing():
    """CUDA FFI QR/SVD calls are priced with zero opaque regions and measure() separates JIT compile time."""
    import jax, jax.numpy as jnp
    from benchmarks import runtime

    for target, shapes in (
        ('tnbt_hh_qr_z128', ((16, 4), (4, 4))),
        ('tnbt_hh_qr_large_z128', ((16, 4), (4, 4))),
        ('tnbt_hh_qr_r_z128', ((4, 4),)),
        ('tnbt_hh_qr_r_large_z128', ((4, 4),)),
        ('tnbt_svd_left_z128', ((16, 4), (4,))),
    ):
        def fake_ffi(x, t=target, s=shapes):
            out_types = tuple(jax.ShapeDtypeStruct(sh, x.dtype) for sh in s)
            return jax.ffi.ffi_call(t, out_types if len(out_types) > 1 else out_types[0])(x)

        jpr = jax.make_jaxpr(fake_ffi)(jnp.zeros((16, 4), dtype=jnp.complex128))
        flops, dots, unknown = runtime._program_costs({jpr: 2})
        assert unknown == 0 and flops > 0 and dots == 0, target

    fn = jax.jit(lambda a, b: a @ b)
    a, b = jnp.ones((8, 8)), jnp.ones((8, 8))
    with runtime.measure(count_flops=True) as cold:
        _ = fn(a, b).block_until_ready()
    with runtime.measure(count_flops=True) as warm:
        _ = fn(a, b).block_until_ready()
    assert cold['opaque_regions'] == 0 and warm['opaque_regions'] == 0
    assert cold['flops_estimate'] == warm['flops_estimate'] >= 2 * 8 * 8 * 8
    assert warm['jit_compile_s'] == 0.0
    assert cold['compute_wall_s'] <= cold['wall_s'] + 1e-9


def test_reader_bank_reserves_waiting_headroom_and_stream_releases_states(tmp_path, monkeypatch):
    """ReaderBank subtracts waiting reserve_bytes from GPU headroom and stream_measurements drops states."""
    import gc, weakref
    from tnbt import optical_memory
    from tnbt.optical import stream_measurements

    class _FakeDev:
        def memory_stats(self):
            return {'bytes_limit': 10_000}

    monkeypatch.setattr(optical_memory.jax, 'devices', lambda: [_FakeDev()])
    monkeypatch.delenv('TNBT_GPU_READER_BUDGET_GB', raising=False)
    mat = ScalarMaterial()
    products = OpticalPreparation(tmp_path / 'prepared', 'k', mat, 4)
    bank_data = np.ones((125,), dtype=np.complex128)  # 2000 bytes
    bank = optical_memory.ReaderBank(products, mat, on_gpu=True, host_budget_bytes=10**9)
    bank.put((0, 0), bank_data)
    # 0.85 * 10000 - 5000 = 3500 >= 2000 -> gpu_resident; 0.85 * 10000 - 7000 = 1500 < 2000 -> host_cached.
    bank.prepare_production([(0, 0)], reserve_bytes=5000)
    assert bank._gpu_resident is True
    got = bank.read((0, 0), [('R1', np.ones((1,), dtype=np.complex128))], batched=False, width=1)
    assert isinstance(got['R1'], np.ndarray)
    bank.release()
    bank.put((0, 0), bank_data)
    bank.prepare_production([(0, 0)], reserve_bytes=7000)
    assert bank._gpu_resident is False

    # stream_measurements must release previous step's state & cursor before advancing trajectory.
    class _Token:
        pass

    refs = []

    def gen():
        for step in range(3):
            if refs:
                gc.collect()
                assert all(r() is None for r in refs), f'stale state/cursor retained at step {step}'
            st, cur = _Token(), _Token()
            refs[:] = [weakref.ref(st), weakref.ref(cur)]
            yield step, st, cur
            st = cur = None

    for step, val, cur in stream_measurements(gen(), lambda s, st: np.array([s])):
        assert int(val[0]) == step
        cur = None

