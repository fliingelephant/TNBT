import json
import sys

import numpy as np
import pytest

from benchmarks.lh2_2des import models, run


def test_lh2_runner_uses_requested_modes_and_public_solver(tmp_path, monkeypatch):
    def one_ohmic_pole(xi, wc, temp_k, **kwargs):
        pole = dict(freq=np.array([200.]), rate=np.array([60.]), hr=np.array([.1]), temp=np.zeros(1))
        return pole, dict(n_modes=1, lam_fit=20., lam_target=20.)

    monkeypatch.setattr(models, 'fit_ohmic_cptp', one_ohmic_pole)
    with monkeypatch.context() as missing:
        missing.setattr(models, 'DATA_DIR', tmp_path)
        with pytest.raises(FileNotFoundError):
            models.build_lh2_bath(top_vib=1)
        assert models.build_lh2_bath(top_vib=0)[2]['n_vib'] == 0
    with pytest.raises(ValueError, match='50 modes'):
        models.build_lh2_bath(top_vib=51)
    table = np.loadtxt(models.DATA_DIR / 'legacy_50_modes.csv', delimiter=',', skiprows=1)
    for count in (0, 3, 50):
        baths, _, info = models.build_lh2_bath(top_vib=count)
        indices = np.sort(np.argsort(-table.prod(axis=1))[:count])
        assert info['n_vib'] == count
        for b in (baths[0], baths[-1]):
            np.testing.assert_array_equal(b['freq'][1:], table[indices, 0])
            np.testing.assert_array_equal(b['hr'][1:], table[indices, 1])

    out = tmp_path / 'response.npz'
    monkeypatch.setattr(sys, 'argv', ['lh2', '--preset', 'legacy_50', '--out', str(out), '--t1', '0', '--t3', '0',
                        '--t2-list', '0', '--degree', '2', '--metric', 'plain'])
    run.main()
    with np.load(out) as result:
        meta = json.loads(str(result['meta']))
        assert (meta['observability'], meta['basis'], meta['bath_diag']['n_vib']) == ('trace_only', 'bargmann', 50)
        assert meta['solver_settings']['dual_iters'] == 1
        assert meta['guide']['passes'] == []
        _, dipoles, _ = models.load_1nkz_geometry()
        mu = dipoles @ run.spectroscopy.DODECAHEDRON_POLARIZATIONS[0]
        np.testing.assert_allclose(result['R1'].item(), (mu @ mu)**2)
        np.testing.assert_allclose(result['R6'].item(), -2 * ((mu @ mu)**2 - sum(mu**4)))


@pytest.mark.parametrize(
    'temp,expected', [(293, [280.359034, 301.876402, 178.573297]), (80, [221.710802, 243.228170, 217.672118])]
)
def test_cupellini_draws_and_quadrature(temp, expected):
    import csv

    h, mu, arms, _, info = models.instance('cupellini', temp, '6', bins=57)
    with (models.DATA_DIR / 'sites.csv').open() as f:
        sites = list(csv.DictReader(f))
    order = np.array(info['site_order'])
    sigma = [float(s[f'sigma_{temp}_cm-1']) for s in sites]
    shifts = np.random.default_rng(6).normal(0.0, sigma)
    raw = np.loadtxt(models.DATA_DIR / f'H_vertical_{temp}K.csv', skiprows=1, delimiter=',')[:, 1:]
    np.testing.assert_array_equal(h, (raw + np.diag(shifts))[np.ix_(order, order)])
    np.testing.assert_array_equal(
        mu, [[float(sites[i][f'dipole_{d}_source_units']) for d in 'xyz'] for i in order]
    )
    for a, lam in zip((arms[0], arms[2], arms[1]), expected):
        np.testing.assert_allclose(a['freq'] @ a['hr'], lam, atol=1e-6)
        np.testing.assert_array_equal(a['temp'], temp)


def test_legacy_s06_frozen_poles_and_native_shifts():
    h, _, arms, frame, meta = models.instance('legacy_50', 293, '6')
    h0, _, _, _, _ = models.instance('legacy_50', 293, 'clean')
    expected = np.random.default_rng(6).normal(0.0, [135.0] * 18 + [80.0] * 9)
    np.testing.assert_allclose(np.diag(h - h0), expected[meta['site_order']], atol=1e-11)
    assert frame == 12050 and all(len(b['freq']) == 85 for b in arms)
    assert meta['b850']['n_modes'] == 35


def test_finite_field_responds_to_waiting_frequency_and_pulse_order(monkeypatch):
    from benchmarks.lh2_2des import instrument

    # A single waiting beat has analytic colour selection on each incident field.
    k = models.CM_TO_RAD_FS
    t1 = t3 = np.arange(0.0, 22.0, 2.0)
    t2 = np.arange(0.0, 2002.0, 2.0)
    frame, pump, probe, beat = 12000.0, 12430.0, 11670.0, 270.0
    waiting = np.array([900.0, 1001.0, 1100.0])

    def field(w):
        return np.exp(-0.5 * ((w - 11900.0) / 550.0) ** 2)

    monkeypatch.setattr(instrument, 'pulse_field', lambda _: field)
    for sign in (-1, 1):
        r = np.exp(
            -1j
            * k
            * (sign * (pump - frame) * t1[:, None, None] + beat * t2[None, :, None] + (probe - frame) * t3)
        )
        paths = [r, np.zeros_like(r)] if sign == -1 else [np.zeros_like(r), r]
        actual = instrument.material_spectrum(
            t1,
            t2,
            t3,
            paths,
            frame,
            np.array([pump]),
            waiting,
            np.array([probe]),
            tail='taper',
            resolution=(0, 0),
        ).ravel()
        expected = (
            ((len(t1) - 0.5) * 2) ** 2
            * np.cos(k * beat * waiting)
            * field(pump)
            * field(probe)
            * field(pump - sign * beat)
            * field(probe - beat)
        )
        np.testing.assert_allclose(actual, expected, atol=2e-9, rtol=2e-10)


def test_model_linear_origin_uses_only_linear_spectrum():
    from benchmarks.lh2_2des.instrument import linear_origin

    t = np.arange(0.0, 1001.0, 2.0)
    frame, true_peak = 12000.0, 12700.0
    corr = np.exp((-1j * models.CM_TO_RAD_FS * (true_peak - frame) - 0.006) * t)
    expected = 12468.83 - true_peak
    info = linear_origin(t, corr, frame, 293, band=(12500, 13000))
    assert abs(info['delta_cm'] - expected) < 1
    assert info['native_pixel_cm'] > 0


def test_native_delay_axes(tmp_path):
    from io import BytesIO
    from zipfile import ZipFile

    zpath = tmp_path / 'raw.zip'
    with ZipFile(zpath, 'w') as data:
        for t in (199, 200):
            block = BytesIO()
            np.savetxt(block, [[0.0, 12.3, 12.5], [11.4, t, -2 * t], [11.6, 3 * t, -4 * t]])
            data.writestr(
                f'LH2_raw_data/2DES/293 K/native_MA_phased/2D_Total_Real_{t} fs.txt', block.getvalue()
            )
    native = models.load_lh2_exp_2des(293, 'MA', zip_path=zpath)
    np.testing.assert_array_equal(native['w1'], [12300.0, 12500.0])
    np.testing.assert_array_equal(native['s_real'][0, :, 1], [597.0, 600.0])
    with pytest.raises(KeyError, match='exactly 201'):
        models.load_lh2_exp_2des(293, 'MA', [201], zpath)


def test_dimer_scored_in_disjoint_three_dimensional_tiles(tmp_path):
    from itertools import product
    from benchmarks.lh2_2des.compare_exp import index_tiles, ordered_responses
    from benchmarks.lh2_2des.instrument import material_spectrum

    h = np.array([[12020.0, 85.0], [85.0, 11925.0]])
    t1, t2, t3, paths, frame = run.spectroscopy.solve_2des(
        h,
        None,
        np.array([1.0, 0.7]),
        2,
        2,
        2,
        2.0,
        frame_freq=12000.0,
        degree=2,
        arm_rank=1,
        back_rank=6,
        observability='trace_only',
    )
    grid = (t1, t2, t3)
    shape = tuple(map(len, grid))
    whole = tmp_path / 'whole.npz'
    np.savez(whole, **paths)
    tiles = []
    for number, indices in enumerate(product(([0], [1, 2]), ([0, 2], [1]), ([0, 1], [2]))):
        path = tmp_path / f'tile-{number}.npz'
        np.savez(path, **{k: v[np.ix_(*indices)] for k, v in paths.items()})
        tiles.append((path, tuple(g[i] for g, i in zip(grid, indices))))
    out = []
    for source in ([(whole, grid)], tiles[::-1]):
        pieces = ordered_responses(index_tiles(source, grid), shape)
        out.append(
            material_spectrum(
                *grid,
                pieces,
                frame,
                np.array([11950.0, 12000.0]),
                t2,
                np.array([11950.0, 12000.0]),
                tail='impulsive',
                resolution=(0.0, 0.0),
            )
        )
    np.testing.assert_array_equal(out[0], out[1])
    with pytest.raises(ValueError, match='cover'):
        index_tiles(tiles[:-1], grid)
    with pytest.raises(ValueError, match='Overlapping'):
        index_tiles([*tiles, tiles[0]], grid)


def test_stratified_score_resamples_independent_orientation_blocks(tmp_path, monkeypatch):
    from benchmarks.lh2_2des import compare_exp as scoring

    n = 14
    amplitude = 1 + np.arange(n, dtype=float)**2 / n**2
    w = np.array([11100., 11495., 11695., 12369., 12569., 12800.])
    field = np.linspace(.6, 1., len(w)**2).reshape(len(w), 1, len(w))
    monkeypatch.setattr(scoring.models, 'load_lh2_exp_2des', lambda *a, **k: dict(
        w1=w, w3=w, t2=np.array([20., 100.]), s_real=np.repeat(field, 2, axis=1)))
    monkeypatch.setattr(scoring.instrument, 'material_spectrum',
                        lambda t1, t2, t3, rs, *a, **k: next(rs)[0, 0, 0].real * field)
    monkeypatch.setattr(scoring.instrument, 'linear_origin', lambda *a, **k: dict(measured_B800_cm=12469.))
    linear, responses = [], []
    for i, value in enumerate(amplitude):
        meta = dict(draw=str(i), temp_k=293, preset='cupellini', dt=2., sample_stride=1, bath_diag={})
        path = tmp_path/f'linear-{i}.npz'
        np.savez(path, times=[0., 2.], corr=[1., .9], w_ref=12000., meta=json.dumps(
            dict(meta, mode='linear', polarization='isotropic_linear', solver_settings={})))
        linear.append(path)
        path = tmp_path/f'map-{i}.npz'
        zero = np.zeros((2, 2, 2), complex)
        np.savez(path, t1=[0., 2.], t2=[0., 20.], t3=[0., 2.], w_ref=12000., R1=zero+value,
                 **{f'R{k}': zero for k in range(2, 7)}, meta=json.dumps(
                     dict(meta, mode='2des', polarization='MA', solver_settings=dict(orientation_seed=24))))
        responses.append(path)
    result = tmp_path/'scores.npz'
    report = scoring.compare(responses=responses, linear=linear, raw=None, out=result, delays=[20.],
                             tails=['impulsive'], origins=['absolute'], resolution=[0., 0.],
                             linear_fwhm=0., band=None)
    blocks = list(map(lambda row: list(map(int, row)), report['independent_draw_groups']))
    assert sorted(map(len, blocks)) == [2, 6, 6]
    residuals = [sum(amplitude[g] - amplitude.mean()) / n for g in blocks]
    expected = np.sqrt(3/2)*np.linalg.norm(residuals)
    with np.load(result) as source:
        np.testing.assert_allclose(source['absolute_impulsive_MA_prediction'], field)
        np.testing.assert_allclose(source['absolute_impulsive_MA_ensemble_sem_over_MA20'], field*expected/amplitude.mean())
        # Multiplicative disorder cancels in each replicate's 20 fs normalization.
        np.testing.assert_allclose(source['absolute_impulsive_MA_crosspeak_jackknife_sem'], 0., atol=3e-15)


def test_lh2_runner_batched_draws_match_single_draws(tmp_path, monkeypatch):
    # Shrink to a fast 3-site mock Cupellini model so both linear and 3-pol 2DES run in seconds.
    h0 = np.array([[12300., 95., -18.], [95., 12180., 62.], [-18., 62., 12460.]])
    mu0 = np.array([[0.9, 0.2, 0.1], [-0.3, 0.85, 0.15], [0.2, -0.4, 0.8]])
    b0 = dict(freq=np.array([150.]), rate=np.array([25.]), hr=np.array([0.08]), temp=np.array([293.]))
    sigma = np.array([110., 95., 70.])

    def fake_instance(preset, temp_k, draw, **kwargs):
        order = np.array([0, 2, 1])
        shift = np.zeros(3) if draw == 'clean' else np.random.default_rng(int(draw)).normal(0.0, sigma)
        return (
            (h0 + np.diag(shift))[np.ix_(order, order)],
            mu0[order],
            [b0] * 3,
            float(np.trace(h0) / 3),
            dict(representation='mock', site_order=order.tolist(), shift_cm=shift.tolist()),
        )

    monkeypatch.setattr(models, 'instance', fake_instance)
    common_2des = [
        '--preset', 'cupellini', '--mode', '2des', '--temp-k', '293', '--basis', 'wh',
        '--degree', '2', '--arm-rank', '2', '--back-rank', '2', '--bundle-rank', '3',
        '--dt', '4', '--t1', '4', '--t3', '4', '--t2-list', '0,4', '--polarization', 'MA', 'AP', 'CP',
        '--orientation-seed', '20261130', '--observability', 'full', '--dual-iters', '1',
        '--q-samples', '2', '--t2-pilot-samples', '2', '--t3-pilot-samples', '1', '--krylov-dim', '4', '--k-exp', '1',
    ]
    batch_out = tmp_path / 'batch.npz'
    monkeypatch.setattr(sys, 'argv', ['lh2', '--draws', '0-1', '--out', str(batch_out), *common_2des])
    run.main()
    for d in (0, 1):
        single_out = tmp_path / f'single-{d}.npz'
        monkeypatch.setattr(sys, 'argv', ['lh2', '--draw', str(d), '--out', str(single_out), *common_2des])
        run.main()
        for pol in ('MA', 'AP', 'CP'):
            with np.load(tmp_path / f'batch-draw{d}-{pol}.npz') as b_npz, np.load(tmp_path / f'single-{d}-{pol}.npz') as s_npz:
                bm, sm = json.loads(str(b_npz['meta'])), json.loads(str(s_npz['meta']))
                assert bm['draw'] == sm['draw'] == str(d)
                assert bm['bath_diag'] == sm['bath_diag']
                assert bm['solver_settings'] == sm['solver_settings']
                assert bm['guide']['frames'] == sm['guide']['frames']
                for k in ('R1', 'R2', 'R3', 'R4', 'R5', 'R6'):
                    np.testing.assert_allclose(b_npz[k], s_npz[k], rtol=1e-12, atol=1e-13)

    # Also test linear mode with {draw} template
    common_lin = ['--preset', 'cupellini', '--mode', 'linear', '--temp-k', '293', '--basis', 'wh',
                  '--degree', '2', '--arm-rank', '2', '--back-rank', '2', '--dt', '4', '--t1', '8',
                  '--observability', 'trace_only', '--krylov-dim', '4', '--k-exp', '1']
    monkeypatch.setattr(sys, 'argv', ['lh2', '--draws', '0,2', '--out', str(tmp_path / 'lin-{draw}.npz'), *common_lin])
    run.main()
    for d in (0, 2):
        s_path = tmp_path / f'lin-single-{d}.npz'
        monkeypatch.setattr(sys, 'argv', ['lh2', '--draw', str(d), '--out', str(s_path), *common_lin])
        run.main()
        with np.load(tmp_path / f'lin-{d}.npz') as b_npz, np.load(s_path) as s_npz:
            np.testing.assert_allclose(b_npz['corr'], s_npz['corr'], rtol=1e-12, atol=1e-13)


def test_lh2_runner_sector_ranks_and_exact_orientation_seven_draws(tmp_path, monkeypatch):
    """CLI --sector-ranks serializes cleanly, and exact-orientation batches keep all 6 frames for >=7 draws."""
    h0 = np.array([[12300., 85.], [85., 12180.]])
    mu0 = np.array([[0.9, 0.2, 0.1], [-0.3, 0.85, 0.15]])
    b0 = dict(freq=np.array([150.]), rate=np.array([25.]), hr=np.array([0.08]), temp=np.array([293.]))

    def fake_instance(preset, temp_k, draw, **kwargs):
        shift = np.zeros(2) if draw == 'clean' else np.random.default_rng(int(draw)).normal(0.0, [40., 40.])
        return (h0 + np.diag(shift), mu0, [b0, b0], float(np.trace(h0) / 2),
                dict(representation='mock', site_order=[0, 1], shift_cm=shift.tolist()))

    monkeypatch.setattr(models, 'instance', fake_instance)
    out = tmp_path / 'exact.npz'
    monkeypatch.setattr(sys, 'argv', [
        'lh2', '--draws', '0-6', '--out', str(out), '--preset', 'cupellini', '--mode', '2des',
        '--basis', 'wh', '--degree', '2', '--arm-rank', '2', '--back-rank', '2',
        '--dual-arm-rank', '2', '--dual-back-rank', '2', '--sector-ranks', '2,1=3,3',
        '--bundle-rank', '3', '--dt', '4', '--t1', '0', '--t3', '0', '--t2-list', '0',
        '--polarization', 'MA', '--observability', 'trace_only', '--krylov-dim', '4', '--k-exp', '1',
    ])
    run.main()
    for d in range(7):
        with np.load(tmp_path / f'exact-draw{d}.npz') as npz:
            meta = json.loads(str(npz['meta']))
            assert meta['solver_settings']['sector_ranks'] == {'2,1': [3, 3]}
            assert meta['guide']['frames'] == list(range(6))


def test_lh2_runner_antithetic_blocks_pair_shifts_and_orientations(tmp_path, monkeypatch):
    """--antithetic pairs 12-draw blocks as (+dE, -dE) sharing the same 6 stratified frames."""
    h0 = np.array([[12300., 85.], [85., 12180.]])
    mu0 = np.array([[0.9, 0.2, 0.1], [-0.3, 0.85, 0.15]])
    b0 = dict(freq=np.array([150.]), rate=np.array([25.]), hr=np.array([0.08]), temp=np.array([293.]))

    def fake_instance(preset, temp_k, draw, **kwargs):
        shift = np.zeros(2) if draw == 'clean' else np.random.default_rng(int(draw)).normal(0.0, [40., 40.])
        return (h0 + np.diag(shift), mu0, [b0, b0], float(np.trace(h0) / 2),
                dict(representation='mock', site_order=[0, 1], shift_cm=shift.tolist()))

    monkeypatch.setattr(models, 'instance', fake_instance)
    common = ['--preset', 'cupellini', '--mode', '2des', '--basis', 'wh', '--degree', '2',
              '--arm-rank', '2', '--back-rank', '2', '--dt', '4', '--t1', '0', '--t3', '0',
              '--t2-list', '0', '--polarization', 'MA', '--orientation-seed', '42', '--antithetic',
              '--observability', 'trace_only', '--krylov-dim', '4', '--k-exp', '1']
    # Split 12-draw block across two 6-draw batches (like 2 GPUs) and verify against single draw 7.
    monkeypatch.setattr(sys, 'argv', ['lh2', '--draws', '0-5', '--out', str(tmp_path / 'b-{draw}.npz'), *common])
    run.main()
    monkeypatch.setattr(sys, 'argv', ['lh2', '--draws', '6-11', '--out', str(tmp_path / 'b-{draw}.npz'), *common])
    run.main()
    monkeypatch.setattr(sys, 'argv', ['lh2', '--draw', '7', '--out', str(tmp_path / 'single7.npz'), *common])
    run.main()

    frames_pos = []
    for k in range(6):
        with np.load(tmp_path / f'b-{k}.npz') as zp, np.load(tmp_path / f'b-{k + 6}.npz') as zm:
            mp = json.loads(str(zp['meta']))
            mm = json.loads(str(zm['meta']))
            assert mp['antithetic'] is True and mm['antithetic'] is True
            np.testing.assert_allclose(np.array(mp['bath_diag']['shift_cm']),
                                       -np.array(mm['bath_diag']['shift_cm']), atol=1e-13)
            assert mp['guide']['frames'] == mm['guide']['frames']
            frames_pos.extend(mp['guide']['frames'])
    assert sorted(frames_pos) == list(range(6))
    with np.load(tmp_path / 'b-7.npz') as zb, np.load(tmp_path / 'single7.npz') as zs:
        np.testing.assert_allclose(zb['R1'], zs['R1'], rtol=1e-12, atol=1e-13)
        assert json.loads(str(zb['meta']))['bath_diag'] == json.loads(str(zs['meta']))['bath_diag']
        assert json.loads(str(zb['meta']))['guide']['frames'] == json.loads(str(zs['meta']))['guide']['frames']


@pytest.mark.parametrize('orientation_seed,n_draws,expected_sizes', [
    (24, 24, [12, 12]),
    (None, 12, [2, 2, 2, 2, 2, 2]),
])
def test_antithetic_score_uses_independent_blocks_and_pairs(tmp_path, monkeypatch, orientation_seed, n_draws, expected_sizes):
    from benchmarks.lh2_2des import compare_exp as scoring

    amplitude = 1 + np.arange(n_draws, dtype=float) ** 2 / n_draws ** 2
    w = np.array([11100., 11495., 11695., 12369., 12569., 12800.])
    field = np.linspace(.6, 1., len(w) ** 2).reshape(len(w), 1, len(w))
    monkeypatch.setattr(scoring.models, 'load_lh2_exp_2des', lambda *a, **k: dict(
        w1=w, w3=w, t2=np.array([20., 100.]), s_real=np.repeat(field, 2, axis=1)))
    monkeypatch.setattr(scoring.instrument, 'material_spectrum',
                        lambda t1, t2, t3, rs, *a, **k: next(rs)[0, 0, 0].real * field)
    monkeypatch.setattr(scoring.instrument, 'linear_origin', lambda *a, **k: dict(measured_B800_cm=12469.))
    linear, responses = [], []
    for i, value in enumerate(amplitude):
        base = (i // 12) * 6 + (i % 6)
        sign = 1 if (i % 12) < 6 else -1
        meta = dict(draw=str(i), temp_k=293, preset='cupellini', dt=2., sample_stride=1, bath_diag={},
                    antithetic=True, disorder_base_draw=base, disorder_sign=sign, antithetic_block=i // 12)
        path = tmp_path / f'linear-{orientation_seed}-{i}.npz'
        np.savez(path, times=[0., 2.], corr=[1., .9], w_ref=12000., meta=json.dumps(
            dict(meta, mode='linear', polarization='isotropic_linear', solver_settings={})))
        linear.append(path)
        path = tmp_path / f'map-{orientation_seed}-{i}.npz'
        zero = np.zeros((2, 2, 2), complex)
        solver_settings = {} if orientation_seed is None else dict(orientation_seed=orientation_seed)
        np.savez(path, t1=[0., 2.], t2=[0., 20.], t3=[0., 2.], w_ref=12000., R1=zero + value,
                 **{f'R{k}': zero for k in range(2, 7)}, meta=json.dumps(
                     dict(meta, mode='2des', polarization='MA', solver_settings=solver_settings)))
        responses.append(path)
    result = tmp_path / f'scores-{orientation_seed}.npz'
    report = scoring.compare(responses=responses, linear=linear, raw=None, out=result, delays=[20.],
                             tails=['impulsive'], origins=['absolute'], resolution=[0., 0.],
                             linear_fwhm=0., band=None)
    assert report['antithetic'] is True
    blocks = [list(map(int, row)) for row in report['independent_draw_groups']]
    assert sorted(map(len, blocks)) == expected_sizes
    g = len(blocks)
    residuals = [sum(amplitude[grp] - amplitude.mean()) / n_draws for grp in blocks]
    expected = np.sqrt(g / (g - 1)) * np.linalg.norm(residuals)
    with np.load(result) as source:
        np.testing.assert_allclose(source['absolute_impulsive_MA_ensemble_sem_over_MA20'],
                                   field * expected / amplitude.mean())

    # Mixing plain and antithetic files must fail loudly.
    bad = tmp_path / f'bad-{orientation_seed}.npz'
    with np.load(responses[0]) as src:
        bad_meta = json.loads(str(src['meta']))
        bad_meta['antithetic'] = False
        bad_meta['antithetic_block'] = None
        np.savez(bad, **{k: src[k] for k in src.files if k != 'meta'}, meta=json.dumps(bad_meta))
    with pytest.raises(ValueError, match='sampling|Numerical settings'):
        scoring.compare(responses=[bad, *responses[1:]], linear=linear, raw=None, out=tmp_path / 'bad.npz',
                        delays=[20.], tails=['impulsive'], origins=['absolute'], resolution=[0., 0.],
                        linear_fwhm=0., band=None)

    # Legacy files omitting optional base/sign/block fields must match new files for the same draw,
    # while corrupt supplied block metadata must be rejected loudly.
    legacy_lin = tmp_path / f'legacy-lin-{orientation_seed}.npz'
    with np.load(linear[0]) as src:
        lm = json.loads(str(src['meta']))
        for k in ('disorder_base_draw', 'disorder_sign', 'antithetic_block'):
            lm.pop(k, None)
        np.savez(legacy_lin, **{k: src[k] for k in src.files if k != 'meta'}, meta=json.dumps(lm))
    scoring.compare(responses=responses, linear=[legacy_lin, *linear[1:]], raw=None,
                    out=tmp_path / f'compat-{orientation_seed}.npz', delays=[20.],
                    tails=['impulsive'], origins=['absolute'], resolution=[0., 0.],
                    linear_fwhm=0., band=None)

    corrupt = tmp_path / f'corrupt-{orientation_seed}.npz'
    with np.load(responses[0]) as src:
        cm = json.loads(str(src['meta']))
        cm['antithetic_block'] = 99
        np.savez(corrupt, **{k: src[k] for k in src.files if k != 'meta'}, meta=json.dumps(cm))
    with pytest.raises(ValueError, match='Invalid antithetic_block'):
        scoring.compare(responses=[corrupt, *responses[1:]], linear=linear, raw=None, out=tmp_path / 'bad2.npz',
                        delays=[20.], tails=['impulsive'], origins=['absolute'], resolution=[0., 0.],
                        linear_fwhm=0., band=None)


def test_compare_exp_keil_energy_scaling_2000fs_kinetics_regions_and_prefix(tmp_path, monkeypatch):
    """Verify Keil AP/CP pulse-energy scaling, 2000 fs kinetics, regional correlations, -1000 fs guard, and mixed prefix."""
    from benchmarks.lh2_2des import compare_exp as scoring, convergence

    w = np.array([11370., 11460., 11495., 11595., 11695., 11750., 11900., 12369., 12469., 12569.])
    t_exp = np.array([-1000., 20., 100., 500., 1000., 2000., 2100.])
    base_2d = np.outer(np.linspace(0.4, 1.0, len(w)), np.linspace(0.5, 1.0, len(w)))
    bg_2d = 0.05 * base_2d
    # Physical background-free MA signal with single-exponential cross-peak rise (tau = 0.85 ps) on [100..2000] fs.
    phys_ma = np.stack([
        np.zeros_like(base_2d) if t < 0 else base_2d * (1.0 if t == 20 else 0.2 + 0.8 * (1.0 - np.exp(-t / 850.0)))
        for t in t_exp
    ], axis=1)
    # Raw experimental maps carry a constant pre-overlap (-1000 fs) background that must be subtracted per pixel.
    ma_stack = phys_ma + bg_2d[:, None, :]
    # Experimental AP/CP recorded at 0.6 nJ vs MA at 0.9 nJ -> raw AP/CP must be scaled by (0.9/0.6)^2 = 2.25.
    ap_raw = ma_stack / 2.25
    cp_raw = (0.5 * ma_stack) / 2.25

    def fake_exp(temp_k, pol, zip_path=None):
        folder = {
            'MA': '293K_0p9nJ_MA_phased',
            'AP': '293K_0p6nJ_AP_phased',
            'CP': '293K_0p6nJ_CP_phased',
        }[pol]
        arr = {'MA': ma_stack, 'AP': ap_raw, 'CP': cp_raw}[pol]
        return dict(w1=w, w3=w, t2=t_exp, s_real=arr, folder=folder)

    monkeypatch.setattr(scoring.models, 'load_lh2_exp_2des', fake_exp)
    monkeypatch.setattr(scoring.instrument, 'linear_origin', lambda *a, **k: dict(
        measured_B800_cm=12469., measured_B850_cm=11655., predicted_B850_cm=11865., predicted_B850_height=2.0,
        b850_search_band_cm=[11200., 12100.], b850_pixel_cm=10., delta_cm=0.0))

    # Return background-free theory maps: RMSE hits 0 only when -1000 fs background is subtracted and ch_scale=2.25.
    def fake_material_spectrum(t1, t2, t3, rs, frame, w1, target, w3, **kw):
        amp = next(rs)[0, 0, 0].real
        idx = np.searchsorted(t_exp, target)
        return amp * phys_ma[:, idx, :]

    monkeypatch.setattr(scoring.instrument, 'material_spectrum', fake_material_spectrum)

    # Create 2 draws where draw 0 has horizon 2100 fs and draw 1 has horizon 2200 fs -> allowed under material_wait_end=2100.
    responses, linear = [], []
    for d, horizon in ((0, 2100.), (1, 2200.)):
        t2_axis = np.array([0., 20., 100., 500., 1000., 2000., 2100.]) if horizon == 2100. else np.array([0., 20., 100., 500., 1000., 2000., 2100., 2200.])
        base_meta = dict(draw=str(d), temp_k=293, preset='cupellini', dt=2., sample_stride=1, bath_diag={})
        lp = tmp_path / f'lin-{d}.npz'
        np.savez(lp, times=[0., 2.], corr=[1., 0.9], w_ref=12000., meta=json.dumps(
            dict(base_meta, mode='linear', polarization='isotropic_linear', solver_settings={})))
        linear.append(lp)
        for pol, amp in (('MA', 1.0), ('AP', 1.0), ('CP', 0.5)):
            rp = tmp_path / f'resp-{d}-{pol}.npz'
            zero = np.zeros((2, len(t2_axis), 2), complex)
            np.savez(rp, t1=[0., 2.], t2=t2_axis, t3=[0., 2.], w_ref=12000.,
                     R1=zero + amp, **{f'R{k}': zero for k in range(2, 7)},
                     meta=json.dumps(dict(base_meta, mode='2des', polarization=pol,
                                          solver_settings={'t1_batch_size': 31 if d == 0 else 16})))
            responses.append(rp)

    out_npz = tmp_path / 'keil_scores.npz'
    rep = scoring.compare(
        responses=responses, linear=linear, raw=None, out=out_npz,
        delays=None, tails=['impulsive'], origins=['absolute', 'calibrated_b850'],
        resolution=[0., 0.], linear_fwhm=0., band=None, material_wait_end=2100., score_wait_end=2000.,
    )
    assert rep['exp_background_subtracted'] == {'AP': True, 'CP': True, 'MA': True}
    assert rep['score_wait_end_fs'] == 2000.0
    assert rep['optical_origin_cm']['calibrated_b850'] == pytest.approx(-210.0)
    sc = rep['metrics']['absolute_impulsive']
    assert sc['exp_channel_energy_scale'] == {'MA': 1.0, 'AP': pytest.approx(2.25), 'CP': pytest.approx(2.25)}
    assert sc['complete_100_to_2000_fs_MA_series'] is True
    assert sc['complete_100_to_6000_fs_MA_series'] is False
    assert sc['prediction_crosspeak_tau_2000fs_ps'] == pytest.approx(0.85, rel=1e-3)
    assert sc['measurement_crosspeak_tau_2000fs_ps'] == pytest.approx(0.85, rel=1e-3)
    for pol in ('MA', 'AP', 'CP'):
        assert sc['maps'][pol]['rmse'] < 1e-12
        assert 'B850_diag' in sc['maps'][pol]['regions']
        assert 'B800_diag' in sc['maps'][pol]['regions']
        assert 'B800_to_B850_crosspeak' in sc['maps'][pol]['regions']
        assert sc['maps'][pol]['exp_pre_overlap_map_rms'] > 0
    with np.load(out_npz) as z:
        # 2100 fs guard delay must be excluded by score_wait_end=2000.
        assert np.array_equal(z['absolute_impulsive_MA_waiting_fs'], [20., 100., 500., 1000., 2000.])
        assert len(z['absolute_impulsive_MA_correlation_by_delay']) == 5

    # convergence.compare_scores must gate the 100-2000 fs lifetime (catching a 2x tau mismatch).
    bad_tau_npz = tmp_path / 'bad_tau.npz'
    with np.load(out_npz) as z:
        bad_meta = json.loads(str(z['meta']))
        bad_meta['metrics']['absolute_impulsive']['prediction_crosspeak_tau_2000fs_ps'] = 1.70
        np.savez(bad_tau_npz, **{k: z[k] for k in z.files if k != 'meta'}, meta=json.dumps(bad_meta))
    conv_rep = convergence.compare(out_npz, bad_tau_npz, pulse='impulsive', origin='absolute')
    assert conv_rep['kinetic_fit_100_to_2000_fs'] is True
    assert conv_rep['MA_tau_2000fs_within_3_percent'] is False
    assert conv_rep['all_evaluated_gates_within_tolerance'] is False

    # Omitting negative-delay (-1000 fs) maps when scoring AP+CP must raise explicitly.
    monkeypatch.setattr(scoring.models, 'load_lh2_exp_2des', lambda t, pol, zip_path=None: dict(
        w1=w, w3=w, t2=t_exp[1:], s_real=fake_exp(t, pol)['s_real'][:, 1:, :], folder=fake_exp(t, pol)['folder']))
    with pytest.raises(ValueError, match='negative-delay'):
        scoring.compare(
            responses=responses, linear=linear, raw=None, out=tmp_path / 'no_neg.npz',
            delays=[20., 100.], tails=['impulsive'], origins=['absolute'],
            resolution=[0., 0.], linear_fwhm=0., band=None, material_wait_end=2100.,
        )


def test_lh2_runner_stop_at_t2_resume_and_diag_file(tmp_path, monkeypatch):
    """CLI --stop-at-t2 writes prefix-complete NPZs + source-ordered -diag.npz, then resumes cleanly to full horizon."""
    h0 = np.array([[12300., 85., -15.], [85., 12180., 45.], [-15., 45., 12460.]])
    mu0 = np.array([[0.9, 0.2, 0.1], [-0.3, 0.85, 0.15], [0.2, -0.4, 0.8]])
    b0 = dict(freq=np.array([150.]), rate=np.array([25.]), hr=np.array([0.08]), temp=np.array([293.]))
    order = np.array([2, 0, 1])

    def fake_instance(preset, temp_k, draw, **kwargs):
        return (h0[np.ix_(order, order)], mu0[order], [b0] * 3, float(np.trace(h0) / 3),
                dict(representation='mock', site_order=order.tolist(), shift_cm=[0., 0., 0.]))

    monkeypatch.setattr(models, 'instance', fake_instance)
    monkeypatch.setenv('TNBT_COUNT_FLOPS', '1')
    ckpt = tmp_path / 'ckpt'
    out_tpl = tmp_path / 'lh2-d{draw}.npz'
    common = [
        '--preset', 'cupellini', '--mode', '2des', '--draw', '0', '--out', str(out_tpl),
        '--basis', 'wh', '--degree', '2', '--arm-rank', '2', '--back-rank', '2', '--bundle-rank', '3',
        '--dt', '4', '--t1', '4', '--t3', '4', '--t2-list', '0:12:4', '--t1-batch-size', '2',
        '--polarization', 'MA', 'AP', 'CP', '--orientation-seed', '20261130',
        '--observability', 'trace_only', '--dual-iters', '0', '--krylov-dim', '4', '--k-exp', '1',
        '--checkpoint', str(ckpt), '--checkpoint-stride', '1',
    ]
    # First stop early at t2 = 4 fs (2 saved waits: 0, 4).
    monkeypatch.setattr(sys, 'argv', ['lh2', *common, '--stop-at-t2', '4', '--snapshot-t2', '4'])
    run.main()
    with np.load(tmp_path / 'lh2-d0-MA.npz') as z, np.load(tmp_path / 'lh2-d0-diag.npz') as zd:
        m = json.loads(str(z['meta']))
        assert np.array_equal(z['t2'], [0., 4.])
        assert m['is_complete_horizon'] is False and m['planned_t2_horizon_fs'] == 12.0
        assert m['opaque_regions'] == 0 and m['flops_estimate'] > 0
        assert 'jit_compile_s' in m and 'compute_wall_s' in m
        dm = json.loads(str(zd['meta']))
        assert dm['diag_site_order'] == 'source'
        assert zd['rho_diag'].shape == (2, 2, 3) and zd['rdm_t1_0'].shape == (2, 3, 3)
        np.testing.assert_allclose(zd['rel_trace_drift_by_t2'], 0., atol=1e-12)
        np.testing.assert_allclose(zd['rdm_t1_0'], np.swapaxes(zd['rdm_t1_0'].conj(), -1, -2), atol=1e-12)
        r1_prefix = z['R1'].copy()

    # Resume to full 12 fs horizon and verify prefix matches bit-for-bit.
    monkeypatch.setattr(sys, 'argv', ['lh2', *common])
    run.main()
    with np.load(tmp_path / 'lh2-d0-MA.npz') as z, np.load(tmp_path / 'lh2-d0-diag.npz') as zd:
        m = json.loads(str(z['meta']))
        assert np.array_equal(z['t2'], [0., 4., 8., 12.])
        assert m['is_complete_horizon'] is True
        np.testing.assert_allclose(z['R1'][:, :2, :], r1_prefix, atol=1e-13, rtol=1e-13)
        assert zd['rho_diag'].shape == (2, 4, 3) and zd['rdm_t1_0'].shape == (4, 3, 3)
