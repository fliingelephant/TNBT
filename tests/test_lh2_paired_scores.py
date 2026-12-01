import json

import numpy as np
import pytest

from benchmarks.lh2_2des import convergence, instrument, models
from benchmarks.lh2_2des.compare_exp import index_tiles, ordered_responses


def test_signed_readout_of_exact_prefixes_from_noncontiguous_material_tiles(tmp_path):
    from itertools import product

    axes = tuple(np.arange(5) * spacing for spacing in (8., 4., 8.))
    source = np.arange(125).reshape(5, 5, 5) + 1j
    tiles = []
    for j, indices in enumerate(product(*[([0, 2, 4], [1, 3])] * 3)):
        file = tmp_path / f'tile-{j}.npz'
        np.savez(file, **{f'R{n}': n * source[np.ix_(*indices)] for n in range(1, 7)})
        tiles.append((file, tuple(x[i] for x, i in zip(axes, indices))))
    indexed = index_tiles(tiles[::-1], axes)
    for shape in ((3, 2, 3), (2, 5, 2), (1, 1, 1), (5, 5, 5)):
        cut = source[tuple(slice(n) for n in shape)]
        r, nr = ordered_responses(indexed, shape)
        np.testing.assert_array_equal(r, 6*cut)
        np.testing.assert_array_equal(nr, 15*cut)
        r, nr = ordered_responses(indexed, shape, (('R3',), ('R6',)))
        np.testing.assert_array_equal(r, 3*cut)
        np.testing.assert_array_equal(nr, 6*cut)


def test_two_band_registration_and_native_linear_pixels():
    t = np.arange(0.0, 1600.0, 2.0)
    frame = 12500.0
    red, blue = 11990.0, 12980.0
    corr = np.exp(-t / 180.0) * (
        2 * np.exp(-1j * models.CM_TO_RAD_FS * (red - frame) * t)
        + np.exp(-1j * models.CM_TO_RAD_FS * (blue - frame) * t)
    )
    calibration = instrument.linear_origin(t, corr, frame, 293)
    assert abs(calibration['predicted_gap_cm'] - (blue - red)) < 1.0
    assert abs(calibration['measured_B850_cm'] - 11655.011655) < 1e-5
    assert abs(calibration['measured_gap_cm'] - (12468.8279302 - 11655.011655)) < 1e-5
    _, w, _ = instrument.measured_linear(293)
    q = (w >= 12200.0) & (w <= 12700.0)
    line = instrument.linear_spectrum(t, corr, frame + calibration['delta_cm'], w[q], np.gradient(w)[q], 0.0)
    assert w[q][np.argmax(line)] == calibration['measured_B800_cm']


def test_paired_convergence_uses_reference_scale_frame_and_common_native_delays(tmp_path):
    w = np.array([11300.0, 11495.0, 11695.0, 12369.0, 12569.0, 12900.0])
    signal = np.linspace(0.4, 1.0, w.size**2).reshape(len(w), 1, len(w))
    paths = [tmp_path / 'reference.npz', tmp_path / 'trial.npz']
    for index, (p, delays, norm, origin) in enumerate(
        zip(
            paths,
            ([20.0, 199.0, 200.0, 500.0], [20.0, 100.0, 199.0, 200.0, 500.0]),
            (1.0, 1.04),
            ('calibrated', 'fixed'),
            strict=True,
        )
    ):
        k = origin + '_taper'
        maps = np.repeat(signal, len(delays), axis=1)
        meta = dict(
            temperature_K=293,
            draws=['0'],
            disorder_shifts_cm={'0': [1.0]},
            orientation_seed=17,
            resolution_FWHM_cm=[33.0, 55.0],
            optical_origin_cm={origin: -200.0},
            coherence_windows_fs=[160.0 + 160 * index] * 2,
            material_last_wait_fs=700.0,
            metrics={k: dict(MA20_theory=norm, maps={'MA': {}}, complete_100_to_6000_fs_MA_series=False)},
        )
        np.savez(
            p,
            meta=json.dumps(meta),
            rotating_frame_cm=12000.0,
            **{
                k + '_MA_' + name: value
                for name, value in dict(
                    pump_cm=w,
                    probe_cm=w,
                    waiting_fs=delays,
                    prediction=maps,
                    signed_ESA_prediction=-0.7 * maps,
                ).items()
            },
        )
    report = convergence.compare(*paths, origin='registered')
    result = report['maps']['MA']
    np.testing.assert_allclose(result['relative_L2_by_delay'], 0.04)
    np.testing.assert_allclose(result['signed_ESA']['relative_L2_by_delay'], 0.04)
    np.testing.assert_allclose(report['MA_lower_crosspeak']['early_up_to_500_fs_relative_L2'], 0.04)
    assert result['waiting_fs'] == [20.0, 199.0, 200.0, 500.0]
    assert not report['kinetic_fit_100_to_6000_fs'] and not report['all_evaluated_gates_within_tolerance']
    with np.load(paths[1]) as f:
        contents = dict(f)
    meta['optical_origin_cm']['fixed'] = -205.0
    np.savez(paths[1], **dict(contents, meta=json.dumps(meta)))
    with pytest.raises(ValueError, match='origins differ'):
        convergence.compare(*paths, origin='registered')


def test_paired_lifetime_and_signed_esa_are_independent_gates(tmp_path):
    w = np.array([11200.0, 11495.0, 11695.0, 12369.0, 12569.0, 12900.0])
    t = np.array([20.0, 100.0, 199.0, 200.0, 500.0, 6000.0])
    signal = np.ones((len(w), len(t), len(w)))
    files = []
    for i in (0, 1):
        label = 'absolute_taper'
        stats = dict(
            MA20_theory=1.0,
            maps={'MA': {}},
            complete_100_to_6000_fs_MA_series=True,
            prediction_crosspeak_tau_ps=1.0 + 0.04 * i,
        )
        meta = dict(
            temperature_K=293,
            draws=['0'],
            disorder_shifts_cm={'0': [0.0]},
            orientation_seed=12,
            resolution_FWHM_cm=[33.0, 55.0],
            optical_origin_cm={'absolute': 0.0},
            coherence_windows_fs=[320.0, 320.0],
            material_last_wait_fs=6600.0,
            metrics={label: stats},
        )
        esa = -0.4 * signal
        esa[:, 0, :] = 0.0
        esa[:, 1, :] *= 1.0 + 0.05 * i
        file = tmp_path / f'run-{i}.npz'
        np.savez(
            file,
            meta=json.dumps(meta),
            rotating_frame_cm=12000.0,
            **{
                label + '_MA_' + k: v
                for k, v in dict(
                    pump_cm=w, waiting_fs=t, probe_cm=w, prediction=signal, signed_ESA_prediction=esa
                ).items()
            },
        )
        files.append(file)
    report = convergence.compare(*files)
    assert (
        report['maps']['MA']['within_2_percent_all_delays']
        and report['MA_lower_crosspeak']['within_3_percent']
    )
    assert not report['MA_tau_within_3_percent'] and not report['all_evaluated_gates_within_tolerance']
    esa = report['maps']['MA']['signed_ESA']
    assert esa['dark_reference_delays_fs'] == [20.0] and esa['relative_L2_by_delay'][0] is None
    assert not esa['within_2_percent_all_delays']
    partial = convergence.compare(*files, delays=[20.0, 200.0, 500.0])
    assert not partial['kinetic_fit_100_to_6000_fs'] and partial['all_evaluated_gates_within_tolerance']
