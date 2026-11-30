"""Verify positional estimators and paired finite-window scoring on a known ensemble."""
import csv
import json

import numpy as np
import pytest

from benchmarks.rubrene.huang import huang_inputs
from benchmarks.rubrene.score_spa import MOMENT_FILE, MOBILITY_FILE, POPULATION_FILE, score_completed


def test_spa_raw_and_normalized_scores_and_distinct_mobilities(tmp_path):
    t = np.array([0., 150., 300., 350., 450.])
    p = np.zeros((len(t), 200), dtype=np.float64)
    second = np.array([0., .125, .25, .5, .75])
    p[:, 99], p[:, 100] = 1-second, second
    variance = second-second**2
    between = np.array([0., .01, .02, .03, .04])
    np.savez(tmp_path / POPULATION_FILE, temperature_K=[300], time_fs=t, site_index=np.arange(200),
             initial_site=99, trajectory_count=[100], mean_population=p[None], population_sem=np.full((1, len(t), 200), .002))
    with (tmp_path / MOMENT_FILE).open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('temperature_K', 'time_fs', 'trajectory_count', 'ensemble_mean_displacement_sites',
                         'ensemble_second_moment_sites2', 'ensemble_second_moment_sem_sites2',
                         'ensemble_variance_sites2', 'ensemble_variance_jackknife_se_sites2',
                         'mean_trajectory_variance_sites2', 'mean_trajectory_variance_sem_sites2',
                         'between_trajectory_mean_variance_sites2'))
        writer.writerows((300, time, 100, m, m, .01, v, .02, v-b, .03, b)
                         for time, m, v, b in zip(t, second, variance, between, strict=True))
    factor = (7.19e-8)**2 / (2 * 8.6173303e-5 * 300 * 1e-15)
    m2_mu = (second[3]-second[2])*factor/50
    centered_mu = (variance[3]-variance[2])*factor/50
    trajectory_mu = centered_mu-(between[3]-between[2])*factor/50
    with (tmp_path / MOBILITY_FILE).open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('temperature_K', 'published_mobility_cm2_Vs', 'published_se_cm2_Vs',
                         'trajectory_variance_mobility_cm2_Vs', 'trajectory_variance_se_cm2_Vs',
                         'second_moment_mobility_cm2_Vs', 'second_moment_se_cm2_Vs',
                         'ensemble_variance_mobility_cm2_Vs', 'ensemble_variance_jackknife_se_cm2_Vs'))
        writer.writerow((300, trajectory_mu, .1, trajectory_mu, .1, m2_mu, .2, centered_mu, .3))
    freq, reorg, physics = huang_inputs(200, 300)
    meta = dict(**physics, complete=True, args=dict(sites=200, temp=300))
    measurement = tmp_path / 'measurement.npz'
    # A twofold norm loss or gain is visible in the raw comparison. The normalized row matches the source.
    np.savez(measurement, meta=json.dumps(meta), populations=2*p, time_fs=t, norm_squared=np.full(len(t), 2.),
             frequency_cm_inv=freq, reorganization_cm_inv=reorg, damping_cm_inv=np.zeros_like(freq))
    scores = score_completed(measurement, data_dir=tmp_path)
    with np.load(tmp_path / 'measurement.spa.npz') as score:
        np.testing.assert_array_equal(score['tn_raw_half_L1'], .5*np.ones(len(t)))
        np.testing.assert_array_equal(score['tn_normalized_half_L1'], np.zeros(len(t)))
        np.testing.assert_array_equal(score['tn_normalized_minus_spa_ensemble_second_moment_sites2'], np.zeros(len(t)))
        np.testing.assert_array_equal(score['tn_normalized_minus_spa_ensemble_variance_sites2'], np.zeros(len(t)))
        np.testing.assert_array_equal(score['tn_raw_population_profiles'], 2*score['spa_mean_population_profiles'])
        assert np.all(score['spa_population_sem_profiles'] == .002)
    mu = scores['tn_normalized']['mobility_300_350_fs_cm2_Vs']
    assert mu['second_moment_minus_spa'] == pytest.approx(0., abs=1e-14)
    assert mu['ensemble_variance_minus_spa'] == pytest.approx(0., abs=1e-14)
    source = scores['source_mobility_300_350_fs']
    assert source['published_mobility_cm2_Vs'] != mu['ensemble_variance']
    assert source['second_moment_se_cm2_Vs'] == .2 and source['ensemble_variance_jackknife_se_cm2_Vs'] == .3
    # A Gaussian measurement carries the trace in the raw site weights.
    np.savez(measurement, meta=json.dumps(meta), populations=p, time_fs=t,
             frequency_cm_inv=freq, reorganization_cm_inv=reorg)
    scores = score_completed(measurement, data_dir=tmp_path)
    assert scores['tn_raw']['max_population_half_L1'] == 0.
    assert scores['tn_normalization_denominator'].startswith('sum')
    for changed in (dict(meta, complete=False), dict(meta, args=dict(sites=201, temp=300))):
        np.savez(measurement, meta=json.dumps(changed))
        assert score_completed(measurement, data_dir=tmp_path, matched_only=True) is None
        with pytest.raises(ValueError, match='completed 200-site'):
            score_completed(measurement, data_dir=tmp_path)
