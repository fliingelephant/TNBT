"""Huang Table III inputs and position estimators for localized quantum holes."""
from pathlib import Path

import numpy as np
from scipy.constants import Boltzmann, c, electron_volt, h

from tnbt.bath import KB_CM_PER_K


DATA = Path(__file__).with_name('data')
SPACING_ANGSTROM = 7.19
HOPPING_MEV = 83.
MEV_PER_WAVENUMBER = h * c / electron_volt * 1e5


def huang_inputs(sites, temperature):
    modes = np.genfromtxt(DATA / 'huang2026_tableIII_modes.csv', delimiter=',', names=True)
    frequency, reorganization = modes['frequency_cm_inv'], modes['reorganization_cm_inv']
    reference = np.genfromtxt(DATA / 'rubrene_model_mobility.csv', delimiter=',', names=True)
    matching = reference[reference['temperature_K'] == temperature]['Huang2026_SPA_R1']
    # e a²/(2 k_B T), with site²/fs converted to cm²/(V s).
    factor = (SPACING_ANGSTROM * 1e-8) ** 2 / (2 * temperature * Boltzmann / electron_volt * 1e-15)
    meta = dict(source='arXiv:2609.28318, SI Tables III–IV and section V.B',
                model='one hole, open chain, independent undamped site-local quantum oscillators',
                preparation='localized site projector times free thermal phonons',
                bath_input='huang2026_tableIII_modes.csv', initial_site_zero_based=(sites - 1) // 2,
                hopping_meV=HOPPING_MEV, spacing_angstrom=SPACING_ANGSTROM,
                reorganization_sum_cm_inv=float(reorganization.sum()),
                thermal_force_variance_cm_inv_squared=float(np.sum(
                    reorganization * frequency / np.tanh(frequency / (2 * KB_CM_PER_K * temperature)))),
                site2_per_fs_to_cm2_per_Vs=factor,
                spa_R1_reference_cm2_per_Vs=float(matching[0]) if len(matching) else None)
    return frequency, reorganization, meta


def position_observables(times, populations, initial_site, dt_out_fs, mobility_factor):
    """Compute moments and secants directly from the supplied weights on the output grid."""
    p = np.asarray(populations)
    t = np.asarray(times)
    x = np.arange(p.shape[1], dtype=np.float64) - initial_site
    mean, second = p @ x, p @ (x ** 2)
    variance = second - mean ** 2
    edge = p[:, 0] + p[:, -1]
    width = min(initial_site, p.shape[1] - 1 - initial_site)
    mirror = np.abs(p[:, initial_site-width:initial_site][:, ::-1]
                    - p[:, initial_site+1:initial_site+width+1])
    windows = {}
    for left in range(0, int(t[-1]), 50):
        right = left + 50
        i, j = np.rint(np.array([left, right]) / dt_out_fs).astype(int)
        if j >= len(t) or not np.allclose(t[[i, j]], [left, right], rtol=0, atol=1e-9):
            continue
        windows[f'{left}-{right}'] = dict(
            mu_second_moment=float((second[j] - second[i]) * mobility_factor / 50),
            mu_centered=float((variance[j] - variance[i]) * mobility_factor / 50))
    moments = dict(mean_position_sites=mean, second_moment_sites2=second, variance_sites2=variance,
                   edge_probability=edge)
    scores = dict(max_trace_error=float(np.max(np.abs(p.sum(axis=1) - 1))), min_population=float(p.min()),
                  max_negative_population_mass=float(-np.minimum(p, 0).sum(axis=1).min()),
                  max_edge_population=float(edge.max()), max_mirror_asymmetry=float(mirror.max(initial=0.)),
                  window_mobility_cm2_per_Vs=windows)
    return moments, scores
