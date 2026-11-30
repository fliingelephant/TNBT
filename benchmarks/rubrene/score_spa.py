"""Score a completed Huang localized trajectory against the native SPA ensemble."""
import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.rubrene.huang import DATA, huang_inputs
from benchmarks.runtime import save_npz


SOURCE_DOI = '10.5281/zenodo.22928242'
POPULATION_FILE = 'huang2026_spa_populations.npz'
MOMENT_FILE = 'huang2026_spa_moments.csv'
MOBILITY_FILE = 'huang2026_spa_mobility_statistics.csv'
TEMPERATURES = (200, 250, 300, 350, 400)


def score_completed(measurement, output=None, *, matched_only=False, data_dir=DATA):
    """Write shared-time curves and selected spatial profiles; return the scalar score record."""
    measurement = Path(measurement)
    output = Path(output) if output else measurement.with_suffix('.spa.npz')
    if measurement.resolve() == output.resolve():
        raise ValueError('The measurement and its SPA score need distinct paths.')
    with np.load(measurement, allow_pickle=False) as run:
        meta = json.loads(str(run['meta']))
        args = meta.get('args', {})
        temperature = args.get('temp')
        matched = (meta.get('complete') is True and args.get('sites') == 200
                   and meta.get('initial_site_zero_based') == 99 and temperature in TEMPERATURES)
        if not matched:
            if matched_only:
                return None
            raise ValueError('Scoring requires a completed 200-site localized run from site 99 at a published temperature.')
        frequency, reorganization, physical = huang_inputs(200, temperature)
        if (meta['hopping_meV'] != physical['hopping_meV'] or meta['spacing_angstrom'] != physical['spacing_angstrom']
                or meta['bath_input'] != physical['bath_input'] or 'open chain' not in meta['model']
                or 'independent' not in meta['model'] or meta['preparation'] != physical['preparation']
                or not np.array_equal(run['frequency_cm_inv'], frequency)
                or not np.array_equal(run['reorganization_cm_inv'], reorganization)
                or ('damping_cm_inv' in run and np.any(run['damping_cm_inv']))):
            raise ValueError('The localized Hamiltonian, preparation or oscillator spectrum differs from the Huang model.')
        damping_record = 'zero linewidth array' if 'damping_cm_inv' in run else 'original Table III input declaration'
        raw = run['populations']
        if raw.dtype != np.float64 or raw.ndim != 2 or raw.shape[1] != 200:
            raise ValueError('The measurement must contain 200-site float64 population rows.')
        times = run['time_fs']
        if len(times) != len(raw) or np.any(np.diff(times) <= 0) or not np.isfinite(raw).all():
            raise ValueError('The measurement must contain finite populations at unique increasing times.')
        raw_sum = raw.sum(axis=1)
        if 'norm_squared' in run:
            normalizer = run['norm_squared']
            normalization = 'measured squared purification norm'
        else:
            normalizer = raw_sum
            normalization = 'sum of electronic populations (density trace)'
    if np.any(normalizer <= 0) or not np.isfinite(normalizer).all():
        raise ValueError('A normalized comparison requires a finite positive TN weight at every sample.')

    with np.load(Path(data_dir) / POPULATION_FILE, allow_pickle=False) as source:
        index, = np.flatnonzero(source['temperature_K'] == temperature)
        sites = source['site_index']
        if int(source['initial_site']) != 99 or not np.array_equal(sites, np.arange(200)):
            raise ValueError('The native source requires the original site coordinates and initial site.')
        native_t = source['time_fs']
        shared, irun, ispa = np.intersect1d(np.round(times, 9), np.round(native_t, 9),
                                           assume_unique=True, return_indices=True)
        if not len(shared):
            raise ValueError('The measurement and native SPA need a common time sample.')
        reference_p = source['mean_population'][index, ispa]
        trajectory_count = int(source['trajectory_count'][index])
        profile_indices = np.flatnonzero(np.isin(shared, (0., 50., 150., 300., 350., 450.)) | (shared == shared[-1]))
        profile_sem = (source['population_sem'][index, ispa[profile_indices]]
                       if 'population_sem' in source else None)
    moments = np.genfromtxt(Path(data_dir) / MOMENT_FILE, delimiter=',', names=True, ndmin=1)
    moments = moments[moments['temperature_K'] == temperature]
    if not np.array_equal(moments['time_fs'], native_t) or not np.all(moments['trajectory_count'] == trajectory_count):
        raise ValueError('Native population and moment tables must use the same time grid and trajectory count.')
    moments = moments[ispa]
    mobility_table = np.genfromtxt(Path(data_dir) / MOBILITY_FILE, delimiter=',', names=True, ndmin=1)
    row, = mobility_table[mobility_table['temperature_K'] == temperature]

    x = sites.astype(np.float64) - 99.
    arrays = dict(time_fs=shared, site_index=sites, profile_time_fs=shared[profile_indices],
                  spa_mean_population_profiles=reference_p[profile_indices], tn_population_sum=raw_sum[irun],
                  tn_normalization_weight=normalizer[irun])
    if profile_sem is not None:
        arrays['spa_population_sem_profiles'] = profile_sem
    for name in moments.dtype.names:
        if name not in ('temperature_K', 'time_fs', 'trajectory_count'):
            arrays['spa_' + name] = np.asarray(moments[name], dtype=np.float64)
    source_stats = {name: float(row[name]) for name in (
        'published_mobility_cm2_Vs', 'published_se_cm2_Vs',
        'trajectory_variance_mobility_cm2_Vs', 'trajectory_variance_se_cm2_Vs',
        'second_moment_mobility_cm2_Vs', 'second_moment_se_cm2_Vs',
        'ensemble_variance_mobility_cm2_Vs', 'ensemble_variance_jackknife_se_cm2_Vs')}
    secant = np.flatnonzero(np.isin(shared, (300., 350.)))
    # Equation in the deposited 02.postprocess.py uses this value of k_B (eV/K).
    source_factor = (physical['spacing_angstrom'] * 1e-8)**2 / (2 * 8.6173303e-5 * temperature * 1e-15)
    measured_factor = meta['site2_per_fs_to_cm2_per_Vs']
    scores = dict(source_doi=SOURCE_DOI, source_provenance='huang2026_spa_provenance.json', source_files=[POPULATION_FILE, MOMENT_FILE, MOBILITY_FILE],
                  reference_trajectories=trajectory_count, temperature_K=float(temperature),
                  tn_measurement=measurement.name, tn_revision=meta.get('revision'), tn_parameters=args,
                  tn_representation=meta.get('representation', meta.get('args', {}).get('basis')),
                  tn_normalization_denominator=normalization, tn_population_clipping=False, tn_damping_record=damping_record,
                  spa_site2_per_fs_to_cm2_per_Vs=source_factor, tn_site2_per_fs_to_cm2_per_Vs=measured_factor,
                  paired_secant_uncertainty='paired endpoints for each source trajectory, jackknife for the ensemble variance',
                  spa_boltzmann_eV_per_K=8.6173303e-5,
                  spa_population_normalization='source removes negative roundoff in (-1e-10,0) then normalizes each trajectory at each time before averaging',
                  shared_samples=len(shared), last_shared_fs=float(shared[-1]),
                  max_tn_raw_population_sum_error=float(np.max(np.abs(raw_sum[irun]-1.))),
                  source_mobility_300_350_fs=source_stats, tn_mobility_window_measured=len(secant) == 2)
    for label, p in (('raw', raw[irun]), ('normalized', raw[irun] / normalizer[irun, None])):
        mean, second = p @ x, p @ (x**2)
        variance = second - mean**2
        distance = .5 * np.sum(np.abs(p-reference_p), axis=1)
        d_second = second - moments['ensemble_second_moment_sites2']
        d_var = variance - moments['ensemble_variance_sites2']
        prefix = 'tn_' + label + '_'
        for name, values in dict(population_profiles=p[profile_indices], half_L1=distance, mean_displacement_sites=mean,
                                 second_moment_sites2=second, variance_sites2=variance,
                                 minus_spa_ensemble_second_moment_sites2=d_second,
                                 minus_spa_ensemble_variance_sites2=d_var).items():
            arrays[prefix + name] = values
        branch = dict(max_population_half_L1=float(distance.max()), last_population_half_L1=float(distance[-1]),
                      max_absolute_second_moment_difference_sites2=float(np.max(np.abs(d_second))),
                      max_absolute_ensemble_variance_difference_sites2=float(np.max(np.abs(d_var))))
        if len(secant) == 2:
            first, last = secant
            factor = source_factor / (shared[last] - shared[first])
            mu2 = float((second[last] - second[first]) * factor)
            muvar = float((variance[last] - variance[first]) * factor)
            branch['mobility_300_350_fs_cm2_Vs'] = dict(
                second_moment=mu2, second_moment_minus_spa=mu2-source_stats['second_moment_mobility_cm2_Vs'],
                ensemble_variance=muvar, ensemble_variance_minus_spa=muvar-source_stats['ensemble_variance_mobility_cm2_Vs'],
                second_moment_tn_conversion=mu2 * measured_factor / source_factor,
                ensemble_variance_tn_conversion=muvar * measured_factor / source_factor)
        scores['tn_' + label] = branch
    save_npz(output, **arrays, meta=json.dumps(scores, allow_nan=False))
    return scores


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('measurement', type=Path)
    parser.add_argument('--output', type=Path, help='Default: a sibling .spa.npz score archive.')
    args = parser.parse_args(argv)
    print(json.dumps(score_completed(args.measurement, args.output), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
