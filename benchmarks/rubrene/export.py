"""Export finished benchmark records and curve points for the transport report."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.constants import Boltzmann, elementary_charge, hbar, physical_constants
from scipy.integrate import cumulative_trapezoid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs='+')
    parser.add_argument('--directory', type=Path, required=True)
    args = parser.parse_args()
    records, equilibrium, localized, comparisons, profiles, exact = {}, [], [], [], [], []
    for path in sorted(args.runs):
        with np.load(path) as run:
            name = path.stem
            meta = json.loads(run['meta'].item())
            if name in records or not meta.get('complete', True):
                raise ValueError(f'Expected a unique finished run for {name}.')
            records[name] = meta
            if 'correlation_over_R2_au' in run:
                curve = run['correlation_over_R2_au']
                au_time = physical_constants['atomic unit of time'][0]
                factor = (1e-8 * meta['spacing_angstrom'])**2 * elementary_charge / (
                    au_time * Boltzmann * meta['temperature_K'])
                positive, negative = (factor * cumulative_trapezoid(part, run['time_au'], initial=0.)
                                      for part in (np.maximum(curve.real, 0), np.minimum(curve.real, 0)))
                equilibrium.extend(zip([name]*len(curve), run['time_au'], run['time_fs'], curve.real,
                                       curve.imag, run['running_mobility_cm2_Vs'], positive, negative, strict=True))
            elif 'populations' in run:
                times = run['time_fs']
                p = run['populations']
                sites = np.arange(p.shape[1])
                distance2 = (sites-meta['initial_site_zero_based'])**2
                outer = (sites < 10) | (sites >= len(sites)-10)
                negative = np.maximum(-p, 0.)
                normalized = (run['normalized_second_moment_sites2'] if 'normalized_second_moment_sites2' in run
                              else ['']*len(times))
                # Exponential position bound for the localized initial electron with onsite phonons.
                radii = np.arange(1, 1 + int(np.sqrt(distance2.max())))
                speed = 2 * abs(meta['hopping_meV']) * elementary_charge * 1e-18 / hbar
                tail = []
                for t, row in zip(times, p, strict=True):
                    vt = speed * t
                    r = radii[radii > vt]
                    if vt == 0:
                        bound = np.zeros_like(r, dtype=float)
                    else:
                        bound = 2 * np.exp(2 * (np.sqrt(r**2 - vt**2) - r * np.arccosh(r / vt)))
                    eligible = np.flatnonzero(bound <= 1e-9)
                    if not len(eligible):
                        tail.append(('',) * 5)
                        continue
                    i = eligible[0]
                    mask = distance2 >= r[i]**2
                    tail.append((r[i], bound[i], np.maximum(row[mask], 0).sum(),
                                 -np.minimum(row[mask], 0).sum(), row[mask] @ distance2[mask]))
                localized.extend(zip([name]*len(times), times, run['mean_position_sites'], run['second_moment_sites2'],
                                     run['variance_sites2'], run['edge_probability'], p.sum(axis=1), normalized,
                                     negative.sum(axis=1), negative @ distance2,
                                     abs(p[:, outer]) @ distance2[outer], *zip(*tail, strict=True), strict=True))
            elif 'tnbt_correlation_meV2' in run:
                for channel in ('total', 'ee', 'ep', 'pe', 'pp'):
                    key = 'correlation_meV2' if channel == 'total' else f'C_{channel}_meV2'
                    oracle, tnbt = run['exact_' + key], run['tnbt_' + key]
                    for t, predicted, observed in zip(run['time_fs'], oracle, tnbt, strict=True):
                        exact.append([name, channel, t, predicted.real, predicted.imag, observed.real, observed.imag])
            elif 'tn_raw_half_L1' in run:
                times = run['time_fs']
                experiment = Path(meta['tn_measurement']).stem
                comparisons.extend(zip([experiment]*len(times), times,
                                       run['tn_raw_half_L1'], run['tn_normalized_half_L1'],
                                       run['tn_raw_second_moment_sites2'], run['tn_normalized_second_moment_sites2'],
                                       run['spa_ensemble_second_moment_sites2'],
                                       run['spa_ensemble_second_moment_sem_sites2'], strict=True))
                sites = run['site_index']
                for t, raw, normalized, mean, sem in zip(run['profile_time_fs'], run['tn_raw_population_profiles'],
                        run['tn_normalized_population_profiles'], run['spa_mean_population_profiles'],
                        run['spa_population_sem_profiles'], strict=True):
                    profiles.extend(zip([experiment]*len(sites), [t]*len(sites), sites, raw, normalized, mean, sem,
                                        strict=True))
            else:
                raise ValueError(f'Unrecognized numerical benchmark output in {path}.')
    args.directory.mkdir(parents=True, exist_ok=True)
    (args.directory/'runs.json').write_text(json.dumps(records, allow_nan=False, indent=2, sort_keys=True)+'\n')
    tables = (
        ('equilibrium.csv', ('run', 'time_au', 'time_fs', 'Re_C_over_a2_au', 'Im_C_over_a2_au',
                             'finite_mobility_cm2_Vs', 'positive_area_cm2_Vs', 'negative_area_cm2_Vs'), equilibrium),
        ('localized.csv', ('run', 'time_fs', 'mean_sites', 'second_moment_sites2', 'centered_variance_sites2',
                           'edge_probability', 'raw_probability_sum', 'normalized_second_moment_sites2',
                           'negative_population_mass', 'abs_negative_second_moment_sites2',
                           'abs_outer_ten_second_moment_sites2', 'tail_radius_sites', 'physical_tail_probability_bound',
                           'positive_tail_mass', 'absolute_negative_tail_mass', 'signed_tail_second_moment_sites2'), localized),
        ('exact.csv', ('run', 'current_pair', 'time_fs', 'Re_exact_meV2', 'Im_exact_meV2',
                       'Re_tnbt_meV2', 'Im_tnbt_meV2'), exact),
        ('spa_comparisons.csv', ('run', 'time_fs', 'raw_population_half_L1', 'normalized_population_half_L1',
                                 'tn_raw_M2_sites2', 'tn_normalized_M2_sites2', 'spa_M2_sites2',
                                 'spa_M2_sem_sites2'), comparisons),
        ('population_profiles.csv', ('run', 'time_fs', 'site', 'tn_raw_population', 'tn_normalized_population',
                                     'spa_mean_population', 'spa_population_sem'), profiles),
    )
    for filename, fields, rows in tables:
        with (args.directory/filename).open('w', newline='') as stream:
            writer = csv.writer(stream, lineterminator='\n')
            writer.writerow(fields)
            writer.writerows(rows)


if __name__ == '__main__':
    main()
