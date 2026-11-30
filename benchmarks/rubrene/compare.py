"""Compare two numerical refinements on their common measured time grid."""
import argparse
import json
from pathlib import Path

import numpy as np


def compare(coarse, fine):
    """Use the second run as the numerical reference; allow different chain sizes."""
    a, b = (json.loads(run['meta'].item()) for run in (coarse, fine))
    equilibrium = 'correlation_over_R2_au' in fine
    if equilibrium != ('correlation_over_R2_au' in coarse):
        raise ValueError('Both files must describe the same transport preparation.')
    if equilibrium:
        model_fields = ('case', 'temperature_K', 'hopping_meV', 'deltaV_meV', 'spacing_angstrom')
        if any(a[key] != b[key] for key in model_fields):
            raise ValueError('Equilibrium refinements must have the same physical model.')
        for field in ('local_modes_per_site', 'modes_per_bond'):
            if [m[:2] for m in a[field]] != [m[:2] for m in b[field]]:
                raise ValueError('Oscillator energies and force couplings must match.')
    else:
        if (a['args']['temp'] != b['args']['temp'] or a['hopping_meV'] != b['hopping_meV']
                or a['spacing_angstrom'] != b['spacing_angstrom']
                or any(not np.array_equal(coarse[key], fine[key])
                       for key in ('frequency_cm_inv', 'reorganization_cm_inv'))):
            raise ValueError('Localized refinements must have identical physical inputs.')
    times, ci, fi = np.intersect1d(np.round(coarse['time_fs'], 9), np.round(fine['time_fs'], 9),
                                  assume_unique=True, return_indices=True)
    if len(times) < 2:
        raise ValueError('The runs need two or more common measurement times.')
    result = dict(samples=len(times), last_common_fs=float(times[-1]))
    if equilibrium:
        x, y = coarse['correlation_over_R2_au'][ci], fine['correlation_over_R2_au'][fi]
        scale = abs(fine['source_correlation_over_R2_au'][0]) if 'source_correlation_over_R2_au' in fine else abs(y[0])
        residual = (x - y) / scale
        mu = [float(run['running_mobility_cm2_Vs'][index[-1]]) for run, index in ((coarse, ci), (fine, fi))]
        result.update(max_Re_difference_over_C0=float(np.max(np.abs(residual.real))),
                      max_Im_difference_over_C0=float(np.max(np.abs(residual.imag))),
                      rms_complex_difference_over_C0=float(np.sqrt(np.mean(abs(residual)**2))),
                      coarse_finite_mobility=mu[0], fine_finite_mobility=mu[1],
                      finite_mobility_difference=mu[0] - mu[1])
        return result

    displacement = [np.arange(run['populations'].shape[1]) - meta['initial_site_zero_based']
                    for run, meta in ((coarse, a), (fine, b))]
    minimum = min(x[0] for x in displacement)
    maximum = max(x[-1] for x in displacement)
    difference = np.zeros((len(times), maximum-minimum+1))
    difference[:, displacement[0]-minimum] = coarse['populations'][ci]
    difference[:, displacement[1]-minimum] -= fine['populations'][fi]
    result.update(max_population_half_L1=float(.5*np.max(np.abs(difference).sum(axis=1))),
                  max_second_moment_difference_sites2=float(np.max(np.abs(
                      coarse['second_moment_sites2'][ci] - fine['second_moment_sites2'][fi]))))
    if 300. in times and 350. in times:
        left, right = np.searchsorted(times, [300., 350.])
        for name in ('second_moment_sites2', 'variance_sites2',
                     'normalized_second_moment_sites2', 'normalized_variance_sites2'):
            if name not in coarse or name not in fine:
                continue
            mu = []
            for run, meta, indices in ((coarse, a, ci), (fine, b, fi)):
                values = run[name][indices[[left, right]]]
                mu.append(float((values[1]-values[0]) * meta['site2_per_fs_to_cm2_per_Vs']/50.))
            result[name] = dict(coarse_mobility=mu[0], fine_mobility=mu[1], difference_cm2_Vs=mu[0]-mu[1])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('coarse', type=Path)
    parser.add_argument('fine', type=Path)
    args = parser.parse_args()
    with np.load(args.coarse) as coarse, np.load(args.fine) as fine:
        print(json.dumps(compare(coarse, fine), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
