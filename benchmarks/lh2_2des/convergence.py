"""Compare two finite-pulse predictions on their common Keil acquisition coordinates."""

import argparse
import json
from pathlib import Path

import numpy as np

from .compare_exp import feature_values, fixed_window


def relative_l2(candidate, reference):
    denominator = np.linalg.norm(reference)
    return float(np.linalg.norm(candidate - reference) / denominator) if denominator else None


def compare(reference, trial, *, pulse='taper', origin='absolute', delays=None):
    """Preserve signs and amplitudes using the reference MA positive peak at 20 fs."""
    with np.load(reference) as ref, np.load(trial) as alt:
        a, b = [json.loads(str(f['meta'])) for f in (ref, alt)]
        for field in (
            'temperature_K',
            'draws',
            'disorder_shifts_cm',
            'orientation_seed',
            'resolution_FWHM_cm',
        ):
            if a[field] != b[field]:
                raise ValueError(f'Paired convergence needs matching {field}.')
        if float(ref['rotating_frame_cm']) != float(alt['rotating_frame_cm']):
            raise ValueError('The two simulations have different electronic rotating frames.')
        names = []
        for src in (a, b):
            origins = src['optical_origin_cm']
            name = ('fixed' if 'fixed' in origins else 'calibrated') if origin == 'registered' else 'absolute'
            if name not in origins:
                raise ValueError(f'The stored score does not include the requested {name} origin.')
            names.append(name)
        ar, br = names
        shift = a['optical_origin_cm'][ar]
        if not np.isclose(shift, b['optical_origin_cm'][br], atol=1e-7, rtol=0):
            raise ValueError(
                'The optical origins differ. Apply one fixed reference linear calibration to both materials.'
            )
        labels = [f'{n}_{pulse}' for n in names]
        stats = [meta['metrics'][l] for meta, l in zip((a, b), labels, strict=True)]
        # Convert trial maps back to their raw scale, then divide by the reference MA20 scale.
        scale = stats[1]['MA20_theory'] / stats[0]['MA20_theory']
        pols = set(stats[0]['maps']) & set(stats[1]['maps'])
        temp = a['temperature_K']
        report = dict(
            reference=str(reference),
            trial=str(trial),
            pulse=pulse,
            common_origin_cm=shift,
            temperature_K=temp,
            draws=a['draws'],
            trial_to_reference_MA20_scale=scale,
            material_horizons_fs=[
                meta['coherence_windows_fs'] + [meta['material_last_wait_fs']] for meta in (a, b)
            ],
            common_polarizations=sorted(pols),
            full_MA_AP_CP_coverage=pols == {'MA', 'AP', 'CP'},
            tolerances=dict(
                relative_map_L2=0.02,
                relative_signed_ESA_L2=0.02,
                relative_MA_kinetics_L2=0.03,
                relative_MA_lifetime=0.03,
                absolute_anisotropy=0.02,
                dark_map_rms_over_MA20=1e-12,
            ),
            maps={},
            kinetic_fit_100_to_6000_fs=False,
            kinetic_fit_100_to_2000_fs=False,
        )
        features = {}
        for pol in sorted(pols):
            keys = [f'{l}_{pol}' for l in labels]
            axes = []
            ref_idx, alt_idx = [], []
            for name in ('pump_cm', 'waiting_fs', 'probe_cm'):
                x, y = [f[f'{k}_{name}'] for f, k in zip((ref, alt), keys, strict=True)]
                v, i, j = np.intersect1d(x, y, return_indices=True)
                if name == 'waiting_fs' and delays is not None:
                    keep = np.isin(v, delays)
                    v, i, j = v[keep], i[keep], j[keep]
                if len(v) < (1 if name == 'waiting_fs' else 2):
                    raise ValueError(f'Insufficient common native {name} coordinates for {pol}.')
                axes.append(v)
                ref_idx.append(i)
                alt_idx.append(j)
            w1, t, w3 = axes
            indices = np.ix_(*ref_idx), np.ix_(*alt_idx)
            actual, candidate = [
                f[k + '_prediction'][idx] * factor
                for f, k, idx, factor in zip((ref, alt), keys, indices, (1.0, scale), strict=True)
            ]
            row = dict(
                native_shape=list(actual.shape),
                native_pump_range_cm=[w1[0], w1[-1]],
                native_probe_range_cm=[w3[0], w3[-1]],
                waiting_fs=t.tolist(),
            )
            components = {'total': (actual, candidate)}
            if all(k + '_signed_ESA_prediction' in f for f, k in zip((ref, alt), keys, strict=True)):
                components['signed_ESA'] = [
                    f[k + '_signed_ESA_prediction'][idx] * factor
                    for f, k, idx, factor in zip((ref, alt), keys, indices, (1.0, scale), strict=True)
                ]
            for component, (rmap, tmap) in components.items():
                rms = np.sqrt(np.mean(rmap**2, axis=(0, 2)))
                delta = np.sqrt(np.mean((tmap - rmap) ** 2, axis=(0, 2)))
                bright = rms > 1e-12
                by_delay = delta[bright] / rms[bright]
                metrics = dict(
                    relative_L2=relative_l2(tmap, rmap),
                    max_absolute_MA20=float(abs(tmap - rmap).max()),
                    reference_rms_by_delay_MA20=rms.tolist(),
                    absolute_rms_by_delay_MA20=delta.tolist(),
                    dark_reference_delays_fs=t[~bright].tolist(),
                    relative_L2_by_delay=[
                        float(d / n) if live else None for d, n, live in zip(delta, rms, bright)
                    ],
                    max_delay_relative_L2=float(by_delay.max()) if bright.any() else None,
                    within_2_percent_all_delays=bool(
                        np.all(by_delay <= 0.02) and np.all(delta[~bright] <= 1e-12)
                    ),
                )
                if component == 'total':
                    row.update(metrics)
                else:
                    row[component] = metrics
            if pol == 'MA':
                exact, fit = [fixed_window(w1, w3, arr, temp) for arr in (actual, candidate)]
                early = t <= 500.0
                trace = dict(
                    reference=exact.tolist(),
                    trial=fit.tolist(),
                    relative_L2=relative_l2(fit, exact),
                    max_absolute_MA20=float(np.max(abs(fit - exact))),
                )
                if early.any():
                    trace['early_up_to_500_fs_relative_L2'] = relative_l2(fit[early], exact[early])
                trace['within_3_percent'] = (
                    trace['relative_L2'] <= 0.03 if trace['relative_L2'] is not None else None
                )
                report['MA_lower_crosspeak'] = trace
            else:
                pairs = ref[labels[0] + '_anisotropy_pump_probe_cm']
                measured = ref[keys[0] + '_measurement'][indices[0]]
                features[pol] = (
                    t,
                    *(feature_values(w1, w3, arr, pairs) for arr in (actual, candidate, measured)),
                )
            report['maps'][pol] = row
        if (
            delays is not None
            and not np.isin(
                delays, np.unique(np.concatenate([r['waiting_fs'] for r in report['maps'].values()]))
            ).all()
        ):
            raise ValueError('A requested delay has no common acquisition in the selected runs.')
        fit_times = ref[labels[0] + '_MA_waiting_fs']
        for horizon, comp_key, tau_key, flag_key, pair_key, rel_key, pass_key in (
            (6000, 'complete_100_to_6000_fs_MA_series', 'prediction_crosspeak_tau_ps',
             'kinetic_fit_100_to_6000_fs', 'MA_tau_ps_reference_trial',
             'MA_tau_relative_change', 'MA_tau_within_3_percent'),
            (2000, 'complete_100_to_2000_fs_MA_series', 'prediction_crosspeak_tau_2000fs_ps',
             'kinetic_fit_100_to_2000_fs', 'MA_tau_2000fs_ps_reference_trial',
             'MA_tau_2000fs_relative_change', 'MA_tau_2000fs_within_3_percent'),
        ):
            sub_t = fit_times[(fit_times >= 100) & (fit_times <= horizon)]
            if (
                all(s.get(comp_key) for s in stats)
                and np.isin(sub_t, report['maps']['MA']['waiting_fs']).all()
            ):
                tau = [s[tau_key] for s in stats]
                report[flag_key] = True
                report[pair_key] = tau
                report[rel_key] = abs(tau[1] / tau[0] - 1)
                report[pass_key] = report[rel_key] <= 0.03
        if 'AP' in features:
            t, i, j = np.intersect1d(features['AP'][0], features['CP'][0], return_indices=True)
            gain = 1.0
            threshold = ref[f'{labels[0]}_gain_{gain:.6f}_denominator_noise_3rms']
            den, num = [], []
            for ap, cp in zip(features['AP'][1:], features['CP'][1:], strict=True):
                den.append(ap[i] + 2 * cp[j])
                num.append(ap[i] - cp[j])
            valid = np.all(abs(np.asarray(den)) > threshold, axis=0)
            r = dict(
                waiting_fs=t.tolist(),
                pump_probe_cm=pairs.tolist(),
                valid_points=int(valid.sum()),
                total_points=valid.size,
                within_002=None,
                max_absolute_change=None,
                denominator_noise_3rms_over_MA20=threshold.tolist(),
                valid_points_by_feature=valid.sum(axis=0).tolist(),
                masked_points_by_signal={
                    label: int((abs(d) <= threshold).sum())
                    for label, d in zip(('reference', 'trial', 'measured'), den)
                },
            )
            if valid.any():
                delta = abs(num[0][valid] / den[0][valid] - num[1][valid] / den[1][valid])
                r.update(
                    max_absolute_change=float(delta.max()),
                    rms_change=float(np.sqrt(np.mean(delta**2))),
                    within_002=bool(delta.max() <= 0.02),
                )
            report['AP_CP_anisotropy'] = r
        signal = report['MA_lower_crosspeak']
        gates = [r['within_2_percent_all_delays'] for r in report['maps'].values()] + [
            signal['within_3_percent']
        ]
        gates.extend(
            r['signed_ESA']['within_2_percent_all_delays']
            for r in report['maps'].values()
            if 'signed_ESA' in r
        )
        if report['kinetic_fit_100_to_6000_fs']:
            gates.append(report['MA_tau_within_3_percent'])
        if report['kinetic_fit_100_to_2000_fs']:
            gates.append(report['MA_tau_2000fs_within_3_percent'])
        if 'AP_CP_anisotropy' in report:
            gates.append(report['AP_CP_anisotropy']['within_002'])
        report['all_evaluated_gates_within_tolerance'] = (
            False if False in gates else None if None in gates else True
        )
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True, help='Scored reference calculation.')
    parser.add_argument('--trial', type=Path, required=True, help='Scored trial calculation.')
    parser.add_argument('--pulse', choices=('taper', 'hard', 'impulsive'), default='taper')
    parser.add_argument('--origin', choices=('absolute', 'registered'), default='absolute')
    parser.add_argument('--delays', help='Optional comma-separated subset of native probe delays in fs.')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = compare(
        args.reference,
        args.trial,
        pulse=args.pulse,
        origin=args.origin,
        delays=None if args.delays is None else np.fromstring(args.delays, sep=','),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, allow_nan=False))


if __name__ == '__main__':
    main()
