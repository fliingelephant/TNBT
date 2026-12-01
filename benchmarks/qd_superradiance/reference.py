"""Signed intensity scores on the domains of the Richter–Cygorek and ACE records."""
from pathlib import Path

import numpy as np

from benchmarks.qd_superradiance.models import dicke_peak, exact_dicke_reference


DATA = Path(__file__).with_name('data')


def load_reference(n, lifetime_ps, phonons, temp_k=4.):
    figure = np.loadtxt(DATA / 'richter_fig4_intensity.tsv', skiprows=1)
    figure = figure[(figure[:, 0] == n) & (figure[:, 1] == phonons)
                    & (lifetime_ps == 500) & (not phonons or temp_k == 4.), 2:]
    inset = np.loadtxt(DATA / 'richter_fig4_peak_ratios.tsv', skiprows=1)
    inset = inset[(inset[:, 0] == n) & (inset[:, 1] == lifetime_ps) & phonons & (temp_k == 4.)]
    ace = np.empty((0, 5))
    if phonons and n in (4, 8) and lifetime_ps == 500 and temp_k == 4.:
        runs = np.loadtxt(DATA / 'ace_reproduction_4K.tsv', skiprows=1)
        ace = runs[runs[:, 0] == n, 1:]
    return dict(figure=figure, ace=ace, inset=inset[:, -1], dicke_peak=dicke_peak(n))


def _errors(delta):
    return dict(max_abs=float(np.abs(delta).max()), rms=float(np.sqrt(np.mean(delta**2))))


def score(times, n_ex, strength, n, lifetime_ps, phonons, reference):
    """Use endpoint differences for interval intensities and the jump operator for point values."""
    times, n_ex, strength = map(np.asarray, (times, n_ex, strength))
    if not all(np.isfinite(x).all() for x in (times, n_ex, strength)):
        raise FloatingPointError('Nonfinite QD occupation or intensity.')
    intensity = strength / n
    peak = int(np.argmax(intensity))
    dt = np.diff(times)
    scores = dict(n_samples=len(times), window_end_ps=float(times[-1]),
                  window_peak_over_Ngamma=float(intensity[peak]),
                  window_peak_time_ps=float(times[peak]))
    if len(dt):
        interval = -np.diff(n_ex) * lifetime_ps / (dt * n)
        # Trapezoid on the numerical jump readouts. This closure includes quadrature error.
        scores['interval_vs_jump_trapezoid'] = _errors(interval - (intensity[:-1] + intensity[1:]) / 2)
    if not phonons:
        exact_n, exact_i = exact_dicke_reference(n, lifetime_ps, times)
        scores['dicke_occupation_per_dot'] = _errors((n_ex - exact_n) / n)
        scores['dicke_intensity_over_Ngamma'] = _errors(intensity - exact_i * lifetime_ps / n)
    figure = reference['figure']
    if len(figure):
        ft, fi = figure.T
        common = (times >= ft[0]) & (times <= ft[-1] + 1e-10)
        if common.any():
            scored_times = np.clip(times[common], ft[0], ft[-1])
            scores['figure_intensity_over_Ngamma'] = dict(
                **_errors(intensity[common] - np.interp(scored_times, ft, fi)),
                n_samples=int(common.sum()), last_ps=float(scored_times[-1]),
                vertices_in_window=int(np.sum((ft >= times[0]) & (ft <= times[-1] + 1e-10))),
            )
    # An early-time pilot only measures a window maximum. Inset ratios require a resolved burst.
    if len(reference['inset']) and 0 < peak < len(times) - 1:
        dicke_max, _ = reference['dicke_peak']
        peak_time_covered = not len(figure) or times[-1] >= figure[np.argmax(figure[:, 1]), 0]
        if peak_time_covered:
            ratio = intensity[peak] / dicke_max
            scores.update(peak_ratio_over_Dicke=float(ratio),
                          inset_ratio_error=float(ratio - reference['inset'][0]))
    ace = reference['ace']
    if len(ace):
        start, end, na, nb, ia = ace.T
        native = np.r_[start[0], end]
        ids = np.rint((times - native[0]) / (native[1] - native[0])).astype(int)
        shared = (ids >= 0) & (ids < len(native))
        shared[shared] &= np.isclose(times[shared], native[ids[shared]], atol=1e-9, rtol=0)
        ids = ids[shared]
        if len(ids):
            scores['ace_occupation_per_dot'] = _errors((n_ex[shared] - np.r_[na[0], nb][ids]) / n)
        if len(ids) > 1:
            widths = np.diff(native[ids])
            # Aggregate the native signed intervals when the simulation saves more sparsely.
            area = np.r_[0., np.cumsum((end - start) * ia)]
            errors = (-np.diff(n_ex[shared]) * lifetime_ps / n - np.diff(area[ids])) / widths
            scores['ace_interval_over_Ngamma'] = dict(**_errors(errors), n_intervals=len(errors),
                                                       last_ps=float(native[ids[-1]]))
    return scores
