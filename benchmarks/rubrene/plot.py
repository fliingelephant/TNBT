"""Plot absolute Rubrene current correlations, Kubo integrals and localized spreading."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def equilibrium(mixed, peierls, output):
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.25), layout='constrained')
    models = ((mixed, 'Mixed', '#155681'), (peierls, 'Peierls', '#ad4c24'))
    for run, label, color in models:
        meta = json.loads(run['meta'].item())
        if meta['case'] != 'li2021-' + label.lower() or meta['deltaV_meV'] != 40 or 'source_time_au' not in run:
            raise ValueError('Use the matched Li 2021 mixed and pure Peierls runs at 40 meV.')
        t, native = run['time_au'], run['source_time_au']
        c, source = run['correlation_over_R2_au'], run['source_correlation_over_R2_au']
        visible = t <= native[-1] + 1e-9
        for ax, part in zip(axes[:2], ('real', 'imag')):
            ax.plot(t[visible], 1e5 * getattr(c[visible], part), color=color, lw=1.6)
            ax.plot(native, 1e5 * getattr(source, part), 'o', mfc='white', mec=color, mew=.8, ms=3)
        axes[2].plot(t, run['running_mobility_cm2_Vs'], color=color, lw=1.6, label=label)
        axes[2].plot(native, run['source_partial_mobility_cm2_Vs'], 'o', mfc='white', mec=color, mew=.8, ms=3)
        axes[2].axhline(meta['scores']['figure1_cm2_Vs'], color=color, ls=':', lw=1.1)
    for i, (ax, title) in enumerate(zip(axes, ('Real current correlation', 'Imaginary current correlation',
                                                'Running Kubo mobility'))):
        ax.set_title(title, loc='left')
        ax.set_xlabel('Time (atomic units)')
        if i < 2:
            ax.set_xlim(0, 2000)
            ax.set_ylabel(r'$10^5 C/a^2$ (atomic units)')
            ax.axhline(0, color='.65', lw=.6, zorder=-1)
        else:
            ax.set_xlim(left=0)
            ax.set_ylabel(r'cm$^2$ V$^{-1}$ s$^{-1}$')
    axes[0].legend(handles=[Line2D([], [], color=c, label=label) for _, label, c in models],
                   frameon=False, fontsize=8)
    axes[1].legend(handles=[Line2D([], [], color='.25', label='TNBT'),
                            Line2D([], [], marker='o', color='.25', mfc='white', ls='', label='Li Fig. 2d')],
                   frameon=False, fontsize=8)
    axes[2].legend(handles=[Line2D([], [], color='.25', ls=':', label='Li Fig. 1 mobility')],
                   frameon=False, fontsize=8)
    fig.savefig(output, bbox_inches='tight')
    plt.close(fig)


def localized(runs, output):
    fig, (msd, profile, mu) = plt.subplots(1, 3, figsize=(10.7, 3.4), layout='constrained')
    data = Path(__file__).with_name('data')
    moments = np.genfromtxt(data/'huang2026_spa_moments.csv', names=True, delimiter=',')
    stats = np.genfromtxt(data/'huang2026_spa_mobility_statistics.csv', names=True, delimiter=',')
    markers, profiles = [], {}
    for run in runs:
        meta = json.loads(run['meta'].item())
        if (not meta['complete'] or meta['args']['sites'] != 200 or meta['initial_site_zero_based'] != 99
                or '300-350' not in meta['scores']['window_mobility_cm2_per_Vs']):
            raise ValueError('Use completed matched 200-site runs covering 300–350 fs.')
        temperature = meta['args']['temp']
        source = moments[moments['temperature_K'] == temperature]
        if not len(source) or temperature in profiles:
            raise ValueError('Use one measured run per source temperature.')
        t = run['time_fs']
        line, = msd.plot(t, run['second_moment_sites2'], lw=1.4, label=f'{temperature:g} K')
        mean, sem = source['ensemble_second_moment_sites2'], source['ensemble_second_moment_sem_sites2']
        msd.fill_between(source['time_fs'], mean-sem, mean+sem, color=line.get_color(), alpha=.12)
        msd.plot(source['time_fs'][::25], mean[::25], 'o', mfc='white', mec=line.get_color(), ms=2.8, mew=.7)
        profiles[temperature] = run['populations'][np.flatnonzero(np.isclose(t, 350.))[0]]
        value = meta['scores']['window_mobility_cm2_per_Vs']['300-350']['mu_second_moment']
        markers.append((temperature, value))
    msd.axvspan(300, 350, color='.9', zorder=-1)
    msd.set(xlabel='Time (fs)', ylabel=r'Second moment (sites$^2$)', title='Ensemble spreading')
    temperature_lines, _ = msd.get_legend_handles_labels()
    handles = [*temperature_lines, Line2D([], [], marker='o', ms=3, color='.3', mfc='white', ls='',
                                          label='SPA, mean ± SEM')]
    msd.legend(handles=handles, frameon=False, fontsize=8, ncol=2 if len(runs) > 1 else 1)

    temperature = 300 if 300 in profiles else min(profiles)
    with np.load(data/'huang2026_spa_populations.npz') as source:
        k, = np.flatnonzero(source['temperature_K'] == temperature)
        i, = np.flatnonzero(source['time_fs'] == 350.)
        sites = source['site_index'] - source['initial_site'].item()
        avg = source['mean_population'][k, i]
        se = source['population_sem'][k, i]
    profile.plot(sites, profiles[temperature], color='#155681', lw=1.5, label='TNBT')
    profile.fill_between(sites, np.maximum(0., avg-se), avg+se, color='#ad4c24', alpha=.18)
    profile.plot(sites, avg, color='#ad4c24', lw=1, ls='--', label='SPA, mean ± SEM')
    profile.axhline(0, color='.6', lw=.6)
    profile.set(xlabel='Displacement (sites)', ylabel='Site probability', title=f'{temperature:g} K, 350 fs')
    profile.legend(frameon=False, fontsize=8)

    points = np.array(sorted(markers))
    mu.plot(*points.T, 'o-', color='#155681', ms=4, label='TNBT second moment')
    mu.errorbar(stats['temperature_K'], stats['second_moment_mobility_cm2_Vs'],
                yerr=stats['second_moment_se_cm2_Vs'], color='#ad4c24', fmt='s--', mfc='white', ms=4,
                capsize=3, lw=1.1, label='SPA second moment')
    mu.plot(stats['temperature_K'], stats['published_mobility_cm2_Vs'], 'x', color='.25', ms=4,
            label='SPA published estimator')
    mu.set(xlabel='Temperature (K)', ylabel=r'cm$^2$ V$^{-1}$ s$^{-1}$', title='300–350 fs mobility')
    mu.legend(frameon=False, fontsize=7)
    fig.savefig(output, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='experiment', required=True)
    eq = commands.add_parser('equilibrium')
    eq.add_argument('mixed', type=Path)
    eq.add_argument('peierls', type=Path)
    spread = commands.add_parser('localized')
    spread.add_argument('runs', type=Path, nargs='+')
    for command in (eq, spread):
        command.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.titlesize': 10, 'pdf.fonttype': 42})
    if args.experiment == 'equilibrium':
        with np.load(args.mixed) as mixed, np.load(args.peierls) as peierls:
            equilibrium(mixed, peierls, args.output)
    else:
        with ExitStack() as stack:
            localized([stack.enter_context(np.load(p)) for p in args.runs], args.output)


if __name__ == '__main__':
    main()
