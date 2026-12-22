"""Plot LH2 293 K absorptive 2DES maps and linear absorption (Fig. 4).

Reads the 48-configuration (108-trajectory) TNBT ensemble from the unpacked Zenodo archive
(``lh2_2des/lh2_293K_2des_tnbt_ensemble.npz``, ``lh2_2des/linear/lh2-lin-d*.npz``, and
``lh2_2des/fig_lh2_2des.json``) via ``--data-dir``.

Linear absorption panels (c)--(e) overlay the CC-BY 4.0 Keil et al. (2026) spectrometer
spectrum bundled in ``benchmarks/lh2_2des/data/keil_absorption_293K_spectrometer.csv``.
For the experimental 2DES top row (panel a), pass ``--exp-npz`` containing ``exp_maps_4``
derived from the raw Keil et al. deposit (Zenodo 17670923); when omitted, the script plots
the TNBT 2DES maps together with panels (c)--(e).
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MultipleLocator
import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from benchmarks.lh2_2des.instrument import linear_origin, linear_spectrum, measured_linear

INK = '#1f2328'
AXIS = '#2b2f36'
TNBT_RED = '#b81424'
QUIET = '#374151'

STYLE = {
    'font.family': 'sans-serif',
    'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'],
    'mathtext.fontset': 'stixsans',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'font.size': 7.6,
    'axes.linewidth': 0.65,
    'axes.edgecolor': AXIS,
    'axes.labelcolor': INK,
    'text.color': INK,
    'axes.labelsize': 7.8,
    'xtick.color': AXIS,
    'ytick.color': AXIS,
    'xtick.labelsize': 6.9,
    'ytick.labelsize': 6.9,
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
    'xtick.major.size': 2.5,
    'ytick.major.size': 2.5,
    'xtick.direction': 'out',
    'ytick.direction': 'out',
    'legend.fontsize': 6.8,
}


def resolve_lh2_dir(data_dir: Path | None) -> Path:
    candidates = []
    if data_dir is not None:
        candidates.extend([data_dir, data_dir / 'lh2_2des'])
    candidates.append(REPO / 'output' / 'tnbt_paper_data' / 'lh2_2des')
    for cand in candidates:
        if (cand / 'lh2_293K_2des_tnbt_ensemble.npz').is_file():
            return cand
    searched = ', '.join(str(c) for c in candidates)
    raise FileNotFoundError(
        f'Could not find lh2_293K_2des_tnbt_ensemble.npz in [{searched}]. '
        'Pass --data-dir pointing to the unpacked Zenodo archive (or its lh2_2des/ subdirectory).'
    )


def compute_linear_spectra(lh2_dir: Path):
    lin_dir = lh2_dir / 'linear'
    groups = [[] for _ in range(4)]
    times = frame = None
    for i in range(48):
        with np.load(lin_dir / f'lh2-lin-d{i}.npz') as data:
            meta = json.loads(str(data['meta']))
            groups[meta['antithetic_block']].append(data['corr'])
            times, frame = data['times'], float(data['w_ref'])
    means = np.mean(groups, axis=1)
    origin = linear_origin(times, means.mean(axis=0), frame, 293)
    source, native, measurement = measured_linear(293)
    baseline = measurement[native < 10000].mean()
    qy = (native >= 11000) & (native <= 13000)
    freq = native[qy]
    experiment = measurement[qy] - baseline
    pixel = np.gradient(native)[qy]
    red = freq <= 12050
    shifts = {b: origin[f'measured_{b}_cm'] - origin[f'predicted_{b}_cm'] for b in ('B850', 'B800')}
    signals = {}
    metrics = {
        'source': source,
        'baseline': float(baseline),
        'shift_cm-1': {k: float(v) for k, v in shifts.items()},
        'gap_cm-1': {'TNBT': float(origin['predicted_gap_cm']), 'experiment': float(origin['measured_gap_cm'])},
        'gap_error_cm-1': float(origin['predicted_gap_cm'] - origin['measured_gap_cm']),
        'pearson_r': {},
        'sampled_half_height_span_cm-1': {},
    }
    for band, region in [('B850', red), ('B800', ~red)]:
        blocks = np.array([linear_spectrum(times, g, frame + shifts[band], freq, pixel, 0.0) for g in means])
        intensity = blocks.mean(axis=0)
        norm = intensity[region].max()
        prediction = intensity / norm
        sem = blocks.std(axis=0, ddof=1) / (np.sqrt(len(blocks)) * norm)
        measured = experiment / experiment[region].max()
        signals[band] = (measured, prediction, sem)
        metrics['sampled_half_height_span_cm-1'][band] = {
            label: float(np.ptp(freq[region & (values >= 0.5)]))
            for label, values in [('TNBT', prediction), ('experiment', measured)]
        }
        if band == 'B850':
            metrics['B800_over_B850_peak_height'] = {
                'TNBT': float(prediction[~red].max()),
                'experiment': float(measured[~red].max()),
            }
    return freq, red, signals, metrics


@mpl.rc_context(STYLE)
def plot_lh2_2des(data_dir: Path | None = None, exp_npz: Path | None = None,
                  out_dir: Path = REPO / 'output' / 'figures'):
    lh2_dir = resolve_lh2_dir(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with np.load(lh2_dir / 'lh2_293K_2des_tnbt_ensemble.npz') as z:
        w1 = z['w1'] / 1000.0
        w3 = z['w3'] / 1000.0
        delays = [int(d) for d in z['delays_map']]
        tnbt_maps = np.asarray(z['eq48_maps_4'], dtype=float)

    exp_maps = None
    if exp_npz is not None and exp_npz.is_file():
        with np.load(exp_npz) as ze:
            if 'exp_maps_4' in ze:
                exp_maps = np.asarray(ze['exp_maps_4'], dtype=float)

    freq, red, signals, metrics = compute_linear_spectra(lh2_dir)

    W1, W3 = np.meshgrid(w1, w3, indexing='ij')
    c_levels = np.linspace(-0.95, 0.95, 39)
    line_levels = [-0.6, -0.4, -0.2, 0.2, 0.4, 0.6, 0.8]

    rows = []
    if exp_maps is not None:
        rows.append(('(a)', 'Experiment', exp_maps))
    rows.append(('(b)', 'Numerics', tnbt_maps))

    nrows_map = len(rows)
    fig_h = 3.60 if nrows_map == 2 else 3.25
    fig = plt.figure(figsize=(10.2, fig_h))
    gs_maps = GridSpec(
        nrows_map, 4, figure=fig,
        left=0.075, right=0.640, top=0.905 if nrows_map == 2 else 0.78,
        bottom=0.145 if nrows_map == 2 else 0.24,
        wspace=0.085, hspace=0.11,
    )
    gs_lin = GridSpec(
        3, 1, figure=fig,
        left=0.775, right=0.985, top=0.905, bottom=0.145,
        hspace=0.68 if nrows_map == 2 else 0.78,
    )

    im_last = None
    for ri, (tag, row_name, maps) in enumerate(rows):
        for ci, tgt in enumerate(delays):
            ax = fig.add_subplot(gs_maps[ri, ci])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_linewidth(0.58)
                sp.set_color('#333333')
            im_last = ax.contourf(W1, W3, maps[ci], levels=c_levels, cmap='RdBu_r', extend='both')
            ax.contour(W1, W3, maps[ci], levels=line_levels, colors='#1f1f1f', linewidths=0.32, alpha=0.45)
            ax.plot([11.2, 12.8], [11.2, 12.8], ls='--', color='#333333', lw=0.5, alpha=0.7)
            ax.set_xlim(11.25, 12.75)
            ax.set_ylim(11.25, 12.75)
            ax.set_aspect('equal')
            ax.xaxis.set_major_locator(MultipleLocator(0.4))
            ax.yaxis.set_major_locator(MultipleLocator(0.4))
            ax.set_xticks([11.4, 11.8, 12.2, 12.6])
            ax.set_yticks([11.4, 11.8, 12.2, 12.6])

            if ri == 0:
                ax.set_title(f'$T_2 = {tgt}$ fs' if ci == 0 else f'{tgt} fs', pad=5.0, fontsize=8.0)
            if ri < nrows_map - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(r'$\tilde{\nu}_1$ ($10^3$ cm$^{-1}$)', labelpad=3.0)

            if ci == 0:
                ax.set_ylabel(r'$\tilde{\nu}_3$ ($10^3$ cm$^{-1}$)', labelpad=3.0)
                ax.text(-0.46, 0.50, row_name, transform=ax.transAxes, rotation=90,
                        va='center', ha='center', fontsize=8.2, color=INK)
                ax.text(-0.50, 1.07, tag, transform=ax.transAxes,
                        va='bottom', ha='left', fontsize=8.8, color=INK)
            else:
                ax.set_yticklabels([])

    cax = fig.add_axes([0.652, 0.145 if nrows_map == 2 else 0.24, 0.012, 0.755 if nrows_map == 2 else 0.54])
    cb = fig.colorbar(im_last, cax=cax, ticks=[-0.8, -0.4, 0.0, 0.4, 0.8])
    cb.outline.set_linewidth(0.55)
    cb.ax.tick_params(labelsize=6.8, width=0.55, length=2.2)
    cb.set_label('2DES signal (norm.)', fontsize=7.8, labelpad=4.0)

    panels = [
        ('(c) Both bands', 'B850', np.ones_like(red), 11.00, 13.00, 1.26, [11.0, 11.5, 12.0, 12.5, 13.0], 'both'),
        ('(d) B850 aligned', 'B850', red, 11.05, 12.05, 1.13, [11.2, 11.4, 11.6, 11.8, 12.0], 'B850'),
        ('(e) B800 aligned', 'B800', ~red, 12.10, 13.00, 1.13, [12.2, 12.4, 12.6, 12.8, 13.0], 'B800'),
    ]
    for row, (title, band, select, lo, hi, ymax, ticks, key) in enumerate(panels):
        ax = fig.add_subplot(gs_lin[row, 0])
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        x = freq[select] / 1000.0
        measured, pred, sem = [v[select] for v in signals[band]]
        corr = float(np.corrcoef(measured, pred)[0, 1])
        metrics['pearson_r'][key] = corr
        ax.fill_between(x, 0.0, measured, color='#cbd5e1', alpha=0.35, lw=0)
        if row > 0:
            ax.fill_between(x, pred - 2.0 * sem, pred + 2.0 * sem, color=TNBT_RED, alpha=0.19, lw=0)
        ax.plot(x, measured, color=INK, lw=1.25, label='Experiment')
        ax.plot(x, pred, color=TNBT_RED, lw=1.25, ls='--', dashes=(4.6, 2.05), label='TNBT')
        ax.set_xlim(lo, hi)
        ax.set_ylim(-0.02, ymax)
        ax.set_xticks(ticks)
        ax.set_yticks([0.0, 0.5, 1.0])
        ax.set_title(title, loc='left', fontsize=8.4, pad=4.0, color=INK)
        if row == 0:
            ax.legend(loc='upper right', bbox_to_anchor=(1.02, 1.40), ncol=2, frameon=False,
                      handlelength=1.4, columnspacing=0.8, handletextpad=0.35, fontsize=7.0)
        else:
            ax.text(1.0, 1.06, rf'$r = {corr:.3f}$', transform=ax.transAxes,
                    ha='right', va='bottom', fontsize=7.2, color=QUIET)
        if row == 2:
            ax.set_xlabel(r'Wavenumber ($10^3$ cm$^{-1}$)', labelpad=3.0)

    fig.text(0.732, 0.525, 'Normalized absorption', rotation=90, va='center', ha='center', fontsize=8.0, color=INK)

    fig.savefig(out_dir / 'fig_lh2_2des.pdf', metadata={'CreationDate': None})
    fig.savefig(out_dir / 'fig_lh2_2des.png', dpi=300)
    plt.close(fig)
    (out_dir / 'fig_lh2_2des.json').write_text(json.dumps(metrics, indent=2) + '\n')
    print(f'[plot_lh2_2des] Saved {out_dir / "fig_lh2_2des.pdf"}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=None,
                   help='Path to unpacked Zenodo tnbt_paper_data/ or its lh2_2des/ subdirectory.')
    p.add_argument('--exp-npz', type=Path, default=None,
                   help='Optional NPZ containing Keil et al. (Zenodo 17670923) exp_maps_4 for panel (a).')
    p.add_argument('--out-dir', type=Path, default=REPO / 'output' / 'figures')
    args = p.parse_args()
    plot_lh2_2des(args.data_dir, args.exp_npz, args.out_dir)


if __name__ == '__main__':
    main()
