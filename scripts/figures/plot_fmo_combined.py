"""Plot FMO-7 (77 K, 1 ps) Pareto frontier and site populations (Fig. 2).

Reads Zenodo ``fmo7/`` outputs (``pareto_1000fs.json`` and ``dt8_o2_h256_d53_B12_r6.npz``)
via ``--data-dir`` (accepts either the ``fmo7/`` directory or the unpacked ``tnbt_paper_data/``
root). Optionally overlays the Lorenzoni et al. (Zenodo 16894519, CC-BY 4.0) DAMPF reference
trajectory from ``benchmarks/fmo7/reference_data/dampf_site_density_77K.npz`` when available.
"""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

REPO = Path(__file__).resolve().parents[2]
DEFAULT_DAMPF_REF = REPO / 'benchmarks' / 'fmo7' / 'reference_data' / 'dampf_site_density_77K.npz'


def resolve_fmo_dir(data_dir: Path | None) -> Path:
    candidates = []
    if data_dir is not None:
        candidates.extend([data_dir, data_dir / 'fmo7'])
    candidates.extend([
        REPO / 'output' / 'fig2-preview' / 'data',
        REPO / 'output' / 'tnbt_paper_data' / 'fmo7',
    ])
    for cand in candidates:
        if (cand / 'pareto_1000fs.json').is_file():
            return cand
    searched = ', '.join(str(c) for c in candidates)
    raise FileNotFoundError(
        f'Could not find pareto_1000fs.json in [{searched}]. '
        'Pass --data-dir pointing to the unpacked Zenodo archive (or its fmo7/ subdirectory).'
    )


def load_dampf_populations(ref_path: Path | None):
    if ref_path is None or not ref_path.is_file():
        return None
    if ref_path.suffix == '.csv':
        arr = np.loadtxt(ref_path, delimiter=',', skiprows=1)
        return arr[:, 0], arr[:, 1:8]
    with np.load(ref_path) as z:
        t = np.asarray(z['time_fs_half'], dtype=float)
        rho = np.asarray(z['rhotel_BD_35_dt_0.5_NB_10'])
    pops = np.diagonal(rho, axis1=-2, axis2=-1).real
    # Normalize t=0 archive trace convention to match positive-time site populations.
    tr0 = float(np.trace(rho[0]).real)
    if abs(tr0 - 1.0) > 1e-3:
        pops = pops.copy()
        pops[0] /= tr0
    return t, pops


def plot_fmo(data_dir: Path | None = None, dampf_ref: Path | None = DEFAULT_DAMPF_REF,
             out_dir: Path = REPO / 'output' / 'figures'):
    fmo_dir = resolve_fmo_dir(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = json.loads((fmo_dir / 'pareto_1000fs.json').read_text())
    guide = 'o2_h256_d53_B12'
    cct = {
        (p['variant'], int(p['dt']), p['rank']): p
        for p in raw
        if p['family'] == 'cctempo' and p['tier'] in ('tnbt', 'svd')
        and p['variant'] in ('base', guide) and p['rank'] in (4, 6, 8, 10, 12, 14, 16, 20, 24)
    }
    ace = [p for p in raw if p['family'] == 'ace']
    dampf = [p for p in raw if p['family'] == 'dampf' and p['tot_tf'] > 0]
    comb = [p for p in raw if p['family'] == 'comb' and p['variant'] == 'bargmann_sym']

    baseline = min((p for p in ace if p['err_bd35'] <= .016), key=lambda p: p['tot_tf'])
    best = min((p for p in cct.values() if p['variant'] == guide and p['err_bd35'] <= .016),
               key=lambda p: p['tot_tf'])
    mid = min((p for p in cct.values() if p['tier'] == 'svd' and p['err_bd35'] <= .016),
              key=lambda p: p['tot_tf'])
    svd, tnbt = cct['base', 8, 16], cct[guide, 8, 6]
    summary = {
        'cost_ratios': {
            'end_to_end': baseline['tot_tf'] / best['tot_tf'],
            'single_excitation_sector': baseline['tot_tf'] / mid['tot_tf'],
            'tnbt_at_1p6pct': mid['tot_tf'] / best['tot_tf'],
            'svd_to_tnbt_at_8fs_paper_points': svd['tot_tf'] / tnbt['tot_tf'],
        },
        'runs': [
            {key: row[key] for key in ['family', 'variant', 'tier', 'dt', 'rank', 'tot_tf', 'off_tf', 'err_bd35']}
            for row in (baseline, mid, best, svd, tnbt)
        ],
    }

    ink, axis, red, green = '#1f2328', '#2b2f36', '#b81424', '#4c8577'
    style = {
        'font.family': 'sans-serif',
        'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'],
        'mathtext.fontset': 'stixsans', 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'axes.linewidth': 0.8, 'axes.edgecolor': axis, 'text.color': ink, 'axes.labelcolor': ink,
        'axes.labelsize': 10, 'xtick.color': axis, 'ytick.color': axis,
        'xtick.labelsize': 8.7, 'ytick.labelsize': 8.7, 'xtick.major.width': .75, 'ytick.major.width': .75,
        'xtick.major.pad': 3.4, 'ytick.major.pad': 3.4, 'xtick.top': True, 'ytick.right': True,
        'xtick.direction': 'in', 'ytick.direction': 'in', 'legend.fontsize': 7.1,
    }
    with mpl.rc_context(style):
        fig, (ax, pop) = plt.subplots(1, 2, figsize=(10.4, 4.35), dpi=72)
        fig.subplots_adjust(left=.075, right=.985, top=.935, bottom=.145, wspace=.22)
        for panel, letter in zip((ax, pop), 'ab'):
            panel.grid(True, color='#cbd5e1', alpha=.35, linewidth=.55)
            panel.text(.03, .96, f'({letter})', transform=panel.transAxes, va='top', fontsize=10.5)
        ax.set(xscale='log', yscale='log', xlim=(.006, 42000), ylim=(.001, 1),
               xlabel='Total compute cost (TFLOPs)',
               ylabel=r'Max error vs DAMPF ($\max_t\,\Vert\rho-\rho_{\mathrm{ref}}\Vert_\infty$)')
        ax.axhspan(.001, .005, color='#e6eaef', alpha=.58, zorder=0)
        ax.axhline(.005, color='#9aa4b2', ls='--', lw=.8, alpha=.85)
        ax.axhline(.01, color='#8b949e', ls=':', lw=.85, alpha=.8)
        ax.text(2150, .00238, 'Reference\nuncertainty\n(~0.5%)', ha='center', va='center', color='#4b5563', fontsize=7.4)

        series = [
            ('DAMPF', dampf, '#6e7681', 's', 4.4, '-.', 1.35),
            ('Official C++ CCTEMPO', ace, green, 'D', 4.3, '-.', 1.4),
            ('Comb (SVD)', [p for p in comb if p['tier'] == 'svd'], '#5b8ec9', 'o', 4.8, '--', 1.5),
            ('Comb (TNBT)', [p for p in comb if p['tier'] == 'tnbt'], '#164b8a', 'o', 5.8, '-', 2.25),
            ('JAX CCTEMPO (SVD)', [p for p in cct.values() if p['tier'] == 'svd'], '#cf6670', 'v', 5, '--', 1.5),
            ('JAX CCTEMPO (TNBT)', [p for p in cct.values() if p['tier'] == 'tnbt'], red, '^', 6.0, '-', 2.3),
        ]
        for label, rows, color, marker, size, ls, width in series:
            x, y = np.array(sorted((p['tot_tf'], p['err_bd35']) for p in rows)).T
            front = y < np.r_[np.inf, np.minimum.accumulate(y[:-1])]
            ax.plot(x[front], y[front], marker=marker, markersize=size, linestyle=ls, color=color,
                    lw=width, label=label, markerfacecolor='white' if ls == '--' else color,
                    markeredgecolor=color if ls == '--' else 'white',
                    markeredgewidth={'--': 1.2, '-.': .45, '-': .7}[ls],
                    alpha={'--': .95, '-.': .88, '-': 1}[ls], zorder=5 if ls == '-' else 4)
        ax.legend(loc='upper right', framealpha=.94, edgecolor='#e2e8f0', handlelength=2.15,
                  borderpad=.45, labelspacing=.23)

        level = .00215
        x0, x1, x2 = best['tot_tf'], mid['tot_tf'], baseline['tot_tf']
        for point, color in ((best, red), (baseline, green)):
            ax.vlines(point['tot_tf'], level, point['err_bd35'], color=color, ls=(0, (2.8, 2.3)),
                      lw=.68, alpha=.72, zorder=1.8)
        ax.plot([x1, x1], [level * 0.86, level * 1.16], color='#8b949e', lw=0.95, zorder=3)

        ax.text(np.sqrt(x0 * x2), .00278, r'$\sim 10^4\times$ overall',
                color=red, ha='center', va='bottom', fontsize=8.8, weight='bold')
        ax.annotate('', xy=(x0, level), xytext=(x1, level),
                    arrowprops=dict(arrowstyle='->', lw=1.15, color=red, mutation_scale=8,
                                    shrinkA=2.0, shrinkB=1.0))
        ax.text(np.sqrt(x0 * x1), .00158, f'{x1/x0:.0f}' + r'$\times$ (TNBT)',
                ha='center', va='center', fontsize=7.8, weight='bold', color=red)
        ax.annotate('', xy=(x1, level), xytext=(x2, level),
                    arrowprops=dict(arrowstyle='->', lw=1.1, color=green, mutation_scale=8,
                                    shrinkA=1.0, shrinkB=2.0))
        ax.text(np.sqrt(x1 * x2), .00158, f'{x2/x1:.0f}' + r'$\times$ (single-excitation sector)',
                ha='center', va='center', fontsize=7.8, weight='bold', color=green)

        with np.load(fmo_dir / 'dt8_o2_h256_d53_B12_r6.npz') as f:
            time, rho = f['times_fs'], f['rho']
        dampf_pop = load_dampf_populations(dampf_ref)
        palette = ['#3d5a80', '#b55d6b', '#2a7b6f', '#d98245', '#7b5ea7', '#b59b3e', '#6c7883']
        for i, color in enumerate(palette):
            pop.plot(time, rho[:, i, i].real, lw=1.8, color=color, label=f'Site {i+1}', zorder=3)
            if dampf_pop is not None:
                pop.plot(dampf_pop[0], dampf_pop[1][:, i], lw=.88, color=ink,
                         ls=(0, (3.2, 1.8)), alpha=.82, zorder=4)
        pop.set(xlim=(0, 1000), ylim=(0, .65), xlabel=r'Time $t$ (fs)', ylabel=r'Site population $\rho_{ii}(t)$')
        sites = pop.legend(loc='upper left', bbox_to_anchor=(.018, .878), ncol=2, columnspacing=.95,
                           handlelength=1.5, labelspacing=.23, frameon=False)
        pop.add_artist(sites)
        method_handles = [
            Line2D([], [], color='#374151', lw=1.8, label=f"JAX CCTEMPO (TNBT, {tnbt['tot_tf']:.3f} TFLOPs)")
        ]
        if dampf_pop is not None:
            method_handles.append(
                Line2D([], [], color=ink, lw=.88, ls=(0, (3.2, 1.8)),
                       label=r'DAMPF ref. ($\chi=35$, $\Delta t = 0.5\,\mathrm{fs}$)')
            )
        pop.legend(handles=method_handles, loc='center right', bbox_to_anchor=(.982, .445),
                   handlelength=1.95, frameon=False, labelspacing=.26)

        fig.savefig(out_dir / 'fig_fmo.pdf', metadata={'CreationDate': None})
        fig.savefig(out_dir / 'fig_fmo.png', dpi=300)
        plt.close(fig)

    (out_dir / 'fig_fmo.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'[plot_fmo] Saved {out_dir / "fig_fmo.pdf"}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=None,
                   help='Path to unpacked Zenodo tnbt_paper_data/ or its fmo7/ subdirectory.')
    p.add_argument('--dampf-ref', type=Path, default=DEFAULT_DAMPF_REF,
                   help='Path to dampf_site_density_77K.npz (or CSV) for dashed reference overlay.')
    p.add_argument('--out-dir', type=Path, default=REPO / 'output' / 'figures')
    args = p.parse_args()
    plot_fmo(args.data_dir, args.dampf_ref, args.out_dir)


if __name__ == '__main__':
    main()
