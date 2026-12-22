"""Plot LH2 293 K B850 and B800->B850 2DES dynamics (Fig. 5).

Reads ``lh2_2des/lh2_293K_2des_tnbt_ensemble.npz`` from the unpacked Zenodo archive via
``--data-dir``. Panel (a) reports the nonlinear center-line slope on the exact 6-frame
isotropic 12-configuration Block 0 ensemble (``b0_6f_cls``); panels (b)--(f) report the full
48-configuration (108-trajectory) ensemble (``eq48_*``) with grouped jackknife +/-SEM bands.

Pass ``--exp-npz`` containing experimental observables derived from Keil et al. (Zenodo
17670923) to overlay experimental symbols; without it, the script plots the TNBT ensemble
cleanly out of the box.
"""
import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

REPO = Path(__file__).resolve().parents[2]

C_CHAR = '#1f1f1f'
C_CRIMSON = '#b8332a'
C_NAVY = '#1b3a6b'
C_TEAL = '#227c70'
C_OCHRE = '#c87619'
C_PURPLE = '#5c4b8a'

STYLE = {
    'font.family': 'sans-serif',
    'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'],
    'mathtext.fontset': 'stixsans',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'font.size': 7.5,
    'axes.titlesize': 7.5,
    'axes.labelsize': 7.6,
    'xtick.labelsize': 6.8,
    'ytick.labelsize': 6.8,
    'legend.fontsize': 6.6,
    'axes.linewidth': 0.65,
    'axes.edgecolor': '#222222',
    'xtick.color': '#222222',
    'ytick.color': '#222222',
    'text.color': '#1a1a1a',
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
    'xtick.major.size': 2.6,
    'ytick.major.size': 2.6,
    'xtick.direction': 'out',
    'ytick.direction': 'out',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': False,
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


def panel_tag(ax, letter: str) -> None:
    ax.text(-0.14, 1.05, f'({letter})', transform=ax.transAxes,
            fontsize=8.6, va='bottom', ha='left', color='#111111')


@mpl.rc_context(STYLE)
def plot_lh2_dynamics(data_dir: Path | None = None, exp_npz: Path | None = None,
                      out_dir: Path = REPO / 'output' / 'figures'):
    lh2_dir = resolve_lh2_dir(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with np.load(lh2_dir / 'lh2_293K_2des_tnbt_ensemble.npz') as z_file:
        z = {k: z_file[k] for k in z_file.files}

    exp = {}
    if exp_npz is not None and exp_npz.is_file():
        with np.load(exp_npz) as ze:
            exp = {k: ze[k] for k in ze.files if k.startswith('exp_')}

    w3 = z['w3'] / 1000.0
    t2 = z['t2']
    t2_pol = z['t2_pol']
    delays = [int(d) for d in z['delays_map']]
    mk = t2 >= 20
    mp = t2_pol >= 20
    tm = t2[mk]
    tp = t2_pol[mp]

    fig, axes = plt.subplots(2, 3, figsize=(7.09, 4.38))

    # (a) B850 Center-Line Slope (exact 6-frame isotropic 12-configuration Block 0 ensemble)
    ax = axes[0, 0]
    y, s = z['b0_6f_cls'][mk], z['b0_6f_cls_sem'][mk]
    ax.fill_between(tm, y - s, y + s, color=C_CRIMSON, alpha=0.16, lw=0, zorder=2)
    ax.plot(tm, y, '-', color=C_CRIMSON, lw=1.35, zorder=3)
    if 'exp_cls' in exp:
        ax.plot(tm, exp['exp_cls'][mk], 'o', color=C_CHAR, ms=2.3, mew=0.4, mfc=C_CHAR, zorder=4)
    ax.set_xlabel(r'Waiting time $T_2$ (fs)', labelpad=2.5)
    ax.set_ylabel('Center-line slope', labelpad=3.0)
    ax.set_xlim(-30, 2060)
    ax.set_ylim(0.0, 0.42)
    ax.set_xticks([0, 500, 1000, 1500, 2000])
    ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
    panel_tag(ax, 'a')

    # (b) Detection slices at pump = 11.66 x 10^3 cm^-1
    ax = axes[0, 1]
    j850 = (w3 >= 11.22) & (w3 <= 12.20)
    w3s = w3[j850]
    slice_cols = [C_NAVY, C_TEAL, C_OCHRE, C_CRIMSON]
    ax.axhline(0.0, color='#888888', lw=0.5, ls='--', zorder=1)
    for idx_d, tgt in enumerate(delays):
        c = slice_cols[idx_d]
        y_s = z['eq48_slices'][idx_d, j850]
        e_s = z['eq48_slices_sem'][idx_d, j850]
        ax.fill_between(w3s, y_s - e_s, y_s + e_s, color=c, alpha=0.14, lw=0, zorder=2)
        ax.plot(w3s, y_s, '-', color=c, lw=1.15, zorder=3, label=f'{tgt} fs')
        if 'exp_slices' in exp:
            ax.plot(w3s[::2], exp['exp_slices'][idx_d, j850][::2], 'o',
                    color=c, ms=2.0, mew=0.45, mfc='white', zorder=4)
    ax.set_xlabel(r'$\tilde{\nu}_3$ ($10^3$ cm$^{-1}$)', labelpad=2.5)
    ax.set_ylabel('2DES signal (norm.)', labelpad=2.5)
    ax.set_xlim(11.22, 12.20)
    ax.set_ylim(-0.52, 1.12)
    ax.set_xticks([11.3, 11.6, 11.9, 12.2])
    ax.set_yticks([-0.4, 0.0, 0.4, 0.8])
    ax.legend(frameon=False, loc='upper right', ncol=1, handlelength=1.2,
              handletextpad=0.45, labelspacing=0.28, borderaxespad=0.25)
    panel_tag(ax, 'b')

    # (c) Polarized peak amplitudes (parallel vs perpendicular)
    ax = axes[0, 2]
    ax.axhline(0.0, color='#888888', lw=0.5, ls='--', zorder=1)
    for pol, col, sym in [('ap', C_NAVY, r'$\parallel$'), ('cp', C_TEAL, r'$\perp$')]:
        yp, sp = z[f'eq48_{pol}_pk'][mp], z[f'eq48_{pol}_pk_sem'][mp]
        ax.fill_between(tp, yp - sp, yp + sp, color=col, alpha=0.15, lw=0, zorder=2)
        ax.plot(tp, yp, '-', color=col, lw=1.25, zorder=3, label=f'{sym} GSB/SE')
        if f'exp_{pol}_pk' in exp:
            ax.plot(tp, exp[f'exp_{pol}_pk'][mp], 'o', color=col, ms=2.0,
                    mew=0.4, mfc=col, alpha=0.85, zorder=4)

        ye, se_ = z[f'eq48_{pol}_esa'][mp], z[f'eq48_{pol}_esa_sem'][mp]
        ax.fill_between(tp, ye - se_, ye + se_, color=col, alpha=0.12, lw=0, zorder=2)
        ax.plot(tp, ye, '--', color=col, lw=1.1, zorder=3, label=f'{sym} ESA')
        if f'exp_{pol}_esa' in exp:
            ax.plot(tp, exp[f'exp_{pol}_esa'][mp], 's', color=col, ms=2.0,
                    mew=0.5, mfc='white', alpha=0.85, zorder=4)
    ax.set_xlabel(r'Waiting time $T_2$ (fs)', labelpad=2.5)
    ax.set_ylabel('Peak signal (norm.)', labelpad=2.5)
    ax.set_xlim(-30, 2060)
    ax.set_ylim(-0.78, 1.72)
    ax.set_xticks([0, 500, 1000, 1500, 2000])
    ax.set_yticks([-0.5, 0.0, 0.5, 1.0, 1.5])
    ax.legend(frameon=False, loc='upper right', ncol=2, columnspacing=0.7,
              handlelength=1.4, handletextpad=0.35, borderaxespad=0.3)
    panel_tag(ax, 'c')

    # (d) B850 anisotropy decay
    ax = axes[1, 0]
    ax.axhline(0.10, color='#888888', lw=0.55, ls=':', zorder=1)
    ax.text(1980, 0.072, r'$r = 0.1$', ha='right', va='top', fontsize=6.4, color='#666666')
    ym, sm = z['eq48_r_m50'][mp], z['eq48_r_m50_sem'][mp]
    ax.fill_between(tp, ym - sm, ym + sm, color=C_NAVY, alpha=0.18, lw=0, zorder=2)
    ax.plot(tp, ym, '-', color=C_NAVY, lw=1.35, zorder=3, label='Band average')
    if 'exp_r_m50' in exp:
        ax.plot(tp, exp['exp_r_m50'][mp], 'o', color=C_NAVY, ms=2.2, mew=0.45, mfc='white', zorder=4)
    yp, sp = z['eq48_r_pix'][mp], z['eq48_r_pix_sem'][mp]
    ax.fill_between(tp, yp - sp, yp + sp, color=C_CRIMSON, alpha=0.14, lw=0, zorder=2)
    ax.plot(tp, yp, '--', color=C_CRIMSON, lw=1.15, zorder=3, label='Peak')
    if 'exp_r_pix' in exp:
        ax.plot(tp, exp['exp_r_pix'][mp], 's', color=C_CRIMSON, ms=2.0,
                mew=0.4, mfc=C_CRIMSON, alpha=0.85, zorder=4)
    ax.set_xlabel(r'Waiting time $T_2$ (fs)', labelpad=2.5)
    ax.set_ylabel(r'Anisotropy $r(T_2)$', labelpad=3.0)
    ax.set_xlim(-30, 2060)
    ax.set_ylim(0.0, 0.38)
    ax.set_xticks([0, 500, 1000, 1500, 2000])
    ax.set_yticks([0.0, 0.1, 0.2, 0.3])
    ax.legend(frameon=False, loc='upper right', handlelength=1.4, handletextpad=0.5, borderaxespad=0.3)
    panel_tag(ax, 'd')

    # (e) B800 -> B850 cross-peak kinetics
    ax = axes[1, 1]
    yc, sc = z['eq48_cp_trace'][mk], z['eq48_cp_trace_sem'][mk]
    ax.fill_between(tm, yc - sc, yc + sc, color=C_CRIMSON, alpha=0.16, lw=0, zorder=2)
    ax.plot(tm, yc, '-', color=C_CRIMSON, lw=1.35, zorder=3)
    if 'exp_cp' in exp:
        ax.plot(tm, exp['exp_cp'][mk], 'o', color=C_CHAR, ms=2.3, mew=0.4, mfc=C_CHAR, zorder=4)
    ax.set_xlabel(r'Waiting time $T_2$ (fs)', labelpad=2.5)
    ax.set_ylabel(r'B800$\rightarrow$B850 cross-peak (norm.)', labelpad=2.5)
    ax.set_xlim(-30, 2060)
    ax.set_ylim(0.0, 0.35)
    ax.set_xticks([0, 500, 1000, 1500, 2000])
    ax.set_yticks([0.0, 0.1, 0.2, 0.3])
    panel_tag(ax, 'e')

    # (f) Spectral-region anisotropy
    ax = axes[1, 2]
    ax.axhline(0.10, color='#888888', lw=0.55, ls=':', zorder=1)
    s6_specs = [
        ('Red / SE', C_OCHRE),
        ('Red / ESA', C_PURPLE),
        ('Blue / SE', C_TEAL),
        ('Blue / ESA', C_CRIMSON),
    ]
    for j, (lbl, col) in enumerate(s6_specs):
        y_r = z['eq48_s6_r'][mp, j]
        s_r = z['eq48_s6_r_sem'][mp, j]
        ax.fill_between(tp, y_r - s_r, y_r + s_r, color=col, alpha=0.12, lw=0, zorder=2)
        ax.plot(tp, y_r, '-', color=col, lw=1.15, zorder=3, label=lbl)
        if 'exp_s6_r' in exp:
            ax.plot(tp, exp['exp_s6_r'][mp, j], 'o', color=col, ms=1.8,
                    mew=0.35, mfc=col, alpha=0.75, zorder=4)
    ax.set_xlabel(r'Waiting time $T_2$ (fs)', labelpad=2.5)
    ax.set_ylabel(r'Anisotropy $r(T_2)$', labelpad=2.5)
    ax.set_xlim(-30, 2060)
    ax.set_ylim(-0.05, 0.42)
    ax.set_xticks([0, 500, 1000, 1500, 2000])
    ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax.legend(frameon=False, loc='upper right', ncol=2, columnspacing=0.65,
              handlelength=1.2, handletextpad=0.35, borderaxespad=0.25)
    panel_tag(ax, 'f')

    top_handles = [Line2D([], [], color='#374151', lw=1.4, label=r'Lines (shaded $\pm$SEM): Numerics')]
    if exp:
        top_handles.append(Line2D([], [], color='#374151', ls='none', marker='o', ms=3.2, label='Symbols: Experiment'))
    fig.legend(
        handles=top_handles, loc='upper center', ncol=len(top_handles),
        frameon=True, facecolor='#f8fafc', edgecolor='#e2e8f0',
        bbox_to_anchor=(0.54, 0.992), fontsize=7.0, handlelength=1.8, columnspacing=1.4,
    )

    fig.subplots_adjust(left=0.08, right=0.985, top=0.895, bottom=0.105, wspace=0.34, hspace=0.38)
    fig.savefig(out_dir / 'fig_lh2_dynamics.pdf', metadata={'CreationDate': None})
    fig.savefig(out_dir / 'fig_lh2_dynamics.png', dpi=300)
    plt.close(fig)
    print(f'[plot_lh2_dynamics] Saved {out_dir / "fig_lh2_dynamics.pdf"}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=None,
                   help='Path to unpacked Zenodo tnbt_paper_data/ or its lh2_2des/ subdirectory.')
    p.add_argument('--exp-npz', type=Path, default=None,
                   help='Optional NPZ with Keil et al. (Zenodo 17670923) exp_* observables.')
    p.add_argument('--out-dir', type=Path, default=REPO / 'output' / 'figures')
    args = p.parse_args()
    plot_lh2_dynamics(args.data_dir, args.exp_npz, args.out_dir)


if __name__ == '__main__':
    main()
