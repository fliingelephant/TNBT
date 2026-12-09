"""Generate single-panel FMO7 77 K dynamics figure (600 dpi PDF):
Site populations rho_ii(t) (0..1000 fs): Comb (TNBT, r=8, 0.16 TFLOPs) vs DAMPF reference.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

FIG_DIR = Path(__file__).resolve().parents[2] / 'output' / 'figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'],
    'mathtext.fontset': 'stixsans',
    'axes.linewidth': 0.85,
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': True,
    'ytick.right': True,
    'axes.labelsize': 9.8,
    'xtick.labelsize': 8.6,
    'ytick.labelsize': 8.6,
    'legend.fontsize': 7.8,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

ref_npz = np.load('/Users/zhou/autoresearch/FMO/refs/bench/fmo7_77K_1000fs.npz')
rho_ref = ref_npz['rho']
t_ref = np.linspace(0.0, 1000.0, rho_ref.shape[0])
pops_ref = np.diagonal(rho_ref, axis1=1, axis2=2).real

tnbt_npz = np.load('/Users/zhou/autoresearch/tnbt/benchmarks/fmo7/results_wave1/hier_77K_laser_full_noW_r8.npz')
t_tnbt = tnbt_npz['times']
pops_tnbt = tnbt_npz['pops'].real

fig, ax = plt.subplots(figsize=(5.2, 3.75))
fig.subplots_adjust(left=0.145, right=0.965, top=0.955, bottom=0.15)

site_colors = ['#1d4e89', '#c1121f', '#2a9d8f', '#e76f51', '#7b52ab', '#b5830e', '#5c6b73']
for i in range(7):
    ax.plot(t_tnbt, pops_tnbt[:, i], color=site_colors[i], lw=1.7, label=f'Site {i + 1}')
    ax.plot(t_ref, pops_ref[:, i], color='#111111', ls='--', lw=0.95, alpha=0.78)

h_sites = [Line2D([0], [0], color=site_colors[i], lw=1.7, label=f'Site {i + 1}') for i in range(7)]
h_style = [
    Line2D([0], [0], color='#333333', lw=1.7, ls='-', label='Comb (TNBT, 0.16 TFLOPs)'),
    Line2D([0], [0], color='#111111', lw=1.0, ls='--', label='DAMPF reference'),
]
leg1 = ax.legend(handles=h_sites, loc='upper left', bbox_to_anchor=(0.015, 0.98), ncol=2,
                 frameon=True, facecolor='white', edgecolor='#cccccc', framealpha=0.95,
                 fontsize=7.3, handlelength=1.4, columnspacing=0.8)
ax.add_artist(leg1)
ax.legend(handles=h_style, loc='center right', bbox_to_anchor=(0.985, 0.44), frameon=True,
          facecolor='white', edgecolor='#cccccc', framealpha=0.95, fontsize=7.3, handlelength=1.8)

ax.set_xlabel('Time $t$ (fs)')
ax.set_ylabel(r'Site population $\rho_{ii}(t)$')
ax.set_xlim(0, 1000)
ax.set_ylim(-0.02, 0.65)
ax.grid(True, alpha=0.2, lw=0.6)

fig.savefig(FIG_DIR / 'fig_fmo_dyn.pdf', dpi=600)
plt.close(fig)
print('SAVED fig_fmo_dyn.pdf')
