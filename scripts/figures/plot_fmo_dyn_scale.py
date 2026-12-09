"""Generate PRX Quantum FMO7 Dynamics + System-Size Scaling figure (Helvetica, 600 dpi PDF):
  (a) FMO7 77 K site populations P_i(t) (0..1000 fs): Comb (TNBT, r=8) vs exact DAMPF ref
  (b) System-size scaling N = 4..48 (31 modes/site = up to 1,488 modes): FLOPs vs N + flat-error inset
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

FIG_DIR = Path(__file__).resolve().parents[2] / 'output' / 'figures'
ART_DIR = Path('/Users/zhou/.gemini/antigravity-cli/brain/1816127c-6e4c-4064-9feb-386434ddd672')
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

# Load exact DAMPF reference & TNBT r=8 (0.16 TFLOPs)
ref_npz = np.load('/Users/zhou/autoresearch/FMO/refs/bench/fmo7_77K_1000fs.npz')
rho_ref = ref_npz['rho']
t_ref = np.linspace(0.0, 1000.0, rho_ref.shape[0])
pops_ref = np.diagonal(rho_ref, axis1=1, axis2=2).real

tnbt_npz = np.load('/Users/zhou/autoresearch/tnbt/benchmarks/fmo7/results_wave1/hier_77K_laser_full_noW_r8.npz')
t_tnbt = tnbt_npz['times']
pops_tnbt = tnbt_npz['pops'].real

# Load scaling data
SC = Path('/Users/zhou/autoresearch/tnbt/benchmarks/scaling/results')
def load_scale(geom, ns, suffix='full_a8_b12'):
    xs, fs = [], []
    for n in ns:
        p = SC / f'{geom}_N{n:02d}_{suffix}.json'
        if p.exists():
            d = json.loads(p.read_text())
            xs.append(n)
            fs.append(d['flops_T'])
    return np.array(xs), np.array(fs)

fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.75))
fig.subplots_adjust(left=0.08, right=0.975, top=0.94, bottom=0.15, wspace=0.25)

# --- Panel (a): FMO7 77 K Dynamics ---
ax = axes[0]
site_colors = ['#1d4e89', '#c1121f', '#2a9d8f', '#e76f51', '#7b52ab', '#b5830e', '#5c6b73']
for i in range(7):
    ax.plot(t_tnbt, pops_tnbt[:, i], color=site_colors[i], lw=1.7, label=f'Site {i + 1}')
    ax.plot(t_ref, pops_ref[:, i], color='#111111', ls='--', lw=0.95, alpha=0.78)

# Clean two-group legend: 7 sites + solid/dashed style key
h_sites = [Line2D([0], [0], color=site_colors[i], lw=1.7, label=f'Site {i + 1}') for i in range(7)]
h_style = [
    Line2D([0], [0], color='#333333', lw=1.7, ls='-', label='Comb (TNBT, 0.16 TFLOPs)'),
    Line2D([0], [0], color='#111111', lw=1.0, ls='--', label='DAMPF reference'),
]
leg1 = ax.legend(handles=h_sites, loc='upper left', bbox_to_anchor=(0.015, 0.87), ncol=2,
                 frameon=True, facecolor='white', edgecolor='#cccccc', framealpha=0.95,
                 fontsize=7.2, handlelength=1.4, columnspacing=0.8)
ax.add_artist(leg1)
ax.legend(handles=h_style, loc='center right', bbox_to_anchor=(0.985, 0.44), frameon=True,
          facecolor='white', edgecolor='#cccccc', framealpha=0.95, fontsize=7.2, handlelength=1.8)

ax.text(0.04, 0.95, '(a)', transform=ax.transAxes, fontsize=9.8, fontweight='bold', va='top')
ax.set_xlabel('Time $t$ (fs)')
ax.set_ylabel(r'Site population $\rho_{ii}(t)$')
ax.set_xlim(0, 1000)
ax.set_ylim(-0.02, 0.65)
ax.grid(True, alpha=0.2, lw=0.6)

# --- Panel (b): System-size scaling N = 4..48 ---
ax = axes[1]
ns_c, fl_c = load_scale('chain', [4, 8, 12, 16, 24, 32, 48], 'full_a8_b12')
ns_r, fl_r = load_scale('ring', [8, 16, 24], 'full_a8_b12')
ns_d, fl_d = load_scale('dipolar', [8, 16, 24, 32, 48], 'full_a8_b12')

ax.plot(ns_c, fl_c, '-o', color='#1d4e89', lw=1.9, ms=5.6, label='Chain (nearest/NNN)')
ax.plot(ns_r, fl_r, '-s', color='#2a9d8f', lw=1.8, ms=5.4, label='Ring (periodic)')
ax.plot(ns_d, fl_d, '-^', color='#c1121f', lw=1.9, ms=5.8, label=r'Dipolar (all-to-all $1/r^3$)')

# Exact linear O(N) reference fit on chain
slope = np.polyfit(ns_c, fl_c, 1)
nx = np.linspace(4, 48, 50)
ax.plot(nx, np.polyval(slope, nx), ':', color='#1d4e89', lw=1.1, alpha=0.65)
ax.text(36, 1.72, r'$\mathcal{O}(N)$ exact linear', fontsize=7.8, color='#1d4e89', ha='center')

ax.text(0.04, 0.95, '(b)', transform=ax.transAxes, fontsize=9.8, fontweight='bold', va='top')
ax.set_xlabel('Number of sites $N$ (31 bath modes / site)')
ax.set_ylabel('Compute cost (TFLOPs)')
ax.set_xlim(2, 50)
ax.set_ylim(-0.35, 7.2)
ax.grid(True, alpha=0.2, lw=0.6)
ax.legend(loc='lower right', bbox_to_anchor=(0.985, 0.015), frameon=True, facecolor='white',
          edgecolor='#cccccc', framealpha=0.95, fontsize=7.1)

# Clean inset in wide-open upper-left space showing flat error vs N
axin = ax.inset_axes([0.16, 0.52, 0.42, 0.41])
ns_err = [4, 8, 12, 16, 24, 32, 48]
e_full, ns_p, e_plain = [], [], []
for n in ns_err:
    d1 = np.load(SC / f'chain_N{n:02d}_full_a8_b12.npz')['rhos']
    d2 = np.load(SC / f'chain_N{n:02d}_full_a12_b16.npz')['rhos']
    e_full.append(float(np.max(np.abs(d1 - d2))))
    fp = SC / f'chain_N{n:02d}_plain_a8_b12.npz'
    if fp.exists():
        ns_p.append(n)
        e_plain.append(float(np.max(np.abs(np.load(fp)['rhos'] - d2))))

axin.plot(ns_p, np.array(e_plain) * 1e3, '--D', color='#e76f51', lw=1.2, ms=3.5, label='SVD')
axin.plot(ns_err, np.array(e_full) * 1e3, '-o', color='#1d4e89', lw=1.4, ms=3.8, label='TNBT')
axin.set_xlabel('$N$', fontsize=7.3, labelpad=1)
axin.set_ylabel(r'Err. ($10^{-3}$)', fontsize=7.3, labelpad=1)
axin.tick_params(labelsize=6.8)
axin.set_ylim(0, 14)
axin.grid(True, alpha=0.2, lw=0.5)
axin.legend(loc='center right', fontsize=6.5, frameon=False, handlelength=1.4)

fig.savefig(FIG_DIR / 'fig_fmo_dyn_scale.pdf', dpi=600)
fig.savefig(FIG_DIR / 'fig_fmo_dyn_scale.png', dpi=600)
fig.savefig(ART_DIR / 'fig_fmo_dyn_scale_draft.png', dpi=300)
plt.close(fig)
print('SAVED fig_fmo_dyn_scale')
