"""Generate PRX Quantum LH2 2DES figure (Experiment vs TNBT, Helvetica)."""
import glob
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from scipy.interpolate import RegularGridInterpolator

sys.path.insert(0, '/Users/zhou/autoresearch/tnbt')
from benchmarks.lh2_2des import models

# 1. Load 15 clean disorder draws (raw FFT, gamma=0, zero taper)
files = sorted(glob.glob(
    '/Users/zhou/autoresearch/tnbt/benchmarks/lh2_2des/results_50mode/lh2_293k_50m_dis_s*.npz'
))
files = [f for f in files if 's06' not in f]
s_avg = None
for f in files:
    d = np.load(f, allow_pickle=True)
    if s_avg is None:
        w1, w3, t2_sim = d['w1'], d['w3'], d['t2']
        s_avg = d['s_abs'].astype(np.float64) / len(files)
    else:
        s_avg += d['s_abs'].astype(np.float64) / len(files)

# 2. Load Keil JPCL 2026 experiment at exact matching T2 = [0, 200, 500, 1000] fs
t2_show = [0, 200, 500, 1000]
exp = models.load_lh2_exp_2des(temp_k=293, pol='MA', t2_list=t2_show)
sim_idx = [int(np.argmin(np.abs(t2_sim - t))) for t in t2_show]
s_sim = s_avg[:, sim_idx, :]
s_exp = exp['s_real']

# 3. Rigid 1D linear-absorption origin shift (-110 cm^-1, zero 2DES fitting)
shift_cm = -110.0
w1_s = w1 + shift_cm
w3_s = w3 + shift_cm

s_exp_n = s_exp / np.max(np.abs(s_exp[:, 0, :]))
s_sim_n = s_sim / np.max(np.abs(s_sim[:, 0, :]))

g1 = np.linspace(11200.0, 12750.0, 160)
g3 = np.linspace(11200.0, 12750.0, 160)
G1, G3 = np.meshgrid(g1, g3, indexing='ij')
pts = np.stack([G1.ravel(), G3.ravel()], axis=-1)

exp_maps, sim_maps, r_vals = [], [], []
for j in range(len(t2_show)):
    fe = RegularGridInterpolator((exp['w1'], exp['w3']), s_exp_n[:, j, :], bounds_error=False, fill_value=0.0)
    fs = RegularGridInterpolator((w1_s, w3_s), s_sim_n[:, j, :], bounds_error=False, fill_value=0.0)
    me = fe(pts).reshape(G1.shape)
    ms = fs(pts).reshape(G1.shape)
    exp_maps.append(me)
    sim_maps.append(ms)
    r_vals.append(float(np.corrcoef(me.ravel(), ms.ravel())[0, 1]))

r_glob = float(np.corrcoef(
    np.concatenate([m.ravel() for m in exp_maps]),
    np.concatenate([m.ravel() for m in sim_maps]),
)[0, 1])
print(f'T2={t2_show} fs: per-T2 r={[round(x, 3) for x in r_vals]}, global r={r_glob:.4f}')

# 4. Crisp Helvetica PRX Quantum styling
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'],
    'mathtext.fontset': 'stixsans',
    'axes.linewidth': 0.8,
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': True,
    'ytick.right': True,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

# Pure-white-centered RdBu_r colormap
base = plt.get_cmap('RdBu_r')
xs = np.linspace(0, 1, 256)
cols = base(xs)
mid = np.abs(xs - 0.5)
w_blend = np.clip((0.035 - mid) / 0.035, 0.0, 1.0) ** 1.5
cols[:, :3] = cols[:, :3] * (1.0 - w_blend[:, None]) + 1.0 * w_blend[:, None]
cmap = LinearSegmentedColormap.from_list('white_RdBu_r', cols)

vmin, vmax = -0.55, 1.0
norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
fill_levels = np.concatenate([np.linspace(vmin, -0.04, 12), np.linspace(0.04, vmax, 20)])
line_pos = np.linspace(0.08, 0.96, 10)
line_neg = np.linspace(-0.50, -0.08, 7)

fig, axes = plt.subplots(2, 4, figsize=(8.8, 4.45), sharex=True, sharey=True)
fig.subplots_adjust(left=0.118, right=0.895, top=0.905, bottom=0.125, wspace=0.07, hspace=0.08)

panel_tags = [['(a)', '(b)', '(c)', '(d)'], ['(e)', '(f)', '(g)', '(h)']]
ticks = [11.5, 12.0, 12.5]

for row, maps in enumerate([exp_maps, sim_maps]):
    for col, t2 in enumerate(t2_show):
        ax = axes[row, col]
        ax.set_facecolor('white')
        Z = maps[col].T
        cf = ax.contourf(g1 / 1e3, g3 / 1e3, Z, levels=fill_levels, cmap=cmap, norm=norm, extend='both')
        ax.contour(g1 / 1e3, g3 / 1e3, Z, levels=line_pos, colors='#5a1a1a', linewidths=0.45, alpha=0.65)
        ax.contour(g1 / 1e3, g3 / 1e3, Z, levels=line_neg, colors='#163a5f', linewidths=0.45, linestyles='--', alpha=0.65)
        ax.plot([11.2, 12.75], [11.2, 12.75], color='#555555', ls='--', lw=0.7, alpha=0.75)
        ax.set_xlim(11.2, 12.75)
        ax.set_ylim(11.2, 12.75)
        ax.set_aspect('equal')
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.tick_params(labelsize=8.5)

        if row == 0:
            ax.set_title(rf'$T_2 = {t2}$ fs', fontsize=9.8, pad=6)
        ax.text(0.05, 0.93, panel_tags[row][col], transform=ax.transAxes,
                fontsize=9.2, va='top', ha='left', color='#111111')
        if row == 1:
            ax.text(0.95, 0.06, rf'$r = {r_vals[col]:.2f}$', transform=ax.transAxes,
                    fontsize=8.6, va='bottom', ha='right', color='#222222', zorder=10)

        if row == 0 and col == 0:
            ax.text(11.96, 11.31, 'B850', fontsize=8.2, ha='center', va='center', color='#7a1010', zorder=10)
            ax.text(12.36, 12.64, 'B800', fontsize=8.2, ha='center', va='center', color='#7a1010', zorder=10)
            ax.text(11.39, 12.24, 'ESA', fontsize=8.2, ha='center', va='center', color='#123d6b', zorder=10)
        if row == 0 and col == 3:
            ax.annotate(r'B800 $\to$ B850', xy=(12.46, 11.54), xytext=(12.26, 11.28),
                        fontsize=7.6, ha='center', va='center', color='#6b1414', zorder=10,
                        bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=0.8),
                        arrowprops=dict(arrowstyle='->', color='#6b1414', lw=0.85, shrinkA=1, shrinkB=2))

fig.text(0.506, 0.028, r'Excitation $\omega_1$ ($10^3\ \mathrm{cm}^{-1}$)', ha='center', va='center', fontsize=10)
fig.text(0.052, 0.515, r'Detection $\omega_3$ ($10^3\ \mathrm{cm}^{-1}$)', ha='center', va='center', rotation='vertical', fontsize=10)
fig.text(0.019, 0.715, 'Experiment', ha='center', va='center', rotation='vertical', fontsize=10.5, fontweight='bold', color='#111111')
fig.text(0.019, 0.305, 'TNBT', ha='center', va='center', rotation='vertical', fontsize=10.5, fontweight='bold', color='#111111')

cax = fig.add_axes([0.912, 0.14, 0.015, 0.745])
cb = fig.colorbar(cf, cax=cax, ticks=[-0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
cb.ax.tick_params(labelsize=8.2)
cb.set_label('Normalized absorptive 2DES', fontsize=9.2, labelpad=6)

os.makedirs('/Users/zhou/autoresearch/tnbt/paper/figures', exist_ok=True)
fig.savefig('/Users/zhou/autoresearch/tnbt/paper/figures/fig_lh2_2des.pdf', dpi=600)
fig.savefig('/Users/zhou/autoresearch/tnbt/paper/figures/fig_lh2_2des.png', dpi=600)
fig.savefig('/Users/zhou/.gemini/antigravity-cli/brain/1816127c-6e4c-4064-9feb-386434ddd672/fig_lh2_2des_draft.png', dpi=300)
print('SAVED fig_lh2_2des')
