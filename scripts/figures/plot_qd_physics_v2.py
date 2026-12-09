"""Generate revised 2-panel QD Superradiance Physics figure (Helvetica, 600 dpi PDF):
  (a) Superradiant emission bursts I(t)/(N*gamma) at 1/gamma = 50 ps for N = 8..40:
      solid = 4 K acoustic phonons, dashed = ideal phonon-free Dicke limit
  (b) Normalized peak intensity I*/I_D vs emitter count N up to N = 40 (and exact Dicke to N = 48),
      showing previous CCTEMPO limit (N = 20), 1/gamma = 5, 50, 500 ps, and CCTEMPO references
"""
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / 'benchmarks' / 'qd_superradiance'
FIG_DIR = REPO / 'output' / 'figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_jsons(pattern):
    out = {}
    for p in sorted(glob.glob(str(pattern))):
        d = json.loads(Path(p).read_text())
        out[d.get('tag', Path(p).stem)] = d
    return out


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
    'legend.fontsize': 7.5,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

w1 = load_jsons(ROOT / 'results_wave1/*.json')
n64 = load_jsons(ROOT / 'results_n64/*.json')
ace = load_jsons(ROOT / 'results_ace/*.json')

fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.7))
fig.subplots_adjust(left=0.08, right=0.985, top=0.945, bottom=0.15, wspace=0.23)

# --- Panel (a): Superradiant emission bursts I(t) / (N gamma) at 1/gamma = 50 ps ---
ax = axes[0]
clean_dir = ROOT / 'results_clean'
burst_specs = [
    (8,  'g50_n8_full_b24.npz',  '#7b52ab'),
    (12, 'g50_n12_full_b24.npz', '#1d4e89'),
    (20, 'g50_n20_full_b36.npz', '#2a9d8f'),
    (30, 'g50_n30_full_b48.npz', '#e76f51'),
    (40, 'g50_n40_full_b48.npz', '#c1121f'),
]

for n, fn, col in burst_specs:
    z = np.load(clean_dir / fn)
    t = z['times_ps']
    norm = n / 50.0  # N * gamma in ps^-1
    y_ph = z['intensity_ps'] / norm
    y_dk = z['intensity_dicke_ps'] / norm
    ax.plot(t, y_dk, ls='--', color=col, lw=1.15, alpha=0.65)
    ax.plot(t, y_ph, ls='-', color=col, lw=1.9, label=f'$N = {n}$')

# Annotate I_D vs I* right on N = 40 peak so panel (a) connects visually to panel (b)
z40 = np.load(clean_dir / 'g50_n40_full_b48.npz')
t40 = z40['times_ps']
y40_ph = z40['intensity_ps'] / (40.0 / 50.0)
y40_dk = z40['intensity_dicke_ps'] / (40.0 / 50.0)
tp = t40[y40_dk.argmax()]
yp_dk = y40_dk.max()
yp_ph = y40_ph.max()
ax.annotate('', xy=(tp, yp_ph + 0.05), xytext=(tp, yp_dk - 0.05),
            arrowprops=dict(arrowstyle='<->', color='#333333', lw=1.0))
ax.annotate(r'$I^* / I_D$', xy=(tp + 0.15, 0.5 * (yp_ph + yp_dk)),
            xytext=(tp + 2.0, 7.85), fontsize=8.2, color='#222222',
            va='center', ha='left', fontweight='bold',
            arrowprops=dict(arrowstyle='-', color='#666666', lw=0.75))

h_n = [Line2D([0], [0], color=col, lw=1.9, label=f'$N = {n}$') for n, _, col in burst_specs[::-1]]
h_st = [
    Line2D([0], [0], color='#333333', lw=1.9, ls='-', label='4 K phonons'),
    Line2D([0], [0], color='#333333', lw=1.2, ls='--', alpha=0.75, label='No phonons ($I_D$)'),
]
leg1 = ax.legend(handles=h_n, loc='upper right', bbox_to_anchor=(0.985, 0.98),
                 frameon=True, facecolor='white', edgecolor='#cccccc', framealpha=0.95,
                 fontsize=7.3, handlelength=1.5, labelspacing=0.28)
ax.add_artist(leg1)
ax.legend(handles=h_st, loc='upper right', bbox_to_anchor=(0.985, 0.56),
          frameon=True, facecolor='white', edgecolor='#cccccc', framealpha=0.95,
          fontsize=7.2, handlelength=1.8, labelspacing=0.3)

ax.text(0.035, 0.95, '(a)', transform=ax.transAxes, fontsize=9.8, fontweight='bold', va='top')
ax.set_xlabel('Time $t$ (ps)')
ax.set_ylabel(r'Scaled intensity $I(t)\,/\,(N\gamma)$')
ax.set_xlim(0, 15)
ax.set_ylim(0, 8.7)
ax.grid(True, alpha=0.2, lw=0.6)

# --- Panel (b): Normalized peak intensity I*/I_D vs N ---
ax = axes[1]
for g, col, mk, lbl in [
    (5,   '#2a9d8f', '^', r'$1/\gamma = 5$ ps'),
    (50,  '#c1121f', 's', r'$1/\gamma = 50$ ps'),
    (500, '#1d4e89', 'o', r'$1/\gamma = 500$ ps'),
]:
    xs, ys = [], []
    for n, tag in [
        (4,  f'fig4_g{g}_n4_full_noW_b16'),
        (8,  f'fig4_g{g}_n8_full_noW_b24'),
        (12, f'fig4_g{g}_n12_full_noW_b24'),
        (16, f'fig4_g{g}_n16_full_noW_b32'),
        (20, f'fig4_g{g}_n20_full_noW_b36'),
        (24, f'beyond_g{g}_n24_full_noW_b36'),
        (30, f'beyond_g{g}_n30_full_noW_b48'),
        (40, f'beyond_g{g}_n40_full_noW_b48'),
    ]:
        if tag in w1:
            xs.append(n)
            ys.append(w1[tag]['i_ratio_over_dicke'])
    ax.plot(xs, ys, f'-{mk}', color=col, lw=1.7, ms=5.2, label=lbl)

noph_pts = []
for n, src, tag in [
    (8,  w1,  'fig4_g50_n8_noph_b24'),
    (20, w1,  'fig4_g50_n20_noph_b36'),
    (40, w1,  'beyond_g50_n40_noph_b48'),
    (48, n64, 'beyond_g50_n48_noph_b64_dt0p25'),
]:
    if tag in src:
        noph_pts.append((n, src[tag]['i_ratio_over_dicke']))
ax.plot([p[0] for p in noph_pts], [p[1] for p in noph_pts], '--D', color='#222222', lw=1.3, ms=4.5,
        label='No phonons (exact limit)')

ace_n, ace_y = [], []
if 'ace_fig4_g500_n4_thr1e-7' in ace:
    ace_n.append(4); ace_y.append(ace['ace_fig4_g500_n4_thr1e-7']['i_ratio_over_dicke'])
if 'ace_pareto_g50_n12_thr1e-06' in ace:
    ace_n.append(12); ace_y.append(ace['ace_pareto_g50_n12_thr1e-06']['i_ratio_over_dicke'])
ax.scatter(ace_n, ace_y, marker='x', s=65, lw=1.6, color='#7b52ab', zorder=6, label='CCTEMPO reference')

ax.axvline(20, color='#888888', ls=':', lw=1.0)
ax.text(21.2, 0.925, 'Previous CCTEMPO\nlimit ($N=20$)', fontsize=7.5, color='#666666', va='center')

ax.text(0.035, 0.95, '(b)', transform=ax.transAxes, fontsize=9.8, fontweight='bold', va='top')
ax.set_xlabel('Number of emitters $N$')
ax.set_ylabel(r'Normalized peak intensity $I^* / I_D$')
ax.set_xlim(2, 43)
ax.set_ylim(0.805, 1.022)
ax.grid(True, alpha=0.2, lw=0.6)
ax.legend(loc='lower right', ncol=2, frameon=True, facecolor='white', edgecolor='#cccccc',
          framealpha=0.95, fontsize=7.0, columnspacing=0.8, handlelength=1.7)

fig.savefig(FIG_DIR / 'fig_qd_physics.pdf', dpi=600)
plt.close(fig)
print('SAVED fig_qd_physics.pdf')
