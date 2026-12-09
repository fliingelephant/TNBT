"""Generate combined 2-panel FMO7 figure (Helvetica, 600 dpi PDF):
  (a) Same-task accuracy-vs-FLOPs Pareto frontier at 77 K:
      - DAMPF external baseline
      - Comb family (Hilbert-Schmidt Wigner-Hermite, dt = 8 fs): SVD -> trace-pinned -> TNBT
      - CCTEMPO family (single-excitation backbone, dt = 8 fs): SVD -> trace-pinned -> TNBT
  (b) FMO7 77 K site populations rho_ii(t) over 1 ps: Comb (TNBT, 0.16 TFLOPs) vs DAMPF reference
"""
import csv
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / 'benchmarks' / 'fmo7'
REF_CSV = REPO / 'output' / 'archive' / 'fmo7-qd' / 'fmo7_qd_refresh' / 'reference_measurements.csv'
FIG_DIR = REPO / 'output' / 'figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_jsons(pattern):
    out = {}
    for p in sorted(glob.glob(str(pattern))):
        d = json.loads(Path(p).read_text())
        out[d.get('tag', Path(p).stem)] = d
    return out


def pareto_front(pts):
    pts = sorted(pts, key=lambda p: (p[0], p[1]))
    front, best_y = [], float('inf')
    for p in pts:
        if p[1] < best_y:
            front.append(p)
            best_y = p[1]
    return front


plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'],
    'mathtext.fontset': 'stixsans',
    'axes.linewidth': 0.85,
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
    'xtick.minor.width': 0.5,
    'ytick.minor.width': 0.5,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': True,
    'ytick.right': True,
    'axes.labelsize': 9.8,
    'xtick.labelsize': 8.6,
    'ytick.labelsize': 8.6,
    'legend.fontsize': 7.4,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

rows = list(csv.DictReader(REF_CSV.open()))
dampf_pts = [(float(r['tflops']), float(r['error']))
             for r in rows if r['benchmark'] == 'FMO7' and r['method'] == 'DAMPF']
wh_none = [(float(r['tflops']), float(r['error']))
           for r in rows if r['benchmark'] == 'FMO7' and r['basis'] == 'wh' and r['method'] == 'Comb (SVD, none)']
wh_pin = [(float(r['tflops']), float(r['error']))
          for r in rows if r['benchmark'] == 'FMO7' and r['basis'] == 'wh' and r['method'] == 'Comb (SVD, trace-pinned)']
wh_bt = [(float(r['tflops']), float(r['error']))
         for r in rows if r['benchmark'] == 'FMO7' and r['basis'] == 'wh' and r['method'] == 'Comb (TNBT)']

cct_up = load_jsons(ROOT / 'results_cctempo_upgrade/*.json')
cct_bt = load_jsons(ROOT / 'results_cctempo_bt_pareto/*.json')

cct_none = [(cct_up[k]['flops_T'], cct_up[k]['max_rho'])
            for k in ('t196_plain_77K_thr1e-02_fullmem',
                      't196_plain_77K_thr3e-03_fullmem',
                      't196_plain_77K_thr1e-03_fullmem')
            if k in cct_up]
cct_pin = [(cct_bt[f'opt_77K_laser_dt8_plain_r{r}']['flops_T'],
            cct_bt[f'opt_77K_laser_dt8_plain_r{r}']['max_rho'])
           for r in (2, 3, 4, 5, 6, 8, 10)
           if f'opt_77K_laser_dt8_plain_r{r}' in cct_bt]
cct_tnbt = [(cct_bt[f'opt_77K_laser_dt8_arm_o1_L32_d63_r{r}']['flops_T'],
             cct_bt[f'opt_77K_laser_dt8_arm_o1_L32_d63_r{r}']['max_rho'])
            for r in (2, 3, 4, 5, 6, 8, 10)
            if f'opt_77K_laser_dt8_arm_o1_L32_d63_r{r}' in cct_bt]

fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.8))
fig.subplots_adjust(left=0.085, right=0.985, top=0.95, bottom=0.15, wspace=0.23)

# --- Panel (a): Complete 3-tier Pareto frontier (77 K) ---
ax = axes[0]

series = [
    ('DAMPF', '#6c584c', 's', 4.8, '-.', 1.4, dampf_pts),
    ('Comb (SVD)', '#8fb3d9', 'o', 4.6, ':', 1.4, wh_none),
    ('Comb (SVD, trace-pinned)', '#457b9d', 'D', 4.8, '--', 1.6, wh_pin),
    ('Comb (TNBT)', '#1d3557', 'o', 5.6, '-', 2.1, wh_bt),
    ('CCTEMPO (SVD, 1-ex.)', '#d49a9a', 'v', 4.8, ':', 1.4, cct_none),
    ('CCTEMPO (SVD, trace-pinned)', '#e07a5f', 'P', 5.0, '--', 1.6, cct_pin),
    ('CCTEMPO (TNBT)', '#b80f24', '^', 5.8, '-', 2.1, cct_tnbt),
]

for label, color, mk, ms, ls, lw, pts in series:
    front = pareto_front(pts)
    ax.loglog([p[0] for p in front], [p[1] for p in front], linestyle=ls, marker=mk,
              color=color, lw=lw, ms=ms, label=label, zorder=5 if 'TNBT' in label else 4)

# Clearly call out that unpinned CCTEMPO (SVD) stops above 5% with 17.5% trace violation
cx, cy = cct_none[-1]
ax.annotate('17.5% trace err.\n(unconverged)', xy=(cx, cy), xytext=(0.032, 0.027),
            fontsize=6.5, color='#8f3d3d', ha='left', va='center',
            arrowprops=dict(arrowstyle='->', color='#a85555', lw=0.85))

ax.axhline(1e-2, color='#666666', ls=':', lw=0.95, alpha=0.8)
ax.text(6.0e-4, 1.12e-2, r'$10^{-2}$ (1%)', ha='left', va='bottom', fontsize=7.0, color='#555555')
ax.annotate('', xy=(0.036, 0.0086), xytext=(1700, 0.0086),
            arrowprops=dict(arrowstyle='<->', color='#b80f24', lw=1.2))
ax.text(130.0, 0.0064, r'$\sim 6\times 10^4\times$ fewer FLOPs',
        ha='center', va='top', fontsize=7.6, color='#b80f24', fontweight='bold')

ax.text(0.035, 0.06, '(a)', transform=ax.transAxes, fontsize=9.8, fontweight='bold', va='bottom')
ax.set_xlim(4.5e-4, 4.5e4)
ax.set_ylim(1.4e-3, 0.72)
ax.set_xlabel('Compute cost (TFLOPs)')
ax.set_ylabel(r'Max density-matrix error $\max_t \|\rho - \rho_{\mathrm{ref}}\|_\infty$')
ax.grid(True, which='major', alpha=0.22, lw=0.6)
ax.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='#cccccc',
          framealpha=0.95, fontsize=6.5, handlelength=1.9, labelspacing=0.24)

# --- Panel (b): FMO7 77 K Dynamics ---
ax = axes[1]
ref_npz = np.load('/Users/zhou/autoresearch/FMO/refs/bench/fmo7_77K_1000fs.npz')
rho_ref = ref_npz['rho']
t_ref = np.linspace(0.0, 1000.0, rho_ref.shape[0])
pops_ref = np.diagonal(rho_ref, axis1=1, axis2=2).real

tnbt_npz = np.load('/Users/zhou/autoresearch/tnbt/benchmarks/fmo7/results_wave1/hier_77K_laser_full_noW_r8.npz')
t_tnbt = tnbt_npz['times']
pops_tnbt = tnbt_npz['pops'].real

site_colors = ['#1d4e89', '#c1121f', '#2a9d8f', '#e76f51', '#7b52ab', '#b5830e', '#5c6b73']
for i in range(7):
    ax.plot(t_tnbt, pops_tnbt[:, i], color=site_colors[i], lw=1.7, label=f'Site {i + 1}')
    ax.plot(t_ref, pops_ref[:, i], color='#111111', ls='--', lw=0.95, alpha=0.78)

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

ax.text(0.035, 0.95, '(b)', transform=ax.transAxes, fontsize=9.8, fontweight='bold', va='top')
ax.set_xlabel('Time $t$ (fs)')
ax.set_ylabel(r'Site population $\rho_{ii}(t)$')
ax.set_xlim(0, 1000)
ax.set_ylim(-0.02, 0.65)
ax.grid(True, alpha=0.2, lw=0.6)

fig.savefig(FIG_DIR / 'fig_fmo.pdf', dpi=600)
plt.close(fig)
print('SAVED fig_fmo.pdf')
