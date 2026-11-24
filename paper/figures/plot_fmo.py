"""Generate PRX Quantum FMO7 figures (Helvetica, 600 dpi PDF):
  1. fig_fmo_pareto.pdf   — Standalone FMO7 77 K same-task accuracy-vs-FLOPs Pareto frontier
  2. fig_fmo_ablation.pdf — Two-panel (a) drop-in temporal CCTEMPO+BT + (b) 300 K BT ablation
"""
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path('/Users/zhou/autoresearch/tnbt/benchmarks/fmo7')
FIG_DIR = Path('/Users/zhou/autoresearch/tnbt/paper/figures')
ART_DIR = Path('/Users/zhou/.gemini/antigravity-cli/brain/1816127c-6e4c-4064-9feb-386434ddd672')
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
    'legend.fontsize': 8.0,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

w1 = load_jsons(ROOT / 'results_wave1/*.json')
dampf = load_jsons(ROOT / 'results_dampf/*.json')
cct_up = load_jsons(ROOT / 'results_cctempo_upgrade/*.json')
cct_bt = load_jsons(ROOT / 'results_cctempo_bt_pareto/*.json')

# ==============================================================================
# Figure 1: Standalone FMO7 77 K Same-Task Pareto Frontier (77K_laser)
# ==============================================================================
fig, ax = plt.subplots(figsize=(5.2, 3.75))
fig.subplots_adjust(left=0.155, right=0.965, top=0.955, bottom=0.15)

dampf_pts = [(dampf[f'dampf_77K_env_chi{c}_nb10_4_1000fs']['flops_total_T'],
              dampf[f'dampf_77K_env_chi{c}_nb10_4_1000fs']['max_rho'])
             for c in (4, 6, 8, 10, 12, 16, 20, 27)
             if f'dampf_77K_env_chi{c}_nb10_4_1000fs' in dampf]

svd_pts = [(w1[f'pareto_dt4_77K_laser_plain_pin_r{r}']['flops_T'],
            w1[f'pareto_dt4_77K_laser_plain_pin_r{r}']['max_rho'])
           for r in (4, 6, 8, 10, 12, 16)
           if f'pareto_dt4_77K_laser_plain_pin_r{r}' in w1]

tnbt_mode_pts = [(w1[f'hier_77K_laser_full_noW_r{r}']['flops_T'],
                  w1[f'hier_77K_laser_full_noW_r{r}']['max_rho'])
                 for r in (4, 6, 8, 10)
                 if f'hier_77K_laser_full_noW_r{r}' in w1]

cct_bt_pts = [(cct_bt[f'opt_77K_laser_dt8_arm_o1_L32_d63_r{r}']['flops_T'],
               cct_bt[f'opt_77K_laser_dt8_arm_o1_L32_d63_r{r}']['max_rho'])
              for r in (2, 3, 4, 5, 6, 8, 10)
              if f'opt_77K_laser_dt8_arm_o1_L32_d63_r{r}' in cct_bt]

series = [
    ('DAMPF', '#7f5539', 's', 5.4, '--', dampf_pts),
    ('Mode-space SVD (no BT)', '#e76f51', 'D', 5.2, ':', svd_pts),
    ('TNBT (mode-space)', '#1d4e89', 'o', 6.0, '-', tnbt_mode_pts),
    ('CCTEMPO+BT (temporal)', '#c1121f', '^', 6.2, '-', cct_bt_pts),
]

for label, color, mk, ms, ls, pts in series:
    front = pareto_front(pts)
    dom = [p for p in pts if p not in set(front)]
    if dom:
        ax.loglog([p[0] for p in dom], [p[1] for p in dom], linestyle='none',
                  marker=mk, ms=ms * 0.85, mfc='white', mec=color, mew=0.9, alpha=0.55, zorder=3)
    ax.loglog([p[0] for p in front], [p[1] for p in front], linestyle=ls, marker=mk,
              color=color, lw=2.0 if 'BT' in label and 'no BT' not in label else 1.5,
              ms=ms, label=label, zorder=5 if 'BT' in label else 4)

# 1% error guide + clean speedup arrow from CCTEMPO+BT (0.0305T) to DAMPF (1895T)
ax.axhline(1e-2, color='#888888', ls=':', lw=0.85, alpha=0.65)
ax.annotate('', xy=(0.034, 0.0088), xytext=(1700, 0.0088),
            arrowprops=dict(arrowstyle='<->', color='#c1121f', lw=1.2))
ax.text(np.sqrt(0.034 * 1700), 0.0056, r'$\sim 6\times 10^4\times$ fewer FLOPs',
        ha='center', va='top', fontsize=8.0, color='#c1121f', fontweight='bold')

ax.set_xlim(9e-4, 4.5e4)
ax.set_ylim(1.4e-3, 0.55)
ax.set_xlabel('Compute cost (TFLOPs)')
ax.set_ylabel(r'Max density-matrix error $\max_t \|\rho - \rho_{\mathrm{ref}}\|_\infty$')
ax.grid(True, which='major', alpha=0.22, lw=0.6)
ax.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='#cccccc', framealpha=0.95)

fig.savefig(FIG_DIR / 'fig_fmo_pareto.pdf', dpi=600)
fig.savefig(FIG_DIR / 'fig_fmo_pareto.png', dpi=600)
fig.savefig(ART_DIR / 'fig_fmo_pareto_draft.png', dpi=300)
plt.close(fig)

# ==============================================================================
# Figure 2: Two-Panel Drop-In Temporal BT (a) + 300 K Component Ablation (b)
# ==============================================================================
fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.7))
fig.subplots_adjust(left=0.09, right=0.98, top=0.94, bottom=0.155, wspace=0.24)

# --- Panel (a): Drop-in temporal CCTEMPO upgrade (dt = 8 fs) ---
ax = axes[0]
t_unpin = [(cct_up[k]['flops_T'], cct_up[k]['max_rho'])
           for k in ('t196_plain_77K_thr1e-02_fullmem', 't196_plain_77K_thr3e-03_fullmem',
                     't196_plain_77K_thr1e-03_fullmem')
           if k in cct_up]
t_pin = [(cct_bt[f'opt_77K_laser_dt8_plain_r{r}']['flops_T'],
          cct_bt[f'opt_77K_laser_dt8_plain_r{r}']['max_rho'], r)
         for r in (2, 3, 4, 5, 6, 8, 10)
         if f'opt_77K_laser_dt8_plain_r{r}' in cct_bt]
t_bt = [(cct_bt[f'opt_77K_laser_dt8_arm_o1_L32_d63_r{r}']['flops_T'],
         cct_bt[f'opt_77K_laser_dt8_arm_o1_L32_d63_r{r}']['max_rho'], r)
        for r in (2, 3, 4, 5, 6, 8, 10)
        if f'opt_77K_laser_dt8_arm_o1_L32_d63_r{r}' in cct_bt]

ax.loglog([p[0] for p in t_unpin], [p[1] for p in t_unpin], ':v', color='#777777', lw=1.5, ms=5.5,
          label='CCTEMPO (unpinned)')
ax.loglog([p[0] for p in t_pin], [p[1] for p in t_pin], '--D', color='#e76f51', lw=1.7, ms=5.2,
          label='CCTEMPO (trace-pinned)')
ax.loglog([p[0] for p in t_bt], [p[1] for p in t_bt], '-o', color='#c1121f', lw=2.0, ms=5.8,
          label='CCTEMPO+BT (ours)')

# Clean rank annotations on key points without overlap
for x, y, r in t_pin:
    if r in (4, 8):
        ax.annotate(f'$r={r}$', (x, y), xytext=(5, 4), textcoords='offset points', fontsize=7.6, color='#b84a2d')
for x, y, r in t_bt:
    if r in (4, 6):
        ax.annotate(f'$r={r}$', (x, y), xytext=(-22, -10), textcoords='offset points', fontsize=7.6, color='#9a0e18')

ax.axhline(1e-2, color='#888888', ls=':', lw=0.8, alpha=0.6)
ax.text(0.04, 0.08, '(a)', transform=ax.transAxes, fontsize=9.8, fontweight='bold', va='bottom')
ax.set_xlabel('Compute cost (TFLOPs)')
ax.set_ylabel(r'Max density-matrix error $\max_t \|\rho - \rho_{\mathrm{ref}}\|_\infty$')
ax.set_xlim(3.5e-4, 0.35)
ax.set_ylim(3.8e-3, 0.65)
ax.grid(True, which='major', alpha=0.22, lw=0.6)
ax.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='#cccccc', framealpha=0.95, fontsize=7.8)

# --- Panel (b): 300 K Component Ablation Hierarchy ---
ax = axes[1]
anc_r = np.load(ROOT / 'results_wave1/anchor_300K_laser_full_noW_r24_dt4.npz')['rhos']
tiers = [
    ('plain_nopin',     'SVD (unpinned)',          '#888888', 'x', ':'),
    ('plain_pin',       'SVD + trace pin',         '#e76f51', 's', '--'),
    ('local_withW',     'Local metric',            '#7b52ab', '^', '-.'),
    ('full_noback_noW', 'Arm BT',                  '#2a9d8f', 'D', '-'),
    ('full_noW',        'Full-tree BT',            '#1d4e89', 'o', '-'),
    ('full_withW',      'Full-tree BT + whitening','#c1121f', '*', '-'),
]
ranks = (4, 6, 8, 10, 12, 16)
for tk, lbl, col, mk, ls in tiers:
    xs, ys = [], []
    for r in ranks:
        fp = ROOT / f'results_wave1/hier_300K_laser_{tk}_r{r}.npz'
        if fp.exists():
            xs.append(r)
            ys.append(float(np.max(np.abs(np.load(fp)['rhos'] - anc_r))))
    if xs:
        ax.semilogy(xs, ys, linestyle=ls, marker=mk, color=col,
                    lw=1.9 if tk == 'full_withW' else 1.5,
                    ms=7.2 if mk == '*' else 5.0, label=lbl)

ax.text(0.04, 0.08, '(b)', transform=ax.transAxes, fontsize=9.8, fontweight='bold', va='bottom')
ax.set_xlabel('Bond dimension cap $r$')
ax.set_ylabel(r'Max density-matrix error $\max_t \|\rho - \rho_{\mathrm{ref}}\|_\infty$')
ax.set_xticks(ranks)
ax.set_xlim(3.5, 16.5)
ax.set_ylim(2.4e-3, 8.5e-2)
ax.grid(True, which='major', alpha=0.22, lw=0.6)
ax.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='#cccccc', framealpha=0.95, fontsize=7.5)

fig.savefig(FIG_DIR / 'fig_fmo_ablation.pdf', dpi=600)
fig.savefig(FIG_DIR / 'fig_fmo_ablation.png', dpi=600)
fig.savefig(ART_DIR / 'fig_fmo_ablation_draft.png', dpi=300)
plt.close(fig)
print('SAVED fig_fmo_pareto & fig_fmo_ablation')
