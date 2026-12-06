"""Generate PRX Quantum QD Superradiance figures (Helvetica, 600 dpi PDF):
  1. fig_qd_pareto.pdf  — Standalone N=12 FLOPs-vs-error Pareto frontier
  2. fig_qd_physics.pdf — Two-panel scaling (a) + inhomogeneous broadening (b)
"""
import glob
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path('/Users/zhou/autoresearch/tnbt/benchmarks/qd_superradiance')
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
    """Return lower-left non-dominated Pareto frontier sorted by increasing x."""
    pts = sorted(pts, key=lambda p: (p[0], p[1]))
    front = []
    best_y = float('inf')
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
n64 = load_jsons(ROOT / 'results_wave1_n64fix/*.json')
ace = load_jsons(ROOT / 'results_ace/*.json')
ace_pin = load_jsons(ROOT / 'results_ace_pin/*.json')

# ==============================================================================
# Figure 1: Standalone N=12 Pareto Frontier
# ==============================================================================
ref_val = ace['ace_pareto_g50_n12_thr1e-06']['i_ratio_over_dicke']
ref_flops = ace['ace_pareto_g50_n12_thr1e-06']['flops_T']

fig, ax = plt.subplots(figsize=(5.1, 3.7))
fig.subplots_adjust(left=0.155, right=0.965, top=0.955, bottom=0.15)

series = [
    (
        'CCTEMPO (SVD)', '#7b52ab', 'X', 6.8, '--',
        [(ace[f'ace_pareto_g50_n12_thr{t}']['flops_T'],
          abs(ace[f'ace_pareto_g50_n12_thr{t}']['i_ratio_over_dicke'] - ref_val))
         for t in ('1e-03', '3e-04', '1e-04', '3e-05', '1e-05', '3e-06')
         if f'ace_pareto_g50_n12_thr{t}' in ace],
    ),
    (
        'CCTEMPO (SVD, trace-pinned)', '#2a9d8f', 'D', 5.5, '-.',
        [(ace_pin[f'ace_pareto_g50_n12_thr{t}_pin']['flops_T'],
          abs(ace_pin[f'ace_pareto_g50_n12_thr{t}_pin']['i_ratio_over_dicke'] - ref_val))
         for t in ('1e-03', '3e-04', '1e-04', '3e-05')
         if f'ace_pareto_g50_n12_thr{t}_pin' in ace_pin],
    ),
    (
        'Comb (SVD, trace-pinned)', '#e76f51', 's', 5.5, ':',
        [(w1[f'ablat_g50_n12_plain_pin_b{b}']['flops_T'],
          abs(w1[f'ablat_g50_n12_plain_pin_b{b}']['i_ratio_over_dicke'] - ref_val))
         for b in (8, 12, 16, 24, 36)
         if f'ablat_g50_n12_plain_pin_b{b}' in w1],
    ),
    (
        'Comb (TNBT)', '#1d4e89', 'o', 6.2, '-',
        [(w1[f'ablat_g50_n12_full_noW_b{b}']['flops_T'],
          abs(w1[f'ablat_g50_n12_full_noW_b{b}']['i_ratio_over_dicke'] - ref_val))
         for b in (8, 12, 16, 24, 36)
         if f'ablat_g50_n12_full_noW_b{b}' in w1],
    ),
]

for label, color, mk, ms, ls, pts in series:
    front = pareto_front(pts)
    front_set = set(front)
    dom = [p for p in pts if p not in front_set]
    # Show dominated points subtly as hollow markers (honest, zero clutter)
    if dom:
        ax.loglog([p[0] for p in dom], [p[1] for p in dom], linestyle='none',
                  marker=mk, ms=ms * 0.85, mfc='white', mec=color, mew=0.9, alpha=0.55, zorder=3)
    # Bold Pareto frontier line + solid markers
    ax.loglog([p[0] for p in front], [p[1] for p in front], linestyle=ls, marker=mk,
              color=color, lw=2.0 if 'TNBT' in label else 1.6, ms=ms, label=label, zorder=5 if 'TNBT' in label else 4)

# Reference vertical line
ax.axvline(ref_flops, color='#7b52ab', ls=':', lw=1.1, alpha=0.75)
ax.text(ref_flops * 0.86, 0.0014, f'CCTEMPO ref.\n({ref_flops:.0f} TFLOPs)',
        ha='right', va='bottom', fontsize=7.6, color='#5e3c87')

# Clean horizontal 1% error guide + speedup callout
ax.axhline(1e-2, color='#666666', ls=':', lw=0.95, alpha=0.8)
ax.text(0.155, 1.18e-2, r'$10^{-2}$ (1%)', ha='left', va='bottom', fontsize=7.2, color='#555555')
ax.annotate('', xy=(0.72, 0.0085), xytext=(37.0, 0.0085),
            arrowprops=dict(arrowstyle='<->', color='#1d4e89', lw=1.2))
ax.text(11.5, 0.0050, r'$\sim 56\times$ fewer FLOPs',
        ha='center', va='top', fontsize=8.2, color='#1d4e89', fontweight='bold')

ax.set_xlim(0.13, 520)
ax.set_ylim(4.5e-4, 12.0)
ax.set_xlabel('Compute cost (TFLOPs)')
ax.set_ylabel(r'Peak intensity error $|\Delta (I^* / I_D)|$')
ax.grid(True, which='major', alpha=0.22, lw=0.6)
ax.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='#cccccc', framealpha=0.95)

fig.savefig(FIG_DIR / 'fig_qd_pareto.pdf', dpi=600)
fig.savefig(FIG_DIR / 'fig_qd_pareto.png', dpi=600)
fig.savefig(ART_DIR / 'fig_qd_pareto_draft.png', dpi=300)
plt.close(fig)

# ==============================================================================
# Figure 2: Two-Panel Superradiance Scaling & Inhomogeneous Broadening
# ==============================================================================
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.65))
fig.subplots_adjust(left=0.085, right=0.98, top=0.94, bottom=0.155, wspace=0.24)

# --- Panel (a): Scaling with number of emitters N ---
ax = axes[0]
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

# No-phonon exact Dicke limit check
noph_pts = []
for n, src, tag in [
    (8,  w1,  'fig4_g50_n8_noph_b24'),
    (20, w1,  'fig4_g50_n20_noph_b36'),
    (40, w1,  'beyond_g50_n40_noph_b48'),
    (48, n64, 'beyond_g50_n48_noph_b64_dt0p25'),
]:
    if tag in src:
        noph_pts.append((n, src[tag]['i_ratio_over_dicke']))
ax.plot([p[0] for p in noph_pts], [p[1] for p in noph_pts], '--D', color='#222222', lw=1.3, ms=4.6,
        label='No phonons (exact limit)')

# ACE reference markers
ace_n, ace_y = [], []
if 'ace_fig4_g500_n4_thr1e-7' in ace:
    ace_n.append(4); ace_y.append(ace['ace_fig4_g500_n4_thr1e-7']['i_ratio_over_dicke'])
if 'ace_pareto_g50_n12_thr1e-06' in ace:
    ace_n.append(12); ace_y.append(ace['ace_pareto_g50_n12_thr1e-06']['i_ratio_over_dicke'])
ax.scatter(ace_n, ace_y, marker='x', s=65, lw=1.6, color='#7b52ab', zorder=6, label='CCTEMPO reference')

ax.axvline(20, color='#888888', ls=':', lw=1.0)
ax.text(21.2, 0.925, 'Previous CCTEMPO\nlimit ($N=20$)', fontsize=7.5, color='#666666', va='center')

ax.text(0.04, 0.95, '(a)', transform=ax.transAxes, fontsize=9.8, fontweight='bold', va='top')
ax.set_xlabel('Number of emitters $N$')
ax.set_ylabel(r'Normalized peak intensity $I^* / I_D$')
ax.set_xlim(2, 51)
ax.set_ylim(0.805, 1.022)
ax.grid(True, alpha=0.2, lw=0.6)
ax.legend(loc='lower right', ncol=2, frameon=True, facecolor='white', edgecolor='#cccccc',
          framealpha=0.95, fontsize=7.1, columnspacing=0.8, handlelength=1.7)

# --- Panel (b): Inhomogeneous broadening ---
ax = axes[1]
colors_n = [(8, '#1d4e89', 'o'), (16, '#c1121f', 's'), (30, '#2a9d8f', '^')]
for n, col, mk in colors_n:
    for ph, ls in (('4K', '-'), ('noph', '--')):
        xs, ys = [], []
        for s_val, s_tag in ((0.0, None), (0.05, 's05'), (0.10, 's10'), (0.20, 's20'), (0.40, 's40')):
            if s_tag is None:
                if ph == '4K':
                    k = (f'fig4_g50_n{n}_full_noW_b{24 if n == 8 else 32}' if n <= 16
                         else 'beyond_g50_n30_full_noW_b48')
                else:
                    k = 'fig4_g50_n8_noph_b24' if n == 8 else None
            else:
                k = f'det_g50_n{n}_{s_tag}_{ph}'
            if k and k in w1:
                xs.append(s_val); ys.append(w1[k]['i_ratio_over_dicke'])
        if xs:
            ax.plot(xs, ys, ls + mk, color=col, lw=1.6, ms=4.8,
                    mfc=col if ph == '4K' else 'white', mew=1.2)

# ACE N=8 exact benchmarks (both no-phonon AND 4K with phonons!)
ace_noph = [(s, ace[k]['i_ratio_over_dicke']) for s, k in [
    (0.05, 'ace_det_g50_n8_s05_noph'),
    (0.10, 'ace_det_g50_n8_s10_noph'),
    (0.20, 'ace_det_g50_n8_s20_noph'),
] if k in ace]
ax.scatter([p[0] for p in ace_noph], [p[1] for p in ace_noph], marker='x', s=65, lw=1.6, color='#7b52ab', zorder=7)
if 'ace_det_g50_n8_s05_4K' in ace:
    y_4k = ace['ace_det_g50_n8_s05_4K']['i_ratio_over_dicke']
    ax.scatter([0.05], [y_4k], marker='x', s=78, lw=1.8, color='#7b52ab', zorder=8)
    ax.annotate('CCTEMPO 4 K match (0.09%)\n3014 vs 1.17 TFLOPs',
                xy=(0.05, y_4k), xytext=(0.155, 0.92),
                fontsize=7.1, color='#5e3c87', ha='left', va='center',
                arrowprops=dict(arrowstyle='->', color='#7b52ab', lw=0.9, shrinkA=1, shrinkB=3))

# Compact structured legend (color = N, style = bath)
handles = [
    Line2D([0], [0], color='#1d4e89', marker='o', lw=1.6, ms=4.8, label=r'$N = 8$'),
    Line2D([0], [0], color='#c1121f', marker='s', lw=1.6, ms=4.8, label=r'$N = 16$'),
    Line2D([0], [0], color='#2a9d8f', marker='^', lw=1.6, ms=4.8, label=r'$N = 30$'),
    Line2D([0], [0], color='#333333', ls='-', lw=1.5, label='With phonons (4 K)'),
    Line2D([0], [0], color='#333333', ls='--', lw=1.5, label='No phonons'),
    Line2D([0], [0], color='#7b52ab', marker='x', ls='none', ms=6.2, mew=1.6, label=r'CCTEMPO ($N=8$)'),
]
ax.text(0.96, 0.95, '(b)', transform=ax.transAxes, fontsize=9.8, fontweight='bold', va='top', ha='right')
ax.set_xlabel(r'Inhomogeneous broadening $\sigma_\omega$ (meV)')
ax.set_ylabel(r'Normalized peak intensity $I^* / I_D$')
ax.set_xlim(-0.02, 0.42)
ax.set_ylim(0.37, 1.055)
ax.grid(True, alpha=0.2, lw=0.6)
ax.legend(handles=handles, loc='lower left', ncol=2, frameon=True, facecolor='white',
          edgecolor='#cccccc', framealpha=0.95, fontsize=7.4, columnspacing=0.9, handlelength=1.8)

fig.savefig(FIG_DIR / 'fig_qd_physics.pdf', dpi=600)
fig.savefig(FIG_DIR / 'fig_qd_physics.png', dpi=600)
fig.savefig(ART_DIR / 'fig_qd_physics_draft.png', dpi=300)
plt.close(fig)
print('SAVED fig_qd_pareto & fig_qd_physics')
