"""Generate publication-grade benchmark & Pareto figures for the PRX Quantum TNBT paper.

Reads locally harvested JSON/NPZ outputs across:
  1. FMO7 (Wave 1 Cartesian/hierarchy/anchors, DAMPF H100/CPU, official C++ ACE,
           temporal T196/T206, and drop-in CCTEMPO+BT Pareto suite)
  2. QD Superradiance (Wave 1 Fig. 4 / beyond-wall / detuning / ablation,
           fixed N=48/64, and official C++ ACE Pareto/detuning references)
  3. FMO8 Borrelli & Takahashi (2026) 411-mode strictly unitary (rate=0) benchmark
"""
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path('/Users/zhou/autoresearch/tnbt/benchmarks')
OUT = Path('/Users/zhou/.gemini/antigravity-cli/brain/1816127c-6e4c-4064-9feb-386434ddd672')

plt.rcParams.update({
    'font.size': 9.5,
    'axes.titlesize': 10.5,
    'axes.labelsize': 9.5,
    'legend.fontsize': 8.0,
    'xtick.labelsize': 8.5,
    'ytick.labelsize': 8.5,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.dpi': 180,
})


def load_jsons(pattern):
    out = {}
    for p in sorted(glob.glob(str(pattern))):
        d = json.loads(Path(p).read_text())
        out[d.get('tag', Path(p).stem)] = d
    return out


def plot_fmo7():
    w1 = load_jsons(ROOT / 'fmo7/results_wave1/*.json')
    dampf = load_jsons(ROOT / 'fmo7/results_dampf/*.json')
    ace = load_jsons(ROOT / 'fmo7/results_ace/*.json')
    cct_up = load_jsons(ROOT / 'fmo7/results_cctempo_upgrade/*.json')
    cct_bt = load_jsons(ROOT / 'fmo7/results_cctempo_bt_pareto/*.json')

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # --- Panel A: Global Error vs FLOPs Pareto on FMO7 77K (laser & E7) ---
    ax = axes[0]
    # Mode-space TNBT dt=4 (77K_laser)
    for key_t, lbl, col, mk in [
        ('plain_pin', 'TNBT plain+pin (dt=4)', '#7f8c8d', 's'),
        ('full_noW',  'TNBT full BT (dt=4)',   '#1f77b4', 'o'),
    ]:
        pts = [(w1[f'pareto_dt4_77K_laser_{key_t}_r{r}']['flops_T'],
                w1[f'pareto_dt4_77K_laser_{key_t}_r{r}']['max_rho'])
               for r in (4, 6, 8, 10, 12, 16) if f'pareto_dt4_77K_laser_{key_t}_r{r}' in w1]
        if pts:
            xs, ys = zip(*pts)
            ax.loglog(xs, ys, f'-{mk}', color=col, lw=1.8, ms=5.5, label=lbl)

    # Mode-space TNBT dt=8 full_noW (77K_laser)
    pts8 = [(w1[f'hier_77K_laser_full_noW_r{r}']['flops_T'],
             w1[f'hier_77K_laser_full_noW_r{r}']['max_rho'])
            for r in (4, 6, 8, 10) if f'hier_77K_laser_full_noW_r{r}' in w1]
    if pts8:
        xs, ys = zip(*pts8)
        ax.loglog(xs, ys, '--^', color='#2ca02c', lw=1.6, ms=5.5, label='TNBT full BT (dt=8)')

    # Temporal CCTEMPO: T206 vs CCTEMPO+BT (dt=8, 77K_laser)
    for cname, lbl, col, mk in [
        ('plain',          'Temporal T206 (SVD+trace, dt=8)', '#ff7f0e', 'D'),
        ('arm_o1_L32_d63', 'Temporal CCTEMPO+BT (ours, dt=8)', '#d62728', '*'),
    ]:
        pts = [(cct_bt[f'opt_77K_laser_dt8_{cname}_r{r}']['flops_T'],
                cct_bt[f'opt_77K_laser_dt8_{cname}_r{r}']['max_rho'])
               for r in (2, 3, 4, 5, 6, 8, 10) if f'opt_77K_laser_dt8_{cname}_r{r}' in cct_bt]
        if pts:
            xs, ys = zip(*pts)
            ax.loglog(xs, ys, f'-{mk}', color=col, lw=1.8, ms=7 if mk == '*' else 5, label=lbl)

    # DAMPF H100 Pareto (77K_laser, full 1000 fs)
    d_pts = []
    for chi in (4, 6, 8, 10, 12, 16, 20, 27):
        k = f'dampf_77K_env_chi{chi}_nb10_4_1000fs'
        if k in dampf:
            d_pts.append((dampf[k]['flops_total_T'], dampf[k]['max_rho'], chi))
    if d_pts:
        ax.loglog([p[0] for p in d_pts], [p[1] for p in d_pts], '-P', color='#8c564b', lw=1.8, ms=6.5, label='DAMPF (H100 env, chi=4..)')
        for x, y, chi in d_pts:
            ax.annotate(f'χ={chi}', (x, y), xytext=(3, 4), textcoords='offset points', fontsize=7.5, color='#8c564b')

    # Official C++ ACE (77K E7, pop err)
    a_pts = []
    for k, d in ace.items():
        if 'lor31_E7_dt8' in k or 'lor31_E7_dt4' in k:
            err = d.get('max_pop', d.get('max_pop_err'))
            fl = d.get('flops_T', d.get('flops_est_T'))
            if err and fl and err < 0.5:
                a_pts.append((fl, err, k))
    if a_pts:
        a_pts.sort()
        ax.loglog([p[0] for p in a_pts], [p[1] for p in a_pts], ':X', color='#9467bd', lw=1.5, ms=6, label='Official C++ ACE (E7 pop)')

    ax.axhline(0.01, color='k', ls=':', lw=0.9, alpha=0.5)
    ax.set_xlabel('Total Cold-Start FLOPs (TFLOPs)')
    ax.set_ylabel(r'Max Density Error $\max_t \|\rho - \rho_{\mathrm{ref}}\|_\infty$')
    ax.set_title('A. FMO7 77 K Global Accuracy–FLOPs Pareto')
    ax.grid(True, which='both', alpha=0.2)
    ax.legend(loc='lower left', frameon=True, framealpha=0.9)

    # --- Panel B: Drop-in Temporal-Comb CCTEMPO+BT vs T206 vs T196 ---
    ax = axes[1]
    # T196 plain unprotected (fullmem)
    t196_pts = [(cct_up[k]['flops_T'], cct_up[k]['max_rho'])
                for k in ('t196_plain_77K_thr1e-02_fullmem', 't196_plain_77K_thr3e-03_fullmem', 't196_plain_77K_thr1e-03_fullmem')
                if k in cct_up]
    if t196_pts:
        xs, ys = zip(*t196_pts)
        ax.loglog(xs, ys, '--v', color='#7f8c8d', lw=1.5, ms=5.5, label='T196: plain CCTEMPO (no trace pin)')

    # T206 vs CCTEMPO+BT on dt=8 and dt=4
    for dt, ls, col_p, col_b in (
        (8, '-',  '#ff7f0e', '#d62728'),
        (4, '--', '#bcbd22', '#1f77b4'),
    ):
        bt_key = 'arm_o1_L32_d63' if dt == 8 else 'arm_o1_L48_d63'
        for cname, lbl, col, mk in [
            ('plain', f'T206: SVD+trace (dt={dt})', col_p, 'D'),
            (bt_key,  f'CCTEMPO+BT (dt={dt})',      col_b, 'o'),
        ]:
            pts = [(cct_bt[f'opt_77K_laser_dt{dt}_{cname}_r{r}']['flops_T'],
                    cct_bt[f'opt_77K_laser_dt{dt}_{cname}_r{r}']['max_rho'], r)
                   for r in (2, 3, 4, 5, 6, 8, 10, 12) if f'opt_77K_laser_dt{dt}_{cname}_r{r}' in cct_bt]
            if pts:
                ax.loglog([p[0] for p in pts], [p[1] for p in pts], ls + mk, color=col, lw=1.8, ms=5.5, label=lbl)
                for x, y, r in pts:
                    if (dt == 8 and r in (4, 6, 8)) or (dt == 4 and r in (4, 6, 12)):
                        ax.annotate(f'r={r}', (x, y), xytext=(4, 3 if cname == 'plain' else -10),
                                    textcoords='offset points', fontsize=7.2, color=col)
    ax.axhline(0.01, color='k', ls=':', lw=0.9, alpha=0.5)
    ax.set_xlabel('Total Cold-Start FLOPs (TFLOPs)')
    ax.set_ylabel(r'Max Density Error $\max_t \|\rho - \rho_{\mathrm{ref}}\|_\infty$')
    ax.set_title('B. Drop-In Temporal Upgrade: T196 → T206 → CCTEMPO+BT')
    ax.grid(True, which='both', alpha=0.2)
    ax.legend(loc='lower left', frameon=True, framealpha=0.9)

    # --- Panel C: 6-Tier TNBT Hierarchy on 300K (vs converged anchor r24_dt4) ---
    ax = axes[2]
    anc_p = ROOT / 'fmo7/results_wave1/anchor_300K_laser_full_noW_r24_dt4.npz'
    if anc_p.exists():
        anc_r = np.load(anc_p)['rhos']
        tiers = [
            ('plain_nopin',     'Plain SVD (no pin)',   '#7f8c8d', 'x'),
            ('plain_pin',       'Plain SVD + trace',    '#ff7f0e', 's'),
            ('local_withW',     'Local whitening W',    '#9467bd', '^'),
            ('full_noback_noW', 'Arm BT only',          '#2ca02c', 'D'),
            ('full_noW',        'Full-tree BT (no W)',  '#1f77b4', 'o'),
            ('full_withW',      'Full-tree BT + W',     '#d62728', '*'),
        ]
        ranks = (4, 6, 8, 10, 12, 16)
        for tk, lbl, col, mk in tiers:
            ys = []
            xs = []
            for r in ranks:
                fp = ROOT / f'fmo7/results_wave1/hier_300K_laser_{tk}_r{r}.npz'
                if fp.exists():
                    xs.append(r)
                    ys.append(float(np.max(np.abs(np.load(fp)['rhos'] - anc_r))))
            if xs:
                ax.semilogy(xs, ys, f'-{mk}', color=col, lw=1.7, ms=6.5 if mk == '*' else 5, label=lbl)
    ax.set_xlabel('Comb Bond Cap $r$')
    ax.set_ylabel(r'Max Density Error vs Converged Anchor')
    ax.set_title('C. 6-Tier TNBT Hierarchy (FMO7 300 K, dt=8 fs)')
    ax.grid(True, which='both', alpha=0.2)
    ax.legend(loc='upper right', frameon=True, framealpha=0.9)

    fig.tight_layout()
    out_path = OUT / 'fig_fmo7_pareto_and_cctempo_bt.png'
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out_path}')


def plot_qd():
    w1 = load_jsons(ROOT / 'qd_superradiance/results_wave1/*.json')
    n64 = load_jsons(ROOT / 'qd_superradiance/results_wave1_n64fix/*.json')
    ace = load_jsons(ROOT / 'qd_superradiance/results_ace/*.json')

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # --- Panel A: N=12 4K Pareto vs Official C++ ACE ---
    ax = axes[0]
    ref_val = ace.get('ace_pareto_g50_n12_thr1e-06', {}).get('i_ratio_over_dicke', 0.88807)
    # ACE threshold sweep (plot thr=1e-3..3e-6 error vs converged thr=1e-6 ref; mark thr=1e-6 cost!)
    ace_pts = []
    for thr in ('1e-03', '3e-04', '1e-04', '3e-05', '1e-05', '3e-06'):
        k = f'ace_pareto_g50_n12_thr{thr}'
        if k in ace:
            val = ace[k]['i_ratio_over_dicke']
            err = abs(val - ref_val)
            ace_pts.append((ace[k]['flops_T'], err, thr))
    if ace_pts:
        ax.loglog([p[0] for p in ace_pts], [p[1] for p in ace_pts], '--X', color='#9467bd', lw=1.8, ms=6.5, label='Official C++ ACE (CCTEMPO)')
        for x, y, thr in ace_pts:
            ax.annotate(thr, (x, y), xytext=(4, 3), textcoords='offset points', fontsize=7, color='#9467bd')
    if 'ace_pareto_g50_n12_thr1e-06' in ace:
        x_ref = ace['ace_pareto_g50_n12_thr1e-06']['flops_T']
        ax.axvline(x_ref, color='#9467bd', ls=':', lw=1.2)
        ax.text(x_ref * 0.85, 0.25, f'ACE ref\nthr=1e-6\n({x_ref:.0f}T)', ha='right', fontsize=7.5, color='#9467bd')

    for mode, lbl, col, mk in [
        ('plain_pin', 'TNBT plain+pin', '#ff7f0e', 's'),
        ('full_noW',  'TNBT full BT',   '#1f77b4', 'o'),
        ('full_dg',   'TNBT Primal-Dual BT', '#d62728', '*'),
    ]:
        pts = []
        for b in (8, 12, 16, 24, 36):
            k = f'ablat_g50_n12_{mode}_b{b}'
            if k in w1:
                pts.append((w1[k]['flops_T'], abs(w1[k]['i_ratio_over_dicke'] - ref_val), b))
        if pts:
            ax.loglog([p[0] for p in pts], [p[1] for p in pts], f'-{mk}', color=col, lw=1.7, ms=7 if mk == '*' else 5, label=lbl)
    ax.set_xlabel('Total FLOPs (TFLOPs)')
    ax.set_ylabel(r'$|I^*/I_D - (I^*/I_D)_{\mathrm{ACE\,10^{-6}}}|$')
    ax.set_title(r'A. $N=12$ Waveguide QD Pareto ($T=4$ K, $1/\gamma=50$ ps)')
    ax.grid(True, which='both', alpha=0.2)
    ax.legend(loc='lower left', frameon=True, framealpha=0.9)

    # --- Panel B: Scaling N = 4..48 (CCTEMPO Fig. 4 + beyond-wall + Dicke check) ---
    ax = axes[1]
    for g, col, mk, lbl in [
        (500, '#1f77b4', 'o', r'$1/\gamma = 500$ ps (4 K)'),
        (50,  '#d62728', 's', r'$1/\gamma = 50$ ps (4 K)'),
        (5,   '#2ca02c', '^', r'$1/\gamma = 5$ ps (4 K)'),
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
                xs.append(n); ys.append(w1[tag]['i_ratio_over_dicke'])
        if xs:
            ax.plot(xs, ys, f'-{mk}', color=col, lw=1.8, ms=5.5, label=lbl)
    # Exact Dicke noph check including N=48 fixed!
    noph_pts = []
    for n, src, tag in [
        (8,  w1,  'fig4_g50_n8_noph_b24'),
        (20, w1,  'fig4_g50_n20_noph_b36'),
        (40, w1,  'beyond_g50_n40_noph_b48'),
        (48, n64, 'beyond_g50_n48_noph_b64_dt0p25'),
    ]:
        if tag in src:
            noph_pts.append((n, src[tag]['i_ratio_over_dicke']))
    if noph_pts:
        ax.plot([p[0] for p in noph_pts], [p[1] for p in noph_pts], '--D', color='k', lw=1.4, ms=5, label='No-phonon Dicke check (exact=1.0)')
    # ACE reference points
    if 'ace_fig4_g500_n4_thr1e-7' in ace:
        ax.scatter([4], [ace['ace_fig4_g500_n4_thr1e-7']['i_ratio_over_dicke']], marker='x', s=70, color='#9467bd', zorder=6, label='Official C++ ACE ref')
    if 'ace_pareto_g50_n12_thr1e-06' in ace:
        ax.scatter([12], [ace['ace_pareto_g50_n12_thr1e-06']['i_ratio_over_dicke']], marker='x', s=70, color='#9467bd', zorder=6)
    ax.axvline(20, color='gray', ls=':', lw=1.0)
    ax.text(20.6, 0.915, 'ACE wall\n($N=20$)', fontsize=7.5, color='gray')
    ax.set_xlabel('Number of Quantum Dots $N$ (Hilbert space $2^N$)')
    ax.set_ylabel(r'Peak Intensity Ratio $I^* / I_D$')
    ax.set_title(r'B. Collective Superradiance Scaling to $2^{48}$')
    ax.set_ylim(0.84, 1.02)
    ax.grid(True, alpha=0.2)
    ax.legend(loc='lower right', frameon=True, framealpha=0.9)

    # --- Panel C: Detuning N=8..40 + Exact ACE match ---
    ax = axes[2]
    for n, col, mk in ((8, '#1f77b4', 'o'), (16, '#d62728', 's'), (30, '#2ca02c', '^')):
        for ph, ls in (('4K', '-'), ('noph', '--')):
            xs, ys = [], []
            for s_val, s_tag in ((0.0, None), (0.05, 's05'), (0.10, 's10'), (0.20, 's20'), (0.40, 's40')):
                if s_tag is None:
                    k = f'fig4_g50_n{n}_full_noW_b{24 if n==8 else 32}' if (ph == '4K' and n <= 16) else (f'beyond_g50_n30_full_noW_b48' if (ph == '4K' and n == 30) else None)
                    if ph == 'noph' and n == 8:
                        k = 'fig4_g50_n8_noph_b24'
                else:
                    k = f'det_g50_n{n}_{s_tag}_{ph}'
                if k and k in w1:
                    xs.append(s_val); ys.append(w1[k]['i_ratio_over_dicke'])
            if xs:
                ax.plot(xs, ys, ls + mk, color=col, lw=1.6, ms=5, label=f'N={n} ({ph})')
    # Official ACE detuning checks on N=8 noph
    ace_det = [(0.05, 'ace_det_g50_n8_s05_noph'), (0.10, 'ace_det_g50_n8_s10_noph'), (0.20, 'ace_det_g50_n8_s20_noph')]
    ad_pts = [(s, ace[k]['i_ratio_over_dicke']) for s, k in ace_det if k in ace]
    if ad_pts:
        ax.scatter([p[0] for p in ad_pts], [p[1] for p in ad_pts], marker='x', s=75, color='#9467bd', zorder=7, label='ACE N=8 noph (74-126T)')
    ax.set_xlabel(r'Inhomogeneous Detuning $\sigma_\omega$ (meV)')
    ax.set_ylabel(r'Peak Intensity Ratio $I^* / I_D$')
    ax.set_title('C. Inhomogeneous Detuning & Exact ACE Match')
    ax.grid(True, alpha=0.2)
    ax.legend(loc='lower left', ncol=2, frameon=True, framealpha=0.9, fontsize=7.2)

    fig.tight_layout()
    out_path = OUT / 'fig_qd_superradiance_pareto.png'
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out_path}')


def plot_fmo8():
    w3 = load_jsons(ROOT / 'fmo8_411/results_wave3/*.json')
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.5))

    for idx, (prefix, title) in enumerate([
        ('fmo3', 'A. Borrelli FMO-3S (104 Unitary Modes, 800 fs)'),
        ('fmo8', 'B. Borrelli FMO-8S (411 Unitary Modes, 800 fs)'),
    ]):
        ax = axes[idx]
        for mode, lbl, col, mk in [
            ('plain_nopin', 'Fock nb=7 plain (no pin)', '#7f8c8d', 'v'),
            ('plain_pin',   'Fock nb=7 plain+pin',      '#ff7f0e', 's'),
            ('full_noW',    'Fock nb=7 full BT',        '#1f77b4', 'o'),
            ('full_dg',     'Fock nb=7 Primal-Dual BT', '#d62728', '*'),
        ]:
            pts = []
            for r in (8, 12, 16, 20, 24, 32):
                k = f'{prefix}_fock7_{mode}_r{r}'
                if k in w3:
                    pts.append((w3[k]['flops_T'], w3[k]['max_rho'], r))
            if pts:
                ax.loglog([p[0] for p in pts], [p[1] for p in pts], f'-{mk}', color=col, lw=1.8, ms=7 if mk == '*' else 5, label=lbl)
                for x, y, r in pts:
                    ax.annotate(f'r={r}', (x, y), xytext=(4, 2), textcoords='offset points', fontsize=7, color=col)
        # Also plot Bargmann full_dg where stable (FMO3)
        b_pts = [(w3[f'{prefix}_bargD6_full_dg_r{r}']['flops_T'], w3[f'{prefix}_bargD6_full_dg_r{r}']['max_rho'])
                 for r in (8, 12, 16, 20, 24, 32)
                 if f'{prefix}_bargD6_full_dg_r{r}' in w3 and w3[f'{prefix}_bargD6_full_dg_r{r}']['max_rho'] < 1.0]
        if b_pts:
            ax.loglog([p[0] for p in b_pts], [p[1] for p in b_pts], '--^', color='#2ca02c', lw=1.5, ms=5, label='Bargmann D=6 Primal-Dual BT')
        ax.set_xlabel('Total Cold-Start FLOPs (TFLOPs)')
        ax.set_ylabel(r'Max Density Error vs Exact Choi Map')
        ax.set_title(title)
        ax.grid(True, which='both', alpha=0.2)
        ax.legend(loc='lower left', frameon=True, framealpha=0.9)

    fig.tight_layout()
    out_path = OUT / 'fig_fmo8_unitary_411modes.png'
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out_path}')


if __name__ == '__main__':
    plot_fmo7()
    plot_qd()
    plot_fmo8()
