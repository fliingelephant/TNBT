"""Compare Layer 3 7-site 31-Lorentzian 77 K FMO 2DES against Higgins et al. PNAS 2021 experiment."""
import argparse
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from tnbt import gaussian, spectroscopy
from benchmarks.fmo7_2des.analyze import load_npz, merge_polarizations


def pathway_spectra(item, pad_factor=4, gamma_fs=0.0):
    """Decompose absorptive 2DES into SE (R1+R4), GSB (R2+R5), ESA (R3+R6)."""
    res = item['responses']
    out = {}
    for label, keys in [('total', ('R1', 'R2', 'R3', 'R4', 'R5', 'R6')),
                        ('SE', ('R1', 'R4')), ('GSB', ('R2', 'R5')), ('ESA', ('R3', 'R6'))]:
        sub = {k: res[k] for k in keys if k in res}
        w1, w3, s, _, _ = spectroscopy.spectrum_2des(
            item['t1'], item['t3'], sub, w_ref=item['w_ref'], pad_factor=pad_factor, gamma_fs=gamma_fs,
        )
        out[label] = s
    return w1, w3, out


def load_higgins(path):
    d = np.load(path)
    w_r = d['freqR'] / gaussian.CM_TO_RAD_FS  # 407 pts (detection/probe axis)
    w_1 = d['wvec'] / gaussian.CM_TO_RAD_FS   # 112 pts (excitation/pump axis)
    t2 = d['newT']
    # Transpose to (w1=pump, t2, w3=probe) matching TNBT convention
    s_real = np.transpose(d['avedata_real'], (1, 2, 0))
    return dict(w1=w_1, w3=w_r, t2=t2, s_real=s_real, linabs_nm=d['linabs_nm'], linabs_od=d['linabs_od'])


def eval_against_exp(sim_w1, sim_w3, sim_t2, sim_s, exp, *, shift_cm=0.0, window=(12000.0, 12800.0)):
    lo, hi = window
    m1 = (exp['w1'] >= lo) & (exp['w1'] <= hi)
    m3 = (exp['w3'] >= lo) & (exp['w3'] <= hi)
    ew1, ew3 = exp['w1'][m1], exp['w3'][m3]
    g1, g3 = np.meshgrid(ew1 - shift_cm, ew3 - shift_cm, indexing='ij')
    pts = np.stack([g1.ravel(), g3.ravel()], axis=-1)

    corrs, rmses, esa_sim, esa_exp = [], [], [], []
    sim_stack, exp_stack = [], []
    for j, t2_val in enumerate(sim_t2):
        idx_e = int(np.argmin(np.abs(exp['t2'] - t2_val)))
        if abs(exp['t2'][idx_e] - t2_val) > 5.1:
            continue
        se = exp['s_real'][np.ix_(m1, [idx_e], m3)][:, 0, :]
        interp = RegularGridInterpolator((sim_w1, sim_w3), sim_s[:, j, :], bounds_error=False, fill_value=0.0)
        ss = interp(pts).reshape(len(ew1), len(ew3))
        # Normalize each map by its positive max at T2=0 (overall scale is arbitrary in 2DES)
        sim_stack.append(ss)
        exp_stack.append(se)

    sim_stack = np.stack(sim_stack, axis=1)
    exp_stack = np.stack(exp_stack, axis=1)
    # Match global positive amplitude at T2=0
    sim_norm = sim_stack / np.max(sim_stack[:, 0, :])
    exp_norm = exp_stack / np.max(exp_stack[:, 0, :])
    for j in range(sim_norm.shape[1]):
        a, b = sim_norm[:, j, :].ravel(), exp_norm[:, j, :].ravel()
        r = float(np.corrcoef(a, b)[0, 1])
        rmse = float(np.sqrt(np.mean((a - b) ** 2)))
        corrs.append(r)
        rmses.append(rmse)
        esa_sim.append(float(np.min(sim_norm[:, j, :])))
        esa_exp.append(float(np.min(exp_norm[:, j, :])))
    global_r = float(np.corrcoef(sim_norm.ravel(), exp_norm.ravel())[0, 1])
    global_rmse = float(np.sqrt(np.mean((sim_norm - exp_norm) ** 2)))
    return dict(
        global_r=global_r, global_rmse=global_rmse,
        per_t2_r=corrs, per_t2_rmse=rmses,
        esa_ratio_sim=esa_sim, esa_ratio_exp=esa_exp,
        ew1=ew1, ew3=ew3, sim_norm=sim_norm, exp_norm=exp_norm,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dir', default='benchmarks/fmo7_2des/results')
    p.add_argument('--exp', default='benchmarks/fmo7_2des/data/higgins2021_wt_red.npz')
    p.add_argument('--gamma-fs', type=float, default=0.0)
    args = p.parse_args()
    root = Path(args.dir)
    exp = load_higgins(args.exp)

    # Verify experimental diagonal & ESA peak locations at T2=0, 600 fs
    idx0 = int(np.argmin(np.abs(exp['t2'] - 0.0)))
    idx600 = int(np.argmin(np.abs(exp['t2'] - 600.0)))
    e0 = exp['s_real'][:, idx0, :]
    e600 = exp['s_real'][:, idx600, :]
    p0 = np.unravel_index(np.argmax(e0), e0.shape)
    m0 = np.unravel_index(np.argmin(e0), e0.shape)
    p600 = np.unravel_index(np.argmax(e600), e600.shape)
    print(f'=== Higgins 2021 WT Reduced 77 K Experiment ===')
    print(f'  T2=0 fs:   max={e0[p0]:+.3f} at (w1={exp["w1"][p0[0]]:.1f}, w3={exp["w3"][p0[1]]:.1f}) cm^-1 | '
          f'min(ESA)={e0[m0]:+.3f} at (w1={exp["w1"][m0[0]]:.1f}, w3={exp["w3"][m0[1]]:.1f}) cm^-1')
    print(f'  T2=600 fs: max={e600[p600]:+.3f} at (w1={exp["w1"][p600[0]]:.1f}, w3={exp["w3"][p600[1]]:.1f}) cm^-1')
    # Check lower-right cross-peak growth vs upper-left to confirm axis orientation
    # Lower-right (w1 > w3, e.g. w1=12400, w3=12150) should grow with T2 for downhill energy transfer!
    i_hi = int(np.argmin(np.abs(exp['w1'] - 12420)))
    j_lo = int(np.argmin(np.abs(exp['w3'] - 12140)))
    i_lo = int(np.argmin(np.abs(exp['w1'] - 12140)))
    j_hi = int(np.argmin(np.abs(exp['w3'] - 12420)))
    print(f'  Axis check (downhill cross-peak (12420,12140)): T2=0 -> {e0[i_hi, j_lo]:+.3f}, T2=600 -> {e600[i_hi, j_lo]:+.3f}')
    print(f'  Axis check (uphill   cross-peak (12140,12420)): T2=0 -> {e0[i_lo, j_hi]:+.3f}, T2=600 -> {e600[i_lo, j_hi]:+.3f}')

    for label, pattern in [
        ('Layer 3 FMO7 Disorder-Free 10-Pol Isotropic (full_a8)', [root / f'l3_iso_full_a8_p{i}.npz' for i in range(10)]),
        ('Layer 3 FMO7 Static-Disorder Ensemble (Higgins FWHM)', sorted(root.glob('l3_dis_s*.npz'))),
        ('Layer 3 FMO8 Higgins WT Disorder-Free 10-Pol (pd_a4)', [root / f'l3_fmo8_pd_a4_p{i}.npz' for i in range(10)]),
        ('Layer 3 FMO8 Higgins WT Static-Disorder Ensemble', sorted(root.glob('l3_fmo8_dis_s*.npz'))),
    ]:
        paths = [x for x in pattern if x.exists()]
        if not paths:
            continue
        merged = merge_polarizations(paths, pad_factor=4, gamma_fs=args.gamma_fs)
        w1, w3, parts = pathway_spectra(merged, pad_factor=4, gamma_fs=args.gamma_fs)
        print(f'\n=== {label} (N={len(paths)}, gamma_fs={args.gamma_fs}) ===')
        s0 = parts['total'][:, 0, :]
        q0 = np.unravel_index(np.argmax(s0), s0.shape)
        r0 = np.unravel_index(np.argmin(s0), s0.shape)
        print(f'  Sim T2=0: max at (w1={w1[q0[0]]:.1f}, w3={w3[q0[1]]:.1f}) | '
              f'min(ESA)={s0[r0]/s0[q0]:+.3f} at (w1={w1[r0[0]]:.1f}, w3={w3[r0[1]]:.1f})')
        # Exact analytical 31L reorganization shift (+232.1 cm^-1) & intramolecular-only (+197.1 cm^-1)
        res_lam = eval_against_exp(w1, w3, merged['t2'], parts['total'], exp, shift_cm=232.12)
        res_vib = eval_against_exp(w1, w3, merged['t2'], parts['total'], exp, shift_cm=197.12)
        shifts = np.linspace(150.0, 260.0, 45)
        best = max((eval_against_exp(w1, w3, merged['t2'], parts['total'], exp, shift_cm=sh)['global_r'], sh) for sh in shifts)
        res_b = eval_against_exp(w1, w3, merged['t2'], parts['total'], exp, shift_cm=best[1])
        print(f'  Exact +lam_31L (+232.1 cm^-1): global r={res_lam["global_r"]:.4f} | RMSE={res_lam["global_rmse"]:.4f} | per_T2 r={[round(x, 4) for x in res_lam["per_t2_r"]]}')
        print(f'  Exact +lam_vib (+197.1 cm^-1): global r={res_vib["global_r"]:.4f} | RMSE={res_vib["global_rmse"]:.4f} | per_T2 r={[round(x, 4) for x in res_vib["per_t2_r"]]}')
        print(f'  Best shift ({best[1]:+.1f} cm^-1):     global r={res_b["global_r"]:.4f} | RMSE={res_b["global_rmse"]:.4f} | per_T2 r={[round(x, 4) for x in res_b["per_t2_r"]]}')
        print(f'  ESA min/max ratio:             sim={[round(x, 3) for x in res_b["esa_ratio_sim"]]} | exp={[round(x, 3) for x in res_b["esa_ratio_exp"]]}')

        # Pathway decomposition (SE / GSB / ESA amplitudes & cancellation!)
        scale = float(np.max(np.abs(parts['total'][:, 0, :])))
        print('  Pathway decomposition (normalized to max|Total(T2=0)|):')
        for j, t2v in enumerate(merged['t2']):
            se_p = float(np.max(parts['SE'][:, j, :])) / scale
            gsb_p = float(np.max(parts['GSB'][:, j, :])) / scale
            esa_m = float(np.min(parts['ESA'][:, j, :])) / scale
            tot_p = float(np.max(parts['total'][:, j, :])) / scale
            tot_m = float(np.min(parts['total'][:, j, :])) / scale
            print(f'    T2={t2v:5.0f} fs | SE_max={se_p:+.3f} | GSB_max={gsb_p:+.3f} | ESA_min={esa_m:+.3f} | Total=[{tot_m:+.3f}, {tot_p:+.3f}]')


if __name__ == '__main__':
    main()
