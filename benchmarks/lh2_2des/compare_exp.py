"""Compare 27-site Rps. acidophila LH2 2DES against JPCL 2026 raw phased experimental 2DES."""
import argparse
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from tnbt import spectroscopy
from benchmarks.fmo7_2des.analyze import load_npz, merge_polarizations
from benchmarks.lh2_2des import models


def pathway_spectra(item, pad_factor=4, gamma_fs=0.0):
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


def compare_lh2(sim_w1, sim_w3, sim_t2, sim_s, exp, *, shift_cm=0.0, window=(11200.0, 12750.0)):
    lo, hi = window
    m1 = (exp['w1'] >= lo) & (exp['w1'] <= hi)
    m3 = (exp['w3'] >= lo) & (exp['w3'] <= hi)
    ew1, ew3 = exp['w1'][m1], exp['w3'][m3]
    g1, g3 = np.meshgrid(ew1 - shift_cm, ew3 - shift_cm, indexing='ij')
    pts = np.stack([g1.ravel(), g3.ravel()], axis=-1)

    sim_st, exp_st, t2_used = [], [], []
    for j, t2v in enumerate(sim_t2):
        idx_e = int(np.argmin(np.abs(exp['t2'] - t2v)))
        if abs(exp['t2'][idx_e] - t2v) > 15.0:
            continue
        se = exp['s_real'][np.ix_(m1, [idx_e], m3)][:, 0, :]
        interp = RegularGridInterpolator((sim_w1, sim_w3), sim_s[:, j, :], bounds_error=False, fill_value=0.0)
        ss = interp(pts).reshape(len(ew1), len(ew3))
        sim_st.append(ss)
        exp_st.append(se)
        t2_used.append(float(t2v))

    sim_st = np.stack(sim_st, axis=1)
    exp_st = np.stack(exp_st, axis=1)
    sim_n = sim_st / np.max(sim_st[:, 0, :])
    exp_n = exp_st / np.max(exp_st[:, 0, :])
    per_r = [float(np.corrcoef(sim_n[:, j, :].ravel(), exp_n[:, j, :].ravel())[0, 1]) for j in range(sim_n.shape[1])]
    per_rmse = [float(np.sqrt(np.mean((sim_n[:, j, :] - exp_n[:, j, :]) ** 2))) for j in range(sim_n.shape[1])]
    esa_sim = [float(np.min(sim_n[:, j, :])) for j in range(sim_n.shape[1])]
    esa_exp = [float(np.min(exp_n[:, j, :])) for j in range(sim_n.shape[1])]
    return dict(
        t2=t2_used,
        global_r=float(np.corrcoef(sim_n.ravel(), exp_n.ravel())[0, 1]),
        global_rmse=float(np.sqrt(np.mean((sim_n - exp_n) ** 2))),
        per_t2_r=per_r, per_t2_rmse=per_rmse,
        esa_sim=esa_sim, esa_exp=esa_exp,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dir', default='benchmarks/lh2_2des/results')
    p.add_argument('--temp-k', type=int, default=293)
    p.add_argument('--pol', default='AP', choices=['AP', 'MA'])
    p.add_argument('--prefix', default='lh2_293k_iso_full_a6_p')
    p.add_argument('--gamma-fs', type=float, default=0.0)
    args = p.parse_args()
    root = Path(args.dir)
    paths = sorted(root.glob(f'{args.prefix}*.npz'))
    if not paths:
        print(f'No files matching {args.prefix}*.npz in {root}')
        return
    merged = merge_polarizations(paths, pad_factor=4, gamma_fs=args.gamma_fs)
    w1, w3, parts = pathway_spectra(merged, pad_factor=4, gamma_fs=args.gamma_fs)
    exp = models.load_lh2_exp_2des(args.temp_k, pol=args.pol)
    print(f'=== LH2 27-site T={args.temp_k}K ({args.prefix}*, N={len(paths)}) vs {exp["folder"].split("/")[-1]} ===')
    s0 = parts['total'][:, 0, :]
    pm = np.unravel_index(np.argmax(s0), s0.shape)
    nm = np.unravel_index(np.argmin(s0), s0.shape)
    print(f'  Sim T2=0: max at (w1={w1[pm[0]]:.1f}, w3={w3[pm[1]]:.1f}) | ESA min={s0[nm]/s0[pm]:+.3f} at (w1={w1[nm[0]]:.1f}, w3={w3[nm[1]]:.1f})')
    r0 = compare_lh2(w1, w3, merged['t2'], parts['total'], exp, shift_cm=0.0)
    shifts = np.linspace(-80.0, 80.0, 33)
    best_sh = max(shifts, key=lambda sh: compare_lh2(w1, w3, merged['t2'], parts['total'], exp, shift_cm=sh)['global_r'])
    rb = compare_lh2(w1, w3, merged['t2'], parts['total'], exp, shift_cm=best_sh)
    print(f'  Zero-shift:       global r={r0["global_r"]:.4f} | RMSE={r0["global_rmse"]:.4f} | per_T2 r={[round(x, 4) for x in r0["per_t2_r"]]}')
    print(f'  Shift ({best_sh:+.1f} cm^-1): global r={rb["global_r"]:.4f} | RMSE={rb["global_rmse"]:.4f} | per_T2 r={[round(x, 4) for x in rb["per_t2_r"]]}')
    print(f'  ESA ratio:        sim={[round(x, 3) for x in rb["esa_sim"]]} | exp={[round(x, 3) for x in rb["esa_exp"]]}')
    scale = float(np.max(np.abs(parts['total'][:, 0, :])))
    w850 = 11650.0 if args.temp_k > 150 else 11508.0
    i800 = int(np.argmin(np.abs(w1 - 12460.0)))
    j850 = int(np.argmin(np.abs(w3 - w850)))
    j800 = int(np.argmin(np.abs(w3 - 12460.0)))
    ei800 = int(np.argmin(np.abs(exp['w1'] - 12460.0)))
    ej850 = int(np.argmin(np.abs(exp['w3'] - w850)))
    ej800 = int(np.argmin(np.abs(exp['w3'] - 12460.0)))
    escale = float(np.max(exp['s_real'][:, 0, :]))
    b800_s = [round(float(parts['total'][i800, j, j800] / scale), 3) for j in range(len(merged['t2']))]
    cp_s   = [round(float(parts['total'][i800, j, j850] / scale), 3) for j in range(len(merged['t2']))]
    b800_e = [round(float(exp['s_real'][ei800, j, ej800] / escale), 3) for j in range(len(exp['t2']))]
    cp_e   = [round(float(exp['s_real'][ei800, j, ej850] / escale), 3) for j in range(len(exp['t2']))]
    print(f'  B800 diag decay:  sim={b800_s} | exp={b800_e}')
    print(f'  B800->B850 cross: sim={cp_s} | exp={cp_e}')
    for j, t2v in enumerate(merged['t2']):
        se_p = float(np.max(parts['SE'][:, j, :])) / scale
        gsb_p = float(np.max(parts['GSB'][:, j, :])) / scale
        esa_m = float(np.min(parts['ESA'][:, j, :])) / scale
        print(f'    T2={t2v:5.0f} fs | SE={se_p:+.3f} | GSB={gsb_p:+.3f} | ESA={esa_m:+.3f}')


if __name__ == '__main__':
    main()
