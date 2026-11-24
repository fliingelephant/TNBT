"""Analyze 1D Damped Holstein mobility results vs Mitric PRB 2026 & Jankovic JCP 2023 HEOM."""
import argparse
import json
import zipfile
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / 'external_data'


def load_mitric_fig1(g_str, zip_path=DATA_DIR / 'organic_transport_2026.zip'):
    with zipfile.ZipFile(zip_path) as z:
        dt = np.loadtxt(z.open(f'Zenodo_data/Fig_1/Fig1_Dt_gamma_over_omega0_{g_str}.txt'))
        mu = np.loadtxt(z.open(f'Zenodo_data/Fig_1/Fig1_muw_gamma_over_omega0_{g_str}.txt'))
    return dt, mu


def load_jankovic_regime(reg, zip_path=DATA_DIR / 'holstein_heom.zip'):
    with zipfile.ZipFile(zip_path) as z:
        for cand in [f'final_data_holstein/{reg}/j_j_real_time.txt',
                     f'final_data_holstein/{reg}/{reg.replace("Regime", "")}.2/j_j_real_time.txt']:
            if cand in z.namelist():
                cjj = np.loadtxt(z.open(cand))
                dc = np.loadtxt(z.open(f'final_data_holstein/{reg}/diffusion_constant.txt'))
                return cjj, dc
    raise FileNotFoundError(reg)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dir', default='benchmarks/holstein_mobility/results')
    args = p.parse_args()
    root = Path(args.dir)
    files = sorted(root.glob('*.npz'))
    if not files:
        print('No results found.')
        return

    print(f'{"name":30s} | {"N":>2s} | {"g/w0":>4s} | {"<He>":>7s} | {"C(0)":>6s} | {"Dmax":>6s} | {"Dend":>6s} | {"mu(0)":>6s} | {"flops_T":>7s} | {"wall_s":>6s}')
    print('-' * 112)
    items = {}
    for fp in files:
        d = np.load(fp, allow_pickle=False)
        m = json.loads(str(d['meta']))
        items[fp.stem] = (d, m)
        fl = m.get('flops_T')
        fl_s = f'{fl:7.3f}' if fl is not None else '    n/a'
        print(f'{fp.stem:30s} | {m["n_sites"]:2d} | {m["gamma_over_w0"]:4.2f} | '
              f'{m["he_eq"]:7.4f} | {m["c0"]:6.4f} | {m["d_max"]:6.4f} | {m["d_end"]:6.4f} | '
              f'{m["mu_dc"]:6.4f} | {fl_s} | {m["wall_s"]:6.1f}')

    # Fair Pareto comparison on Quantum Regime (w0=1, lam_h=0.5, g/w0=0.25, T=1.0) vs full_a16 (or full_a12)
    ref_name = 'q_w1_lh05_g025_full_a16' if 'q_w1_lh05_g025_full_a16' in items else 'q_w1_lh05_g025_full_a12'
    if ref_name in items:
        d_ref, m_ref = items[ref_name]
        print(f'\n=== Fair BT Pareto on Quantum Holstein (w0=1, lam_h=0.5, g/w0=0.25, T=1, ref={ref_name}) ===')
        print(f'{"name":28s} | {"<He>":>7s} | {"D_end":>7s} | {"D_rmse":>8s} | {"rel_D":>7s} | {"flops_T":>7s}')
        print('-' * 80)
        for nm in [
            'q_w1_lh05_g025_plain_a4', 'q_w1_lh05_g025_plain_a8',
            'q_w1_lh05_g025_local_a4', 'q_w1_lh05_g025_local_a8', 'q_w1_lh05_g025_local_a12',
            'q_w1_lh05_g025_full_a4', 'q_w1_lh05_g025_full_a8', 'q_w1_lh05_g025_full_a12',
            'q_w1_lh05_g025_N21_a8',
        ]:
            if nm not in items:
                continue
            d, m = items[nm]
            rmse = float(np.sqrt(np.mean((d['d_t'] - d_ref['d_t']) ** 2)))
            rel = rmse / float(np.max(np.abs(d_ref['d_t'])))
            fl = m.get('flops_T', 0.0)
            print(f'{nm:28s} | {m["he_eq"]:7.4f} | {m["d_end"]:7.4f} | {rmse:8.4f} | {100*rel:6.2f}% | {fl:7.3f}')

    # Compare Mitric 2026 Fig 1 damped Holstein series (w0=1/3, lam_h=0.5, T=1.0)
    print('\n=== Comparison vs Mitric PRB 2026 Fig 1 (w0=1/3, lam_h=0.5, T=1.0) ===')
    for g_str, g_val in [('0.05', 0.05), ('0.15', 0.15), ('0.25', 0.25), ('0.5', 0.5), ('0.8', 0.8), ('1.7', 1.7)]:
        dt_ref, mu_ref = load_mitric_fig1(g_str)
        for name, (d, m) in items.items():
            if abs(m['w0'] - 1.0 / 3.0) < 0.01 and abs(m['lam_h'] - 0.5) < 0.01 and abs(m['gamma_over_w0'] - g_val) < 0.01:
                t = d['times']
                dt_interp = np.interp(t, dt_ref[:, 0], dt_ref[:, 1])
                rmse_d = float(np.sqrt(np.mean((d['d_t'] - dt_interp) ** 2)))
                rel_d = rmse_d / float(np.max(dt_interp))
                print(f'  {name:28s} vs Mitric(g/w0={g_str:4s}): D_rmse={rmse_d:.4f} ({100*rel_d:.2f}%) | '
                      f'Dmax={m["d_max"]:.4f}/{dt_ref[:,1].max():.4f} | Dend={m["d_end"]:.4f}/{np.interp(t[-1], dt_ref[:,0], dt_ref[:,1]):.4f}')


if __name__ == '__main__':
    main()
