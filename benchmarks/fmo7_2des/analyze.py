"""Analyze and summarize 3-layer FMO7 2DES benchmark results."""
import argparse
import json
from pathlib import Path

import numpy as np

from tnbt import spectroscopy
from benchmarks.fmo7_2des import models


def load_npz(path):
    d = np.load(path, allow_pickle=False)
    res = {k: d[k] for k in ('R1', 'R2', 'R3', 'R4', 'R5', 'R6') if k in d}
    meta = json.loads(str(d['meta']))
    return dict(
        t1=d['t1'], t2=d['t2'], t3=d['t3'], w1=d['w1'], w3=d['w3'],
        s_abs=d['s_abs'], w_ref=float(d['w_ref']), responses=res, meta=meta,
    )


def merge_polarizations(paths, pad_factor=4, gamma_fs=0.0):
    items = [load_npz(p) for p in paths]
    ref0 = items[0]
    w = 1.0 / len(items)
    res = {k: sum(it['responses'][k] * w for it in items) for k in ref0['responses']}
    w1, w3, s_abs, _, _ = spectroscopy.spectrum_2des(
        ref0['t1'], ref0['t3'], res, w_ref=ref0['w_ref'], pad_factor=pad_factor, gamma_fs=gamma_fs,
    )
    return dict(
        t1=ref0['t1'], t2=ref0['t2'], t3=ref0['t3'], w1=w1, w3=w3, s_abs=s_abs,
        w_ref=ref0['w_ref'], responses=res, meta=[it['meta'] for it in items],
    )


def compare(ref_item, test_item, window=None):
    sliced = {}
    resliced = False
    r_err = 0.0
    for k in ref_item['responses']:
        a, b = test_item['responses'][k], ref_item['responses'][k]
        if a.shape != b.shape and a.shape[1] == b.shape[1]:
            s1 = max(1, (a.shape[0] - 1) // max(1, b.shape[0] - 1))
            s3 = max(1, (a.shape[2] - 1) // max(1, b.shape[2] - 1))
            if a[::s1, :, ::s3].shape == b.shape:
                a = a[::s1, :, ::s3]
                resliced = True
        sliced[k] = a
        r_err = max(r_err, float(np.max(np.abs(a - b))))
    if resliced or test_item['s_abs'].shape != ref_item['s_abs'].shape:
        pad = max(1, ref_item['s_abs'].shape[0] // max(1, ref_item['t1'].size))
        _, _, s_test, _, _ = spectroscopy.spectrum_2des(
            ref_item['t1'], ref_item['t3'], sliced, w_ref=ref_item['w_ref'], pad_factor=pad,
        )
    else:
        s_test = test_item['s_abs']
    m = models.spectrum_metrics(ref_item['w1'], ref_item['w3'], s_test, ref_item['s_abs'], window=window)
    r_scale = max(float(np.max(np.abs(ref_item['responses'][k]))) for k in ref_item['responses'])
    m['rel_time_err'] = r_err / r_scale
    return m


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dir', default='benchmarks/fmo7_2des/results')
    args = p.parse_args()
    root = Path(args.dir)

    def show_group(title, ref_name, test_names, window=None):
        ref_p = root / f'{ref_name}.npz'
        if not ref_p.exists():
            return
        ref = load_npz(ref_p)
        print(f'\n=== {title} (ref={ref_name}) ===')
        print(f'{"name":24s} | {"RMSE":8s} | {"max_S":8s} | {"rel_R":8s} | {"flops_T":8s} | {"wall_s":7s}')
        print('-' * 76)
        for name in test_names:
            tp = root / f'{name}.npz'
            if not tp.exists():
                continue
            it = load_npz(tp)
            c = compare(ref, it, window=window)
            fl = it['meta'].get('flops_T')
            fl_s = f'{fl:8.3f}' if fl is not None else '     n/a'
            print(f'{name:24s} | {c["rmse"]:8.5f} | {c["max_abs"]:8.5f} | {c["rel_time_err"]:8.5f} | '
                  f'{fl_s} | {it["meta"]["wall_s"]:7.1f}')

    show_group(
        'Layer 1a: Lieberherr 2025 Biexciton Debye (300 K)',
        'l1a_heom_k2',
        ['l1a_heom_k0_term', 'l1a_heom_k0_noterm',
         'l1a_tnbt_plain_a4', 'l1a_tnbt_plain_a8', 'l1a_tnbt_plain_a16',
         'l1a_tnbt_full_a4', 'l1a_tnbt_full_a8', 'l1a_tnbt_full_a16',
         'l1a_tnbt_pd_a4', 'l1a_tnbt_pd_a8'],
        window=(-800.0, 800.0),
    )
    show_group(
        'Layer 1b: Exact 1-to-1 7-site FMO 1-mode Thermal Brownian (pol 0)',
        'l1b_heom_L4_p0',
        ['l1b_tnbt_p0_plain_b8', 'l1b_tnbt_p0_full_b8', 'l1b_tnbt_p0_b16'],
        window=(12000.0, 12800.0),
    )
    show_group(
        'Layer 1b: Exact 1-to-1 7-site FMO 1-mode Thermal Brownian (all 10 pols)',
        'l1b_heom_L3_all',
        ['l1b_tnbt_all_b12'],
        window=(12000.0, 12800.0),
    )
    show_group(
        'Layer 1c: Lieberherr 2025 7-site FMO Debye HEOM self-convergence',
        'l1c_heom_L5_term',
        ['l1c_heom_L4_term'],
        window=(12000.0, 12800.0),
    )
    show_group(
        'Layer 1c: 7-site FMO Debye TNBT vs exact HEOM (pol 0)',
        'l1c_heom_L5_p0',
        ['l1c_tnbt_plain_a6_p0', 'l1c_tnbt_plain_a8_p0', 'l1c_tnbt_plain_a12_p0',
         'l1c_tnbt_full_a6_p0', 'l1c_tnbt_full_a8_p0', 'l1c_tnbt_full_a12_p0', 'l1c_tnbt_full_a16_p0',
         'l1c_tnbt_pd_a4_p0', 'l1c_tnbt_pd_a6_p0', 'l1c_tnbt_pd_a8_p0'],
        window=(12000.0, 12800.0),
    )
    for label_10, prefix_10 in [
        ('asym-BT a8', 'l1c_tnbt_full_a8_p'),
        ('Primal-Dual BT a4', 'l1c_tnbt_pd_a4_p'),
    ]:
        p_shards = [root / f'{prefix_10}{i}.npz' for i in range(10)]
        if all(p.exists() for p in p_shards) and (root / 'l1c_heom_L5_term.npz').exists():
            merged = merge_polarizations(p_shards)
            ref = load_npz(root / 'l1c_heom_L5_term.npz')
            c = compare(ref, merged, window=(12000.0, 12800.0))
            fl_tot = sum(m.get('flops_T', 0.0) for m in merged['meta'])
            print(f'\n=== Layer 1c: Full 10-Pol Isotropic 7-site FMO Debye TNBT({label_10}) vs HEOM(L5) ===')
            print(f'RMSE = {c["rmse"]:.5f} | max_S = {c["max_abs"]:.5f} | rel_R = {c["rel_time_err"]:.5f} | tot_flops = {fl_tot:.1f} T | per_t2 = {[round(x, 5) for x in c["per_t2_rmse"]]}')
    show_group(
        'Layer 2: 2-site FMO Dimer @ 77 K (full 31-Lorentzian bath, pol 0)',
        'l2_ref_a24_b16_D6',
        ['l2_ref_a24_b16_D8', 'l2_ref_a20_dt2', 'l2_ref_pd_a16',
         'l2_plain_a4', 'l2_plain_a6', 'l2_plain_a8', 'l2_plain_a12', 'l2_plain_a16',
         'l2_full_a4', 'l2_full_a6', 'l2_full_a8', 'l2_full_a12', 'l2_full_a16',
         'l2_pd_a4', 'l2_pd_a6', 'l2_pd_a8', 'l2_pd_a12'],
        window=(12100.0, 12850.0),
    )
    show_group(
        'Layer 3 Pilot: Full 7-site FMO @ 77 K (31-Lorentzian bath, pol 0)',
        'l3_pilot_full_a12',
        ['l3_pilot_plain_a8', 'l3_pilot_full_a8',
         'l3_pilot_pd_a4', 'l3_pilot_pd_a6', 'l3_pilot_pd_a8'],
        window=(12000.0, 12850.0),
    )
    show_group(
        'Layer 3 Production (T2 up to 600 fs): Full 7-site FMO @ 77 K (pol 0)',
        'l3_conv_full_a12_p0',
        ['l3_conv_plain_a8_p0', 'l3_iso_full_a8_p0', 'l3_conv_pd_a8_p0', 'l3_conv_full_dt2_p0'],
        window=(12000.0, 12850.0),
    )


if __name__ == '__main__':
    main()
