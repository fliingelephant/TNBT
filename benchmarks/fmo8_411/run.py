"""Borrelli & Takahashi (2026) 8-site 411-mode FMO @ 300 K benchmark (Zenodo 19855478).

Compares tnbt (full-tree BT + TDVP+CBE + shadow observables) directly against
the full Choi-matrix reference trajectories (800 fs, dt=1 fs) for both the
3-site sanity case (FMO-3S-R130) and the full 8-site 411-mode benchmark
(FMO-8S-R220).
"""
import argparse
import json
import time
import zipfile
from pathlib import Path

import jax
import numpy as np

jax.config.update('jax_enable_x64', True)

import tnbt


def load_borrelli_case(zip_path, variant='FMO-8S-R220'):
    """Load (case_dict, choi_J, ref_pop_site1) directly from SM-Choi-TFD.zip."""
    with zipfile.ZipFile(zip_path) as zf:
        prefix = f'SM-Choi-TFD/{variant}'
        h = np.loadtxt(zf.open(f'{prefix}/Hsys.txt'), dtype=np.float64)
        n_sites = h.shape[0]
        # Note: FMO-8S-R220/SD-FMO-SUBA-Tc800.txt has a label typo 'C[5,5]=1.0' for op6
        # (identically numbered as 'op6' in FMO-8S-R220-SD/SD-FMO-SUBA-Tc800.txt,
        # verified directly against site-6 dephasing in choi.map).
        sd_name = ('SD-3D-FMO-SUBA-Tc800.txt' if variant.startswith('FMO-3S')
                   else 'SD-FMO-SUBA-Tc800.txt')
        sd_path = (f'SM-Choi-TFD/FMO-8S-R220-SD/{sd_name}'
                   if variant == 'FMO-8S-R220' else f'{prefix}/{sd_name}')
        rows = [line.split() for line in zf.read(sd_path).decode().splitlines() if line.strip()]
        site_modes = [[] for _ in range(n_sites)]
        for w_str, g_str, lbl in rows:
            site_idx = int(lbl.replace('op', '')) - 1
            w = float(w_str)
            c = float(g_str) / np.sqrt(2.0)  # Paper Eq. (20): (g_k / sqrt(2)) (b^\dagger + b)
            site_modes[site_idx].append((w, c))

        baths = []
        for modes in site_modes:
            ws = np.array([m[0] for m in modes], dtype=np.float64)
            cs = np.array([m[1] for m in modes], dtype=np.float64)
            baths.append(dict(
                freq=ws,
                rate=np.zeros_like(ws),
                hr=(cs / ws) ** 2,
                temp=np.zeros_like(ws),  # TFD already embeds T=300 K via +/- freq & g(beta)
            ))

        raw_choi = zf.read(f'{prefix}/data/choi.map')
        choi = np.frombuffer(raw_choi, dtype=np.complex128).reshape(
            n_sites, n_sites, n_sites, n_sites, -1, order='F',
        )
    t_max = float(choi.shape[-1] - 1)
    rho0 = np.zeros((n_sites, n_sites), dtype=np.complex128)
    rho0[0, 0] = 1.0
    case = dict(hamiltonian=h, rho0=rho0, bath=baths, dt_out=1.0, t_max=t_max)
    return case, choi


def ref_trajectory(choi, rho0):
    """Apply Borrelli Choi tensor J[ia, is, ja, js, t] to initial density matrix rho0."""
    return np.einsum('ijklt,ik->tjl', choi, rho0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--zip', default='/tmp/SM-Choi-TFD.zip')
    parser.add_argument('--variant', default='FMO-8S-R220', choices=['FMO-3S-R130', 'FMO-8S-R220'])
    parser.add_argument('--step-fs', type=float, default=4.0)
    parser.add_argument('--degree', type=int, default=6)
    parser.add_argument('--arm-rank', type=int, default=12)
    parser.add_argument('--back-rank', type=int, default=12)
    parser.add_argument('--metric', default='full', choices=['plain', 'local', 'full'])
    parser.add_argument('--backbone-bt', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--observables', type=int, default=2)
    parser.add_argument('--max-lags', type=int, default=75)
    parser.add_argument('--stop-tol', type=float, default=2e-3)
    parser.add_argument('--dual-arm-rank', type=int, default=6)
    parser.add_argument('--dual-back-rank', type=int, default=6)
    parser.add_argument('--bundle-rank', type=int, default=16)
    parser.add_argument('--init-site', type=int, default=1)
    parser.add_argument('--save', default='')
    args = parser.parse_args()

    case, choi = load_borrelli_case(args.zip, args.variant)
    n_sites = case['hamiltonian'].shape[0]
    rho0 = np.zeros((n_sites, n_sites), dtype=np.complex128)
    rho0[args.init_site - 1, args.init_site - 1] = 1.0
    case['rho0'] = rho0
    ref = ref_trajectory(choi, rho0)

    mode_counts = [len(b['freq']) for b in case['bath']]
    print(f'Variant: {args.variant} (N={n_sites}, modes={sum(mode_counts)} {mode_counts}, t_max={case["t_max"]:.0f} fs)', flush=True)

    t0 = time.perf_counter()
    times, rhos, info = tnbt.solve(
        case,
        step_fs=args.step_fs,
        degree=args.degree,
        arm_rank=args.arm_rank,
        back_rank=args.back_rank,
        metric=args.metric,
        backbone_bt=args.backbone_bt,
        observables=args.observables,
        max_lags=args.max_lags,
        stop_tol=args.stop_tol,
        dual_arm_rank=args.dual_arm_rank,
        dual_back_rank=args.dual_back_rank,
        bundle_rank=args.bundle_rank,
        backbone_bundle_rank=args.bundle_rank,
    )
    wall = time.perf_counter() - t0

    diff = np.abs(rhos - ref)
    pop_diff = np.abs(np.diagonal(rhos, axis1=1, axis2=2).real - np.diagonal(ref, axis1=1, axis2=2).real)
    tr_err = float(np.max(np.abs(np.trace(rhos, axis1=1, axis2=2) - 1.0)))
    ref_tr_err = float(np.max(np.abs(np.trace(ref, axis1=1, axis2=2) - 1.0)))

    print(f'Done in {wall:.1f} s | lags={info.get("lags_used")}', flush=True)
    print(f'  full rho  max|err| = {float(np.max(diff)):.5f}  (rms = {float(np.sqrt(np.mean(diff**2))):.5f})', flush=True)
    print(f'  pop only  max|err| = {float(np.max(pop_diff)):.5f}  (t=800 fs max = {float(np.max(pop_diff[-1])):.5f})', flush=True)
    print(f'  trace err tnbt     = {tr_err:.2e}  (Borrelli Choi ref = {ref_tr_err:.2e})', flush=True)
    print('  t=800 fs pop tnbt :', np.round(np.diag(rhos[-1]).real, 4), flush=True)
    print('  t=800 fs pop ref  :', np.round(np.diag(ref[-1]).real, 4), flush=True)

    if args.save:
        out = Path(args.save)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, times=times, rhos=rhos, ref=ref, info=json.dumps(info))


if __name__ == '__main__':
    main()
