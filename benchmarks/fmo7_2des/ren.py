"""Compare all six clean seven-site Ren pathways against the authors' complex time arrays."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.runtime import save_npz
from tnbt import bath, spectroscopy


DATA = Path(__file__).with_name('reference_data')


def ren_model(pade_order, *, quadrature_bins=0, cutoff_cm=16000.0):
    """Use the deposited vertical Hamiltonian, normalized dipoles and unrounded poles."""
    meta = json.loads((DATA / 'ren_model.json').read_text())
    h = (
        np.asarray(meta['system_yaml']['hamiltonian'])
        + np.eye(7) * meta['vertical_shift_per_occupied_site_cm_inverse']
    )
    frame = meta['w0_cm_inverse']
    label = {1: 'K1L3', 2: 'K2L5'}[pade_order]
    with np.load(DATA / 'ren_clean_time_controls.npz') as source:
        mu, nu, c = source['dipoles'], source['nu_' + label], source['c_' + label]
    if quadrature_bins:
        # For J/pi = 2 λ γ ν / [π(γ²+ν²)], preserve each cell's ∫J/π and ∫J/(πν).
        nu_edges = np.linspace(0.0, cutoff_cm, quadrature_bins + 1)
        lam = meta['vertical_shift_per_occupied_site_cm_inverse']
        gamma = nu[0]
        cell_lambda = (2 * lam / np.pi) * np.diff(np.arctan(nu_edges / gamma))
        cell_area = (lam * gamma / np.pi) * np.diff(np.log1p((nu_edges / gamma) ** 2))
        w = cell_area / cell_lambda
        sites = dict(
            freq=w, rate=np.zeros_like(w), hr=cell_area / w**2, temp=np.full_like(w, meta['temperature_K'])
        )
    else:
        sites = bath.RationalBath(-bath.CM_TO_RAD_FS * nu, bath.CM_TO_RAD_FS**2 * c)
    return h, mu, sites, frame, label


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pade-order', type=int, choices=(1, 2), default=2)
    parser.add_argument(
        '--quadrature-bins', type=int, default=0, help='Use a positive undamped WH Debye quadrature.'
    )
    parser.add_argument('--cutoff-cm', type=float, default=16000.0)
    parser.add_argument(
        '--dt', type=float, default=2.0, help='Propagation step in fs, dividing the native 10 fs interval.'
    )
    parser.add_argument('--t1', type=float, default=20.0)
    parser.add_argument('--t2', default='0,20')
    parser.add_argument('--t3', type=float, default=20.0)
    parser.add_argument('--degree', type=int, default=6)
    parser.add_argument('--arm-rank', type=int, default=6)
    parser.add_argument('--back-rank', type=int, default=8)
    parser.add_argument('--observability', choices=('trace_only', 'full'), default='trace_only')
    parser.add_argument(
        '--polarizations',
        nargs='+',
        choices=('parallel', 'double_crossed'),
        default=['parallel', 'double_crossed'],
    )
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    waits = np.unique(np.array(args.t2.split(','), float))
    intervals = np.r_[10.0, args.t1, args.t3, waits]
    if (
        args.dt <= 0
        or (intervals < 0).any()
        or not np.allclose(intervals / args.dt, np.rint(intervals / args.dt))
        or args.t1 % 10
        or args.t3 % 10
    ):
        parser.error('Use nonnegative times on the integration grid and coherence endpoints on the 10 fs grid.')
    if args.quadrature_bins < 0 or args.cutoff_cm <= 0:
        parser.error('Use a positive cutoff and a nonnegative quadrature size.')
    stride, n1, n3, *wait_steps = np.rint(intervals / args.dt).astype(int)
    h, mu, sites, frame, label = ren_model(
        args.pade_order, quadrature_bins=args.quadrature_bins, cutoff_cm=args.cutoff_cm
    )
    start = perf_counter()
    t1, t2, t3, pols, _ = spectroscopy.isotropic_2des(
        h,
        sites,
        mu,
        n1,
        wait_steps[-1],
        n3,
        args.dt,
        t2_save=wait_steps,
        sample_stride=stride,
        frame_freq=frame,
        basis='wh' if args.quadrature_bins else 'bargmann',
        degree=args.degree,
        arm_rank=args.arm_rank,
        back_rank=args.back_rank,
        observability=args.observability,
        polarization=tuple(args.polarizations),
    )
    wall_seconds = perf_counter() - start
    result = dict(t1=t1, t2=t2, t3=t3, w_ref=frame)
    with np.load(DATA / 'ren_clean_time_controls.npz') as src:
        ref = src['response_' + label]
        src_grid = [src['t1_fs'], src['t2_fs'], src['t3_fs']]
        sim_grid = [t1, t2, t3]
        common = [np.intersect1d(a, b, return_indices=True) for a, b in zip(sim_grid, src_grid)]
        if any(len(c[0]) == 0 for c in common):
            parser.error('The requested grid contains no published control point.')
        out_idx = np.ix_(*(v[1] for v in common))
        ref_idx = np.ix_(*(v[2] for v in common))
        origin = abs(ref[:, 0, 0, 0, 0, 0].sum() / 15)
        scores = {}
        for tag, paths in pols.items():
            weights = np.ones(3) / 15 if tag == 'parallel' else np.array([0.0, 1.0, -1.0]) / 12
            reference = np.tensordot(weights, ref, axes=1).reshape(6, *ref.shape[-3:])
            scores[tag] = {}
            for k in range(6):
                name = f'R{k+1}'
                result[tag + '_' + name] = paths[name]
                diff = paths[name][out_idx] - reference[k][ref_idx]
                scores[tag][name] = float(np.abs(diff).max() / origin)
        record = dict(
            source=json.loads(str(src['provenance']))['members'][label],
            solver_wall_seconds=wall_seconds,
            pade_order=args.pade_order,
            bath='finite-band undamped Debye' if args.quadrature_bins else 'deposited finite Padé',
            configuration={k: v for k, v in vars(args).items() if k != 'out'},
            compared_fs=[v[0].tolist() for v in common],
            max_complex_error_over_AP_SE_origin=scores,
        )
    save_npz(args.out, **result, meta=json.dumps(record))
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
