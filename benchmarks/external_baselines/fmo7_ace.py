"""Prepare and score the native ACE FMO7 s1 instance from Zenodo 16894519.

For t >= 0 the 31 occupation-coupled modes have a correlation
C(t) = Σ_j g²_j exp(-Γ_j t/2) [(n_j+1) exp(-iω_j t) + n_j exp(iω_j t)].
ACE reads its exact time-bin integrals through S0_Boson_read_K_int. Lag zero
uses a triangular integration domain. Positive lags use two disjoint bins.
The deposited temperatures determine n_j separately for each mode.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from benchmarks.external_baselines.ace_measurement import read_execution
from benchmarks.fmo7 import models
from benchmarks.runtime import provenance
from tnbt.bath import CM_TO_RAD_FS, KB_CM_PER_K


def prepare(directory, dt_fs, end_fs, threshold):
    if dt_fs <= 0 or threshold <= 0 or not np.isfinite(threshold) or not 0 < end_fs <= 1000:
        raise ValueError('Use a positive step and threshold with an endpoint in (0, 1000] fs.')
    steps = round(end_fs / dt_fs)
    if steps < 2 or not np.isclose(steps * dt_fs, end_fs, rtol=0, atol=1e-10):
        raise ValueError('The endpoint must span an integer number of at least two time steps.')
    case, _, _, _ = models.load_case(77, 's1')
    bath = case['bath']
    omega = bath['freq'] * CM_TO_RAD_FS
    damping = bath['rate'] * CM_TO_RAD_FS / 2
    hot = bath['temp'] > 0
    occupation = np.zeros_like(omega)
    occupation[hot] = 1 / np.expm1(bath['freq'][hot] / (KB_CM_PER_K * bath['temp'][hot]))
    weights = np.r_[omega**2 * bath['hr'] * (occupation + 1), omega**2 * bath['hr'] * occupation]
    poles = np.r_[damping + 1j * omega, damping - 1j * omega]
    integral = -np.expm1(-poles * dt_fs) / poles
    eta0 = weights @ ((dt_fs - integral) / poles)
    eta = np.r_[eta0, np.exp(-np.arange(steps - 1)[:, None] * dt_fs * poles) @ (weights * integral**2)]

    directory.mkdir(parents=True, exist_ok=True)
    lag_times_ps = np.arange(steps) * (dt_fs / 1000)
    np.savetxt(directory / 'influence.dat', np.column_stack((lag_times_ps, eta.real, eta.imag)), fmt='%.17g')
    h = case['hamiltonian'].copy()
    h -= np.eye(7) * np.trace(h) / 7
    h *= 1000 * CM_TO_RAD_FS   # ACE expects energies in meV, supplied below as ℏ × rad/ps.
    rho = case['rho0']
    lines = [f'te {end_fs / 1000:.17g}', f'dt {dt_fs / 1000:.17g}', f'n_mem {steps}',
             f'threshold {threshold:.17g}', 'set_precision 16', 'buffer_blocksize -1',
             'outfile density.out', 'N_sites 7', 'backbone_threshold 1e-14',
             f'S0_initial {{{rho[0, 0]:.17g}*|1><1|_2}}',
             'S0_Boson_read_K_int influence.dat', 'S0_Boson_subtract_polaron_shift false']
    lines.extend(f'S{i}_env_sameas_S 0' for i in range(1, 7))
    for ket, bra in np.ndindex(7, 7):
        lines.append(f'add_Hamiltonian {{{h[ket, bra]:.17g}*hbar*|{ket}><{bra}|_7}}')
        # ACE vectorizes each local density with the bra index varying fastest.
        indices = [0] * 7
        indices[ket] += 2
        indices[bra] += 1
        entry = ' '.join(map(str, indices))
        if (ket, bra) != (0, 0):
            lines.append(f'add_initial_coeff {entry} {rho[ket, bra]:.17g} 0')
        lines.append(f'Output_coeff {entry}')
    (directory / 'fmo7-s1.param').write_text('\n'.join(lines) + '\n')


def score(directory, cpu_model=''):
    param = (directory / 'fmo7-s1.param').read_text().splitlines()
    dt = float(next(s for s in param if s.startswith('dt ')).split()[1]) * 1000
    end = float(next(s for s in param if s.startswith('te ')).split()[1]) * 1000
    table = np.loadtxt(directory / 'density.out', ndmin=2)
    times = table[:, 0] * 1000
    if table.shape != (round(end / dt) + 1, 99) or not np.isfinite(table).all():
        raise ValueError('Expected a complete native grid and 49 finite complex density entries.')
    np.testing.assert_allclose(times, np.arange(len(times)) * dt, atol=1e-8, rtol=0)
    density = (table[:, 1::2] + 1j * table[:, 2::2]).reshape(-1, 7, 7)
    case, u, ref_t, ref = models.load_case(77, 's1')
    np.testing.assert_allclose(density[0], case['rho0'], rtol=0, atol=5e-12)
    if end < 8.:
        raise ValueError('At least one positive 8 fs scoring time is required.')
    scores = models.score_8fs(times, density, ref_t, ref, u, end_fs=end)
    scores.update(read_execution(directory, cpu_model), integration_step_fs=dt, output_step_fs=8.,
                  scoring_provenance=provenance(__file__, models.__file__, *models.case_files(77, 's1').values()),
                  input_sha256={name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                                for name in ('fmo7-s1.param', 'influence.dat')},
                  reference='10.5281/zenodo.16894519', threshold=float(
                      next(s for s in param if s.startswith('threshold ')).split()[1]))
    np.savez_compressed(directory / 'fmo7-s1.npz', times_fs=times, rho=density, scores=json.dumps(scores))
    (directory / 'fmo7-s1.json').write_text(json.dumps(scores, indent=2) + '\n')
    return scores


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_subparsers(dest='mode', required=True)
    prep = mode.add_parser('prepare')
    prep.add_argument('directory', type=Path)
    prep.add_argument('--dt-fs', type=float, required=True)
    prep.add_argument('--end-fs', type=float, default=1000.)
    prep.add_argument('--threshold', type=float, required=True)
    scoring = mode.add_parser('score')
    scoring.add_argument('directory', type=Path)
    scoring.add_argument('--cpu-model', help='Processor model from the original Slurm node.')
    args = parser.parse_args()
    if args.mode == 'prepare':
        prepare(args.directory, args.dt_fs, args.end_fs, args.threshold)
    else:
        print(json.dumps(score(args.directory, args.cpu_model), indent=2))
