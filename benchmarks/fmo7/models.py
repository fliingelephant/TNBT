"""Lorenzoni seven-site DAMPF instances and native density-matrix scores."""
from pathlib import Path

import numpy as np


DATA = Path(__file__).with_name('reference_data')
TRAJECTORIES = {
    (77, 's1'): ('rhotel_BD_35_dt_0.5_NB_10', 'time_fs_half'),
    (300, 's1'): ('rhotel_BD_28_dt_1.0_NB_161616161614148', 'time_fs_one'),
    (77, 's4'): ('rhotel_BD_27_dt_1.0_NB_10_refined_parameters_FigS2', 'time_fs_one'),
    (77, 'e7'): ('Excited_exciton_6_rhotel_BD_27_dt_1.0_NB_10', 'time_fs_one'),
}


def load_case(temp_k, variant='s1', *, t_max_fs=1000., dt_out_fs=1.):
    """Load a matching Hamiltonian, preparation, fitted bath and untouched author array."""
    if (temp_k, variant) not in TRAJECTORIES:
        raise ValueError(f'No deposited {variant} trajectory at {temp_k} K.')
    h_file = 'hamiltonian_refined_table_s4.csv' if variant == 's4' else 'hamiltonian_table_s1.csv'
    h = np.loadtxt(DATA / h_file, delimiter=',', skiprows=1)[:, 1:]
    h -= 11000. * np.eye(len(h))
    _, u = np.linalg.eigh(h)
    # The largest-magnitude site amplitude of each real eigenvector is positive.
    u *= np.sign(u[np.argmax(np.abs(u), axis=0), np.arange(len(h))])
    if variant == 'e7':
        psi = u[:, -1]
    else:
        dipoles = np.loadtxt(DATA / 'site_dipoles.csv', delimiter=',', skiprows=1)[:, 1:]
        psi = dipoles @ [0.25, 0.85, 0.]
    rho0 = np.outer(psi, psi) / (psi @ psi)
    modes = np.loadtxt(DATA / f'pseudomodes_{temp_k}K.csv', delimiter=',', skiprows=1)
    bath = dict(zip(('freq', 'rate', 'hr', 'temp'), modes[:, 1:].T, strict=True))
    case = dict(hamiltonian=h, rho0=rho0, bath=bath, t_max=t_max_fs, dt_out=dt_out_fs)
    key, grid = TRAJECTORIES[temp_k, variant]
    with np.load(DATA / f'dampf_site_density_{temp_k}K.npz') as archive:
        return case, u, archive[grid], archive[key]


def density_observables(n=7):
    """Hilbert–Schmidt orthonormal basis of traceless Hermitian matrices."""
    operators = []
    for k in range(1, n):
        diagonal = np.zeros(n)
        diagonal[:k], diagonal[k] = 1., -k
        operators.append(np.diag(diagonal / np.sqrt(k * (k + 1))))
    for i, j in zip(*np.triu_indices(n, 1)):
        for phase in (1., 1j):
            obs = np.zeros((n, n), dtype=complex)
            obs[i, j], obs[j, i] = phase / np.sqrt(2), phase.conjugate() / np.sqrt(2)
            operators.append(obs)
    return operators


def score(times, rhos, ref_times, ref_rhos, eigenvectors):
    """Compare positive-time complex matrices at common native times, with separate t=0."""
    times, rhos = np.asarray(times), np.asarray(rhos)
    if not np.isfinite(rhos).all():
        raise FloatingPointError('Nonfinite FMO density matrix.')
    if times[0] != 0 or ref_times[0] != 0:
        raise ValueError('FMO comparison requires the preparation at time zero.')
    indices = np.rint(times / (ref_times[1] - ref_times[0])).astype(int)
    shared = (times > 0) & (indices < len(ref_times))
    shared[shared] &= np.isclose(times[shared], ref_times[indices[shared]], atol=1e-10, rtol=0)
    adj = rhos.conj().swapaxes(-2, -1)
    scores = dict(
        n_scored=int(shared.sum()),
        initial_max_error=float(np.abs(rhos[0] - ref_rhos[0] / ref_rhos[0].trace()).max()),
        archive_initial_trace=float(ref_rhos[0].trace().real),
        max_trace_error=float(np.abs(rhos.trace(axis1=-2, axis2=-1) - 1).max()),
        max_hermiticity_error=float(np.abs(rhos - adj).max()),
        min_density_eigenvalue=float(np.linalg.eigvalsh((rhos + adj) / 2).min()),
    )
    if np.any(shared):
        delta = rhos[shared] - ref_rhos[indices[shared]]
        de = eigenvectors.conj().T @ delta @ eigenvectors
        scores.update(
            last_scored_fs=float(times[shared][-1]), max_complex_error=float(np.abs(delta).max()),
            max_population_error=float(np.abs(delta.diagonal(axis1=-2, axis2=-1).real).max()),
            rms_complex_error=float(np.sqrt(np.mean(np.abs(delta)**2))),
            exciton_12_max_error=float(np.abs(de[:, 0, 1]).max()),
            exciton_36_max_error=float(np.abs(de[:, 2, 5]).max()),
        )
    return scores
