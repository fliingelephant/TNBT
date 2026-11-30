"""Localized hole on the open, nine-mode Rubrene chain of Huang et al. (2026)."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import platform
import resource
import sys
import time

import jax
import jaxlib
import numpy as np
from scipy.constants import Boltzmann, c, electron_volt, h

from benchmarks.runtime import guide_times, measure, provenance, save_npz
from tnbt import solve
from tnbt.checkpoint import Checkpoint
from tnbt.bath import KB_CM_PER_K
from tnbt.tn import comb_1ex


DATA = Path(__file__).with_name('data')
SPACING_ANGSTROM = 7.19
HOPPING_MEV = 83.
MEV_PER_WAVENUMBER = h * c / electron_volt * 1e5


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sites', type=int, default=200)
    parser.add_argument('--temp', type=float, default=300., help='Temperature in kelvin.')
    parser.add_argument('--t-max-fs', type=float, default=450.)
    parser.add_argument('--dt-fs', type=float, default=1.)
    parser.add_argument('--dt-out-fs', type=float, default=1.)
    parser.add_argument('--basis', choices=('bargmann', 'wh', 'fock'), default='bargmann')
    parser.add_argument('--degree', type=int, default=6)
    parser.add_argument('--arm-rank', type=int, default=12)
    parser.add_argument('--back-rank', type=int, default=16)
    parser.add_argument('--propagator', choices=('tdvp', 'tebd'), default='tdvp',
                        help='Electronic integrator inside the electron–phonon Strang split.')
    parser.add_argument('--electronic-substeps', type=int, default=1,
                        help='Electronic substeps per backbone interval.')
    parser.add_argument('--observability', choices=('none', 'trace_only', 'full'), default='trace_only')
    parser.add_argument('--guide-horizon-fs', type=float, default=32., help='Maximum pilot duration.')
    parser.add_argument('--guide-samples', type=int, default=9)
    parser.add_argument('--dual-arm-rank', type=int, default=6)
    parser.add_argument('--dual-back-rank', type=int, default=6)
    parser.add_argument('--bundle-rank', type=int, default=16)
    parser.add_argument('--backbone-bundle-rank', type=int, default=16)
    parser.add_argument('--dual-iters', type=int, default=0)
    parser.add_argument('--k-exp', type=int, default=2)
    parser.add_argument('--krylov-dim', type=int, default=6)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--checkpoint-every', type=int, default=25,
                        help='Output samples between atomic observation saves. Zero disables partial saves.')
    parser.add_argument('--restart-dir', type=Path, help='Directory for the fitted guide and resumable evolution cursor.')
    parser.add_argument('--save', required=True, help='Destination NPZ.')
    a = parser.parse_args(argv)
    if a.sites < 2 or a.temp <= 0 or min(a.t_max_fs, a.dt_fs, a.dt_out_fs) <= 0:
        parser.error('Use at least two sites and positive temperature and times.')
    if a.electronic_substeps < 1:
        parser.error('At least one electronic substep is required.')
    if not np.isclose(a.t_max_fs / a.dt_out_fs, round(a.t_max_fs / a.dt_out_fs), rtol=0, atol=1e-9):
        parser.error('The final time must lie on the output grid.')
    if a.t_max_fs >= 350 and not np.isclose(50 / a.dt_out_fs, round(50 / a.dt_out_fs), rtol=0, atol=1e-9):
        parser.error('The output grid must include both endpoints of the 300–350 fs mobility window.')
    if a.checkpoint_every < 0 or a.guide_horizon_fs < 0 or a.guide_samples < 0:
        parser.error('The checkpoint interval, guide duration and sample count must be nonnegative.')
    if a.restart_dir is not None and not a.checkpoint_every:
        parser.error('A restart directory requires a positive checkpoint interval.')
    if not jax.config.x64_enabled:
        raise RuntimeError('Rubrene requires JAX x64.')

    modes = np.genfromtxt(DATA / 'huang2026_tableIII_modes.csv', delimiter=',', names=True)
    frequency = modes['frequency_cm_inv']
    reorganization = modes['reorganization_cm_inv']
    bath = dict(freq=frequency, rate=np.zeros_like(frequency), hr=reorganization / frequency,
                temp=np.full_like(frequency, a.temp))
    hopping = HOPPING_MEV / MEV_PER_WAVENUMBER
    hamiltonian = np.diag(np.full(a.sites - 1, hopping), 1)
    hamiltonian += hamiltonian.T.copy()
    initial_site = (a.sites - 1) // 2
    rho0 = np.zeros((a.sites, a.sites), dtype=np.complex128)
    rho0[initial_site, initial_site] = 1.
    case = dict(hamiltonian=hamiltonian, rho0=rho0, bath=bath, dt_out=a.dt_out_fs, t_max=a.t_max_fs)
    x = np.arange(a.sites, dtype=np.float64) - initial_site
    x2 = x ** 2
    # e a²/(2 k_B T), with site²/fs converted to cm²/(V s).
    mobility_factor = (SPACING_ANGSTROM * 1e-8) ** 2 / (2 * a.temp * Boltzmann / electron_volt * 1e-15)

    targets, pilot = None, {}
    if a.observability == 'full':
        targets = []
        for values in (x, x2):
            centered = values - np.mean(values)
            targets.append(centered / np.linalg.norm(centered))
        pilot['guide_times_fs'] = guide_times(min(a.t_max_fs, a.guide_horizon_fs), a.dt_fs, a.guide_samples)

    electronic = {}
    electronic_settings = dict(method=a.propagator, substeps=a.electronic_substeps)
    if a.propagator == 'tebd':
        electronic_settings['slack'] = 2
        electronic = dict(propagator=comb_1ex.make_tebd_propagator(hamiltonian, n_substeps=a.electronic_substeps, slack=2),
                          propagator_id=electronic_settings)
    else:
        electronic_settings.update(k_exp=a.k_exp, krylov_dim=a.krylov_dim)
        if a.electronic_substeps > 1:
            electronic = dict(propagator=comb_1ex.make_tdvp_propagator(
                hamiltonian, n_substeps=a.electronic_substeps, k_exp=a.k_exp, krylov_dim=a.krylov_dim),
                propagator_id=electronic_settings)

    reference = np.genfromtxt(DATA / 'rubrene_model_mobility.csv', delimiter=',', names=True)
    matching = reference[reference['temperature_K'] == a.temp]['Huang2026_SPA_R1']
    source_mu = float(matching[0]) if len(matching) else None
    device = jax.devices()[0]
    meta = dict(**provenance(), args=dict(vars(a), restart_dir=str(a.restart_dir) if a.restart_dir else None), source='arXiv:2609.28318, SI Tables III–IV and section V.B',
                model='one hole, open chain, independent undamped site-local quantum oscillators',
                preparation='localized site projector times free thermal phonons',
                electronic_integrator=electronic_settings, bath_input='huang2026_tableIII_modes.csv', initial_site_zero_based=initial_site,
                hopping_meV=HOPPING_MEV, spacing_angstrom=SPACING_ANGSTROM,
                reorganization_sum_cm_inv=float(reorganization.sum()),
                thermal_force_variance_cm_inv_squared=float(np.sum(
                    reorganization * frequency / np.tanh(frequency / (2 * KB_CM_PER_K * a.temp)))),
                site2_per_fs_to_cm2_per_Vs=mobility_factor, spa_R1_reference_cm2_per_Vs=source_mu,
                guide_targets=['traceless unit Hilbert-Schmidt position', 'traceless unit Hilbert-Schmidt squared position'] if targets else [],
                x64=jax.config.x64_enabled, density_dtype='complex128', numpy_version=np.__version__,
                jaxlib_version=jaxlib.__version__, python=platform.python_version(), machine=platform.machine(),
                hostname=platform.node(), slurm_job=os.environ.get('SLURM_JOB_ID'), backend=device.platform)

    times, elapsed, populations, energy, hermiticity = [], [], [], [], []
    eig_times, eig_min = [], []
    history = (times, elapsed, populations, energy, hermiticity, eig_times, eig_min)
    started = time.perf_counter()

    def save(complete):
        t = np.asarray(times)
        p = np.asarray(populations)
        mean, second = p @ x, p @ x2
        variance = second - mean ** 2
        edge = p[:, 0] + p[:, -1]
        widths = min(initial_site, a.sites - 1 - initial_site)
        mirror = np.abs(p[:, initial_site-widths:initial_site][:, ::-1]
                        - p[:, initial_site+1:initial_site+widths+1])
        windows = {}
        for left in range(0, int(t[-1]), 50):
            right = left + 50
            i, j = np.rint(np.array([left, right]) / a.dt_out_fs).astype(int)
            if j >= len(t) or not np.allclose(t[[i, j]], [left, right], rtol=0, atol=1e-9):
                continue
            windows[f'{left}-{right}'] = dict(
                mu_second_moment=float((second[j] - second[i]) * mobility_factor / 50),
                mu_centered=float((variance[j] - variance[i]) * mobility_factor / 50))
        scores = dict(max_trace_error=float(np.max(np.abs(p.sum(axis=1) - 1))),
                      max_hermiticity_error=max(hermiticity), min_population=float(p.min()),
                      max_negative_population_mass=float(-np.minimum(p, 0).sum(axis=1).min()),
                      min_sampled_density_eigenvalue=min(eig_min), max_edge_population=float(edge.max()),
                      max_mirror_asymmetry=float(mirror.max(initial=0.)), window_mobility_cm2_per_Vs=windows)
        usage = resource.getrusage(resource.RUSAGE_SELF)
        rss = usage.ru_maxrss / (1024 ** 2 if sys.platform == 'darwin' else 1024)
        mem = device.memory_stats() or {}
        details = dict(meta, complete=complete, scores=scores, elapsed_s=elapsed[-1],
                       peak_rss_MiB=float(rss), device_peak_bytes_in_use=mem.get('peak_bytes_in_use'))
        save_npz(a.save, time_fs=t, populations=p, mean_position_sites=mean, second_moment_sites2=second,
                 variance_sites2=variance, edge_probability=edge, electronic_energy_cm_inv=np.asarray(energy),
                 min_eigenvalue_times_fs=np.asarray(eig_times), min_density_eigenvalue=np.asarray(eig_min),
                 Huang_Rhys=bath['hr'], damping_cm_inv=bath['rate'],
                 elapsed_s=np.asarray(elapsed), frequency_cm_inv=frequency, reorganization_cm_inv=reorganization,
                 meta=json.dumps(details, allow_nan=False, default=lambda v: np.asarray(v).tolist()))
        print(json.dumps(dict(time_fs=times[-1], elapsed_s=elapsed[-1], complete=complete,
                              second_moment_sites2=float(second[-1]), trace_error=scores['max_trace_error'],
                              peak_rss_MiB=rss, mu_300_350=windows.get('300-350'))), flush=True)

    def emit(t, rho):
        density = np.asarray(rho)
        if density.dtype != np.complex128:
            raise RuntimeError(f'Expected complex128, got {density.dtype}.')
        times.append(t)
        elapsed.append(time.perf_counter() - started)
        populations.append(density.diagonal().real.copy())
        energy.append(float(2 * hopping * np.trace(density, offset=1).real))
        hermiticity.append(float(np.max(np.abs(density - density.conj().T))))
        if np.isclose(t / 50, round(t / 50), rtol=0, atol=1e-10) or np.isclose(t, a.t_max_fs, rtol=0, atol=1e-9):
            eig_times.append(t)
            eig_min.append(float(np.linalg.eigvalsh((density + density.conj().T) / 2)[0]))
        if a.checkpoint_every and (len(times) - 1) % a.checkpoint_every == 0 and t < a.t_max_fs:
            save(False)

    journal = Checkpoint(a.restart_dir / 'cursor.npz', 'rubrene-localized/observations-v1') if a.restart_dir else None
    with journal.locked() if journal else nullcontext():
        stored = journal.load(array=jax.device_put) if journal else None
        resume = None
        guide_saved = False
        attempts = []
        if stored:
            resume = stored['cursor']
            resume['guide'] = Checkpoint(a.restart_dir / 'guide.npz', resume['fingerprint']).load(array=jax.device_put)
            if resume['guide'] is None:
                raise FileNotFoundError(a.restart_dir / 'guide.npz')
            for values, prefix in zip(history, stored['history'], strict=True):
                values.extend(np.asarray(prefix))
            started -= float(elapsed[-1])
            guide_saved = True
            attempts = stored['attempts']
        attempts.append(dict(slurm_job=meta['slurm_job'], hostname=meta['hostname'], device=meta['device'],
                             previous_samples=len(times)))
        meta['attempts'] = attempts

        def commit(cursor):
            nonlocal guide_saved
            guide = cursor['guide']
            if not guide_saved:
                Checkpoint(a.restart_dir / 'guide.npz', cursor['fingerprint']).save(guide)
                guide_saved = True
            progress = {key: value for key, value in cursor.items() if key != 'guide'}
            journal.save(dict(cursor=progress, history=tuple(np.asarray(values) for values in history), attempts=attempts))

        with measure() as cost:
            info = solve(case, emit=emit, step_fs=a.dt_fs, degree=a.degree, basis=a.basis,
                         arm_rank=a.arm_rank, back_rank=a.back_rank, observability=a.observability,
                         observables=targets, dual_iters=a.dual_iters, seed=a.seed, stop_tol=0.,
                         dual_arm_rank=a.dual_arm_rank, dual_back_rank=a.dual_back_rank,
                         bundle_rank=a.bundle_rank, backbone_bundle_rank=a.backbone_bundle_rank,
                         k_exp=a.k_exp, krylov_dim=a.krylov_dim, resume=resume, checkpoint=commit if journal else None,
                         checkpoint_stride=a.checkpoint_every, **electronic, **pilot)
        meta.update(info=info, cost=cost, cost_scope='final solver invocation')
        save(True)


if __name__ == '__main__':
    main()
