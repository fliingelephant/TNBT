"""Finite-Fock purification check of localized hole transport on Huang's open chain."""
import argparse
import json
import os
from pathlib import Path
import platform
import resource
import sys
import time

import jax
import numpy as np
import scipy

from benchmarks.rubrene.huang import MEV_PER_WAVENUMBER, huang_inputs, position_observables
from benchmarks.rubrene.score_spa import score_completed
from benchmarks.runtime import measure, provenance, save_npz
from tnbt.transport import KB_MEV_K, VibronicChain, localized_populations


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sites', type=int, default=200)
    parser.add_argument('--temp', type=float, default=300., help='Temperature in kelvin.')
    parser.add_argument('--t-max-fs', type=float, default=450.)
    parser.add_argument('--dt-fs', type=float, default=1.)
    parser.add_argument('--dt-out-fs', type=float, default=1.)
    parser.add_argument('--levels', type=int, nargs=9, default=(12, 6, 4, 3, 3, 4, 3, 3, 4),
                        help='Fock dimensions in Huang Table III order. The defaults match the SPA cutoffs.')
    parser.add_argument('--arm-rank', type=int, default=12)
    parser.add_argument('--back-rank', type=int, default=16)
    parser.add_argument('--checkpoint-every', type=int, default=8, help='Integration steps between state checkpoints.')
    parser.add_argument('--checkpoint', type=Path, help='Restart file. The default is a sibling of the result.')
    parser.add_argument('--save', required=True, type=Path)
    a = parser.parse_args(argv)
    if a.sites < 2 or min(a.temp, a.t_max_fs, a.dt_fs, a.dt_out_fs) <= 0:
        parser.error('Use at least two sites and positive temperature and times.')
    if min(*a.levels, a.arm_rank, a.back_rank, a.checkpoint_every) < 1:
        parser.error('Fock dimensions, tensor ranks and checkpoint interval must be positive.')
    counts = np.array([a.t_max_fs / a.dt_out_fs, a.dt_out_fs / a.dt_fs])
    if not np.allclose(counts, np.rint(counts), rtol=0, atol=1e-9):
        parser.error('The final time must lie on the output grid and every output on an integration step.')
    if a.t_max_fs >= 350 and not np.isclose(50 / a.dt_out_fs, round(50 / a.dt_out_fs), rtol=0, atol=1e-9):
        parser.error('The output grid must include both endpoints of the 300–350 fs mobility window.')
    checkpoint = a.checkpoint or a.save.with_suffix('.checkpoint.npz')
    if checkpoint.resolve() == a.save.resolve():
        parser.error('Choose different files for the result and the evolution checkpoint.')
    if not jax.config.x64_enabled:
        raise RuntimeError('Rubrene requires x64.')

    frequency, reorganization, physical = huang_inputs(a.sites, a.temp)
    energy = frequency * MEV_PER_WAVENUMBER
    coupling = np.sqrt(frequency * reorganization) * MEV_PER_WAVENUMBER
    levels = np.asarray(a.levels, dtype=int)
    model = VibronicChain(a.sites, physical['hopping_meV'], tuple(zip(energy, coupling, levels)), periodic=False)
    site = physical['initial_site_zero_based']
    factor = physical['site2_per_fs_to_cm2_per_Vs']
    times = np.arange(round(counts[0]) + 1, dtype=np.float64) * a.dt_out_fs
    inverse_temperature = energy / (KB_MEV_K * a.temp)
    n = np.arange(levels.max())
    thermal = np.exp(-inverse_temperature[:, None] * n) * (n < levels[:, None])
    thermal /= thermal.sum(axis=1, keepdims=True)
    static_arrays = dict(frequency_cm_inv=frequency, reorganization_cm_inv=reorganization,
                         damping_cm_inv=np.zeros_like(frequency), Huang_Rhys=reorganization / frequency,
                         fock_dimensions=levels, energy_meV=energy, energy_coupling_meV=coupling,
                         initial_free_thermal_probability=thermal,
                         omitted_free_thermal_probability=np.exp(-levels * inverse_temperature))
    existed = checkpoint.exists()
    meta = dict(**provenance(), **physical,
                args=dict(vars(a), save=str(a.save), checkpoint=str(checkpoint), levels=levels.tolist()),
                temperature_K=a.temp, representation='one-hole finite-Fock purification',
                propagation_backend='host NumPy/SciPy', precision='float64/complex128', x64=True,
                population_convention='populations and unprefixed moments use raw unnormalized projector weights',
                normalization='normalized fields divide each population row by the measured squared state norm',
                checkpoint_name=checkpoint.name, checkpoint_present_on_start=existed,
                python=platform.python_version(), numpy_version=np.__version__, scipy_version=scipy.__version__,
                machine=platform.machine(), hostname=platform.node(), slurm_job=os.environ.get('SLURM_JOB_ID'),
                cpus_per_task=os.environ.get('SLURM_CPUS_PER_TASK'),
                openblas_threads=os.environ.get('OPENBLAS_NUM_THREADS'), omp_threads=os.environ.get('OMP_NUM_THREADS'))
    observed, measured_times = [], []
    start = time.perf_counter()

    def write(t, p, complete, **arrays):
        moments, scores = position_observables(t, p, site, a.dt_out_fs, factor)
        if complete:
            norm_sq = arrays['norm_squared']
            if np.any(norm_sq <= 0) or not np.isfinite(norm_sq).all():
                raise FloatingPointError('The finite-Fock state has an invalid squared norm.')
            normalized = p / norm_sq[:, None]
            normalized_moments, normalized_scores = position_observables(t, normalized, site, a.dt_out_fs, factor)
            arrays.update(normalized_populations=normalized, **{'normalized_' + k: v for k, v in normalized_moments.items()})
            scores.update(normalized_window_mobility_cm2_per_Vs=normalized_scores['window_mobility_cm2_per_Vs'],
                          max_norm_squared_drift=float(np.max(np.abs(norm_sq - 1.))),
                          max_population_sum_vs_norm_squared=float(np.max(np.abs(p.sum(axis=1) - norm_sq))))
        usage = resource.getrusage(resource.RUSAGE_SELF)
        rss = usage.ru_maxrss / (1024 ** 2 if sys.platform == 'darwin' else 1024)
        details = dict(meta, complete=complete, scores=scores, peak_rss_MiB=float(rss))
        save_npz(a.save, **static_arrays, time_fs=t, populations=p, population_sum=p.sum(axis=1),
                 **moments, **arrays,
                 meta=json.dumps(details, allow_nan=False, default=lambda value: np.asarray(value).tolist()))

    def emit(t, p):
        if p.dtype != np.float64:
            raise TypeError(f'Expected float64 population weights, got {p.dtype}.')
        index = round(t / a.dt_fs)
        if not existed:
            measured_times.append(t)
            observed.append(p.copy())
        if index % a.checkpoint_every == 0 or np.isclose(t, a.t_max_fs, rtol=0, atol=1e-9):
            if not existed and t < a.t_max_fs:
                write(np.asarray(measured_times), np.asarray(observed), False)
            print(json.dumps(dict(time_fs=t, elapsed_this_invocation_s=time.perf_counter()-start,
                                  population_sum=float(p.sum()), min_population=float(p.min()),
                                  edge_probability=float(p[0] + p[-1]))), flush=True)

    with measure() as cost:
        result = localized_populations(model, a.temp, times, initial_site=site, step_fs=a.dt_fs,
                                       arm_rank=a.arm_rank, back_rank=a.back_rank, checkpoint=checkpoint,
                                       checkpoint_every=a.checkpoint_every, emit=emit)
    p = np.asarray(result['raw_populations'])
    if p.dtype != np.float64:
        raise TypeError(f'Expected float64 population weights, got {p.dtype}.')
    t = np.asarray(result['times_fs'])
    step_wall = np.asarray(result['step_wall_s'])
    measured_steps = np.rint(t / a.dt_fs).astype(int)
    meta.update(diagnostics=result['diagnostics'], cost=cost, cost_scope='final solver invocation',
                step_wall_scope='propagation only, excluding readout and checkpoint I/O')
    write(t, p, True, norm_squared=np.asarray(result['norm_squared']), step_wall_s=step_wall,
          integration_elapsed_s=np.cumsum(step_wall)[measured_steps])
    score_completed(a.save, matched_only=True)
    print(json.dumps(dict(complete=True, last_time_fs=float(t[-1]), result=str(a.save),
                          final_norm_squared=float(result['norm_squared'][-1]),
                          median_step_wall_s=float(np.median(step_wall[1:])))), flush=True)


if __name__ == '__main__':
    main()
