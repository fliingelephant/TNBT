"""Static and time-resolved pyrazine spectra on the shared-coordinate MPS backend."""
import argparse
from hashlib import sha256
import json
import os
import resource
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import jax
import numpy as np

from tnbt.checkpoint import OpticalCheckpoint
from tnbt.vibronic import HBAR_EV_FS, VibronicHamiltonian, bond_ranks, electronic_apply, inner, product_state
from tnbt.vibronic_response import (GaussianPump, ProbeBranch, PumpHierarchy,
    detector_guides, order_statistics, paired_correlation, spectral_kernel)
from .score import first_bright_peak
from .model import (C1, C2, G, GV, SOURCES, TREE_ORDER, V, build_model,
                    primitive_dimensions)

FRAME_EV = 400.
AXES = 'xyz'
TRANSITIONS = {'S1-X1': (1, 0), 'S2-X3': (2, 2), 'S3-X3': (3, 2),
               'S0-X2': (0, 1), 'S4-X2': (4, 1)}


def numbers(value):
    """A comma list or inclusive start:stop:step sequence."""
    if ':' in value:
        lo, hi, step = map(float, value.split(':'))
        return np.arange(lo, hi + step * 1.e-7, step)
    return np.array([float(s) for s in value.split(',')])


def grid_steps(times, start, dt):
    times = np.asarray(times)
    indices = np.rint((times - start) / dt).astype(int)
    if np.any(indices < 0) or not np.allclose(start + indices * dt, times, rtol=0, atol=1.e-9):
        raise ValueError('All requested times must be on the integrator grid.')
    return indices


def write_npz(path, **arrays):
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            np.savez(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def compute_resources():
    device = jax.devices()[0]
    stats = device.memory_stats() or {}
    return dict(device_kind=str(device.device_kind), peak_device_bytes=stats.get("peak_bytes_in_use", -1),
                peak_host_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1024 if os.uname().sysname == "Linux" else 1),
                allocated_cpus=int(os.environ.get("SLURM_CPUS_PER_TASK", -1)),
                slurm_job_id=os.environ.get("SLURM_JOB_ID", ""))


def fingerprint(data):
    return sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def coordinates(args):
    modes = TREE_ORDER if args.modes == 'tree' else (
        tuple(range(1, 25)) if args.modes == 'natural' else tuple(map(int, args.modes.split(','))))
    if args.dimensions:
        dims = tuple(map(int, args.dimensions.split(',')))
        dims = dims * len(modes) if len(dims) == 1 else dims
    else:
        dims = primitive_dimensions(modes, args.grid_scale, args.dim_cap)
    return build_model(args.variant, modes=modes, dimensions=dims, temperature=args.temperature,
                       thermal_tail=args.thermal_tail)


def static_band(args, m, physical, band):
    if band == 'nedge':
        frame, lag_max = FRAME_EV, args.lag_fs
        states, energies = C1, np.arange(399., 405.5001, .01)
        dipoles = m.probe[:, :2, :1]
        resolution, lifetime = args.fwhm, args.lifetime
    else:
        frame, lag_max = args.pump_eV, args.uv_lag_fs
        states, energies = V, np.arange(3.60, 5.2501, .001)
        dipoles = m.pump[:, 1:, :1]
        resolution, lifetime = args.uv_fwhm, np.inf

    nt = int(grid_steps(lag_max, 0, args.dt))
    lag = np.arange(nt + 1) * args.dt
    key = fingerprint(dict(**physical, band=band, nt=nt, frame=frame, resolution=resolution,
                           lifetime=None if np.isinf(lifetime) else lifetime))
    output = args.output / f'static-{band}.npz'
    if output.exists():
        with np.load(output) as data:
            if str(data['fingerprint']) != key:
                raise ValueError(f'{output} belongs to different settings.')
        return
    h = VibronicHamiltonian(*m.block(states, shift=frame))
    options = dict(expansion=args.expansion, krylov=args.krylov, method=args.method)
    corr = np.zeros(nt + 1, dtype=np.complex128)
    elapsed = 0.
    for axis, mu in enumerate(dipoles):
        if not np.any(mu):
            continue
        cursor = OpticalCheckpoint(args.output / f'static-{band}-{AXES[axis]}-cursor.npz', key)
        with cursor.locked():
            saved = cursor.load(array=jax.device_put)
            if saved is None:
                start, own, previous = 0, np.zeros_like(corr), 0.
                state = product_state(mu[:, 0], m.thermal)
            else:
                start, state, own, previous = saved
                own = np.array(own, copy=True)
            tick = perf_counter()
            for k in range(start, nt + 1):
                ground = product_state(mu[:, 0], m.free_modes(lag[k]))
                own[k] = inner(ground, state)
                if k != nt:
                    state = h.step(state, args.dt, args.rank, **options)
                if (k + 1) % args.checkpoint_steps == 0 or k == nt:
                    jax.block_until_ready(state)
                    cursor.save((k + 1, state, own, previous + perf_counter() - tick))
            elapsed += previous + perf_counter() - tick
            corr += own / 3

    signal = (spectral_kernel(energies, lag, frame, fwhm_eV=resolution, lifetime_fs=lifetime) @ corr).real
    result = dict(lag_fs=lag, correlation_real=corr.real, correlation_imag=corr.imag, frame_eV=frame,
                  fwhm_eV=resolution, lifetime_fs=lifetime, fingerprint=key,
                  wall_s=elapsed, settings=json.dumps(physical), **compute_resources())
    if band == 'nedge':
        peak = first_bright_peak(energies, signal)
        result.update(raw_nedge_eV=energies, nedge_cm2=signal, raw_peak_eV=peak, shift_eV=398.7-peak)
    else:
        pulse = GaussianPump(args.pump_eV, args.pump_width, args.intensity)
        pump_band = spectral_kernel([pulse.photon_eV], lag, frame, fwhm_eV=pulse.spectral_fwhm_eV)
        result.update(uv_eV=energies, uv_cm2=signal, uv_pump_cm2=(pump_band @ corr).real.item(),
                      uv_pump_fwhm_eV=pulse.spectral_fwhm_eV)
    write_npz(output, **result)
    print(f'{band} {output} {elapsed:.3f} s', flush=True)


def pump_and_probe(args, m):
    pulse = GaussianPump(args.pump_eV, args.pump_width, 0. if args.impulsive else args.intensity,
                         not args.carrier_resolved, args.carrier_phase)
    pu = m.pump.sum(axis=0) if args.impulsive else m.pump[AXES.index(args.pump_axis)]
    pump = PumpHierarchy.from_manifolds(m.block(GV), G, V, pu, pulse)
    ground = product_state([1.], m.thermal)
    initial = (ground, None, None)
    if args.impulsive:
        excited = electronic_apply(ground, pu[1:, :1] / np.linalg.norm(pu[1:, 0]))
        initial = (ground, excited, electronic_apply(ground,np.array([[-.5]])))
    groups = {}
    for axis in args.probe_axes.split(','):
        if axis == 'scalar':
            mu = m.probe.sum(axis=0)
        elif axis in TRANSITIONS:
            valence, core = TRANSITIONS[axis]
            mu = np.zeros_like(m.probe[0])
            mu[core, valence] = m.probe[:, core, valence].sum()
        else:
            mu = m.probe[AXES.index(axis)]
        branches = {}
        for number in map(int, args.cores.split(',')):
            core = (C1, C2)[number - 1]
            moments = mu[2*(number-1):2*number]
            if np.any(moments):
                branches[number] = ProbeBranch.from_manifolds(m.block(core), moments, G, V,
                                                               pulse.photon_eV, FRAME_EV)
        if branches:
            groups[axis] = branches
    if not groups:
        raise ValueError('The selected probe component has zero dipole into the selected core manifolds.')
    return pump, initial, groups


def load_shift(args, m):
    if args.unregistered:
        return 0.
    path = (args.static_dir or args.output) / 'static-nedge.npz'
    with np.load(path) as static:
        settings = json.loads(str(static['settings']))
        surface = {'literal': 'additive', 'sala': 'additive',
                   'primary': 'replacement', 'sala_gamma': 'replacement'}
        if (surface[settings['variant']] != surface[m.variant] or
                tuple(settings['modes']) != m.modes or tuple(settings['dimensions']) != m.dimensions or
                settings['temperature'] != args.temperature or settings['thermal_tail'] != args.thermal_tail or
                float(static['fwhm_eV']) != args.fwhm or float(static['lifetime_fs']) != args.lifetime):
            raise ValueError('Static N-edge registration needs the same core surface, basis, temperature and detector.')
        return float(static['shift_eV'])


def pump_manifest(args, physical):
    # The primary and Sala-control inputs have identical valence Hamiltonians.
    valence_variant = 'sala' if args.variant == 'primary' else args.variant
    declaration = dict(physical, variant=valence_variant, axis=args.pump_axis, start_fs=args.start_fs,
                       pulse_eV=args.pump_eV, intensity=args.intensity, width=args.pump_width,
                       impulsive=args.impulsive, optical_representation='separate-orders/v1')
    if args.carrier_resolved:
        declaration.update(carrier_resolved=True, carrier_phase=args.carrier_phase)
    return declaration


def pump_snap(path, axis, i, key):
    return OpticalCheckpoint(path / f'pump-{axis}' / f'step-{i:06d}.npz', key)


def guide_read(args, manifest):
    if args.observability == 'none':
        return None, {}, ''
    path = (args.guide_dir or args.output) / f'guides-{args.pump_axis}.npz'
    payload = OpticalCheckpoint(path, fingerprint(manifest)).load(array=jax.device_put)
    if payload is None:
        raise FileNotFoundError(path)
    return payload['valence'], payload['cores'], payload['training']


def population_bounds(pump, args, steps):
    """Triangle bound on the first-order packet of the time-discrete optical pulse."""
    if args.impulsive:
        return None
    times = args.start_fs + args.dt * np.arange(steps+1)
    drive = pump.pulse.coupling(times)
    if not pump.pulse.rotating_wave:
        drive = drive * (2*np.abs(np.cos(pump.pulse.photon_eV*times/HBAR_EV_FS +
                                         pump.pulse.carrier_phase)))
    increments = .5*args.dt/HBAR_EV_FS * (drive[:-1]+drive[1:])
    return (np.linalg.norm(pump.moment,2)*np.r_[0.,np.cumsum(increments)])**2


def measure_orders(state, bounds, step):
    values = order_statistics(state,len(V))
    if not np.isfinite(values).all() or abs(values[0]-1.) > 1.e-8:
        raise FloatingPointError(f'Invalid ground norm at step {step}: {values[0]:.10g}.')
    if bounds is not None and values[1:-1].sum() > bounds[step]*(1.+1e-7)+1e-13:
        raise FloatingPointError(f'Excited population {values[1:-1].sum():.10g} exceeds '
                                 f'the finite-pump bound {bounds[step]:.10g} at step {step}.')
    return values


def prepare_pump(args, pump, initial, indices, key, guide):
    root = args.output
    axis = args.pump_axis
    cursor = OpticalCheckpoint(root / f'pump-{axis}' / 'cursor.npz', key)
    steps = set(int(t) for t in indices)
    bounds = population_bounds(pump,args,max(steps))
    with cursor.locked():
        missing = [t for t in steps if not pump_snap(root, axis, t, key).path.exists()]
        if not missing:
            return
        saved = cursor.load(array=jax.device_put)
        if saved is not None and saved[0] <= min(missing):
            k, state, elapsed = saved
        else:
            earlier = [t for t in steps if t < min(missing) and pump_snap(root, axis, t, key).path.exists()]
            k = max(earlier, default=0)
            state, elapsed = (pump_snap(root, axis, k, key).load(array=jax.device_put) if earlier else (initial, 0.))
        tick = perf_counter()
        while k <= max(missing):
            if k in steps and k in missing:
                measure_orders(state,bounds,k)
                jax.block_until_ready(state)
                pump_snap(root, axis, k, key).save((state, elapsed + perf_counter() - tick))
            if k == max(missing):
                break
            state = pump.step(state, args.start_fs + k*args.dt, args.dt, args.rank,
                              guide=guide, expansion=args.expansion, krylov=args.krylov, method=args.method)
            k += 1
            if k % args.checkpoint_steps == 0:
                jax.block_until_ready(state)
                cursor.save((k, state, elapsed + perf_counter() - tick))
        jax.block_until_ready(state)
        elapsed += perf_counter() - tick
        cursor.save((k, state, elapsed))
        write_npz(root / f'pump-{axis}-cost.npz', simulated_until_fs=args.start_fs+k*args.dt,
                  wall_s=elapsed, fingerprint=key)
        print(f'pump {axis} {k} steps {elapsed:.3f} s', flush=True)


def run_probe(args, pump, initial, branches, indices, key, vguide, cguides, shift, physical):
    """Stream one valence history through every active probe window and core pair."""
    root = args.output
    lsteps = int(grid_steps(args.lag_fs, 0., args.dt))
    lags = np.arange(lsteps + 1) * args.dt
    energies = numbers(args.energies)
    weights = spectral_kernel(energies, lags, FRAME_EV, shift_eV=shift, fwhm_eV=args.fwhm,
                              lifetime_fs=args.lifetime, bin_eV=args.bin_width)
    opts = dict(expansion=args.expansion, krylov=args.krylov, method=args.method)
    groups = {(axis, number):branch for axis,g in branches.items() for number,branch in g.items()}
    configs, files = {}, {}
    for axis, number in groups:
        name = f'{args.pump_axis}-{axis}-c{number}'
        configs[axis, number] = fingerprint(dict(physical, pump=key, name=name, lag_fs=args.lag_fs,
                            energies=energies.tolist(), shift=shift, fwhm=args.fwhm, lifetime=args.lifetime,
                            bin_width=args.bin_width))
        for index in indices:
            t = int(index)
            delay = args.start_fs + t * args.dt
            files[t, axis, number] = root / f'probe-{name}-t{delay:g}.npz'

    bounds = population_bounds(pump,args,max(indices))
    measurement_settings = dict(physical, intensity_W_cm2=args.intensity, pump_fwhm_fs=args.pump_width,
                                pump_eV=args.pump_eV, start_fs=args.start_fs, impulsive=args.impulsive,
                                rotating_wave=not args.carrier_resolved, carrier_phase_rad=(
                                    args.carrier_phase if args.carrier_resolved else 0.),
                                observability=args.observability)
    task = fingerprint(dict(components=list(configs.values()), delays=indices.tolist()))
    journal = OpticalCheckpoint(root / f'probe-{args.pump_axis}-{task[:12]}-cursor.npz', task)
    cost = root / f'probe-{args.pump_axis}-{task[:12]}-cost.npz'
    with journal.locked():
        pending = set()
        for entry,file in files.items():
            if file.exists():
                with np.load(file) as done:
                    if str(done['fingerprint']) != configs[entry[1:]]:
                        raise ValueError(f'{file} belongs to different settings.')
            else:
                pending.add(entry)
        if not pending and cost.exists():
            return
        tick = perf_counter()
        saved = journal.load(array=jax.device_put)
        if saved is None:
            step, valence, active, history, preparation = 0, initial, {}, {}, {}
            prior, nval, ncore, peak, durations = 0., 0, 0, 0, []
        else:
            step, valence, prior, nval, ncore, peak = (saved[k] for k in
                ('step','valence','wall_s','valence_steps','core_steps','peak'))
            active = {entry:v for entry,v in saved['active'].items() if entry in pending}
            history = {entry:np.array(saved['history'][entry],copy=True) for entry in active}
            durations = np.asarray(saved['durations']).tolist()
            preparation = dict(saved.get('preparation', {}))
        future = sorted({entry[0] for entry in pending if entry not in active}, reverse=True)
        if future and future[-1] < step:
            raise ValueError('A completed measurement preceding the committed cursor is missing.')
        while future or active:
            if not active and args.pump_dir is not None:
                step = future[-1]
                packet = pump_snap(args.pump_dir, args.pump_axis, step, key).load(array=jax.device_put)
                if packet is None:
                    raise ValueError(f'Missing supplied pump snapshot at {args.start_fs+step*args.dt:g} fs.')
                valence = packet[0]
            step_tick = perf_counter()
            if future and step == future[-1]:
                future.pop()
                preparation[step] = measure_orders(valence,bounds,step)
                for (axis,number), branch in groups.items():
                    entry = (step,axis,number)
                    if entry in pending:
                        active[entry] = branch.launch(valence)
                        history[entry] = np.zeros_like(lags, dtype=np.complex128)
            peak = max(peak, len(active))
            records = tuple(active)
            values = jax.device_get(tuple(paired_correlation(valence, active[entry],
                                          groups[entry[1:]]) for entry in records))
            for entry,value in zip(records,values):
                t,axis,number = entry
                history[entry][step-t] = value
                if step-t == lsteps:
                    corr = history.pop(entry)
                    delay = args.start_fs + t*args.dt
                    diagnostics = {}
                    if t in preparation:
                        orders = preparation[t]
                        diagnostics = dict(ground_norm=orders[0], excited_populations=orders[1:5],
                                           ground_order_two=orders[-1], order_two_trace=orders[1:].sum())
                        if bounds is not None:
                            diagnostics['excited_population_bound'] = bounds[t]
                    write_npz(files[entry], pump_axis=args.pump_axis, probe_axis=axis, core=number,
                        delay_fs=delay, energy_eV=energies, sigma_cm2=(weights@corr).real,
                        lag_fs=lags, correlation_real=corr.real, correlation_imag=corr.imag,
                        frame_eV=FRAME_EV, shift_eV=shift, wall_s=prior+perf_counter()-tick,
                        fwhm_eV=args.fwhm, lifetime_fs=args.lifetime, bin_eV=args.bin_width,
                        fingerprint=configs[axis,number], settings=json.dumps(measurement_settings), **diagnostics)
                    print(f'probe {args.pump_axis}/{axis}/X{number} {delay:g} fs', flush=True)
                    del active[entry]
                else:
                    active[entry] = groups[axis,number].step(active[entry], args.dt,
                                        args.rank, guide=cguides.get(axis, {}).get(number), **opts)
                    ncore += sum(s is not None for s in active[entry])
            if active or (future and args.pump_dir is None):
                valence = pump.step(valence, args.start_fs+step*args.dt, args.dt, args.rank,
                                    guide=vguide, **opts)
                nval += 1
            jax.block_until_ready((active,valence))
            durations.append(perf_counter()-step_tick)
            step += 1
            if step % args.checkpoint_steps == 0 or not (future or active):
                journal.save(dict(step=step,valence=valence,active=active,history=history,
                        wall_s=prior+perf_counter()-tick,valence_steps=nval,core_steps=ncore,
                        peak=peak,durations=np.asarray(durations),preparation=preparation))
        elapsed = prior+perf_counter()-tick
        write_npz(cost, wall_s=elapsed, fingerprint=task, n_delays=len(indices), lag_fs=args.lag_fs,
                  valence_steps=nval,core_steps=ncore,peak_active=peak,step_wall_s=durations,
                  supplied_valence=bool(args.pump_dir),components=list(configs.values()), **compute_resources())
        journal.path.unlink(missing_ok=True)
        print(f'probe work {nval} shared valence steps, {ncore} core steps, {elapsed:.3f} s', flush=True)


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('stage', choices=('static','train','pump','probe'))
    arg.add_argument('--output', type=Path, required=True)
    arg.add_argument('--variant', choices=SOURCES, default='primary')
    arg.add_argument('--temperature', type=float, default=324.15)
    arg.add_argument('--thermal-tail', type=float, default=1e-8)
    arg.add_argument('--modes', default='tree', help='tree, natural, or comma-separated operator indices')
    arg.add_argument('--dimensions', help='comma-separated dimensions in the selected mode order, or one dimension')
    arg.add_argument('--dim-cap', type=int)
    arg.add_argument('--grid-scale', type=float, default=1.)
    budget = arg.add_mutually_exclusive_group()
    budget.add_argument('--rank', type=int, default=32)
    budget.add_argument('--bond-ranks', dest='rank', type=lambda s: tuple(map(int, s.split(','))),
                        help='Comma-separated caps before successive modes, starting at the electronic bond.')
    arg.add_argument('--dt', type=float, default=.25)
    arg.add_argument('--expansion', type=int, default=4)
    arg.add_argument('--krylov', type=int, default=8)
    arg.add_argument('--method', choices=('one-site','two-site'), default='one-site')
    arg.add_argument('--checkpoint-steps', type=int, default=40)
    arg.add_argument('--band', choices=('uv','nedge','both'), default='both')
    arg.add_argument('--pump-axis', choices=('x','y','scalar'), default='y')
    arg.add_argument('--probe-axis','--probe-axes', dest='probe_axes', default='x,z')
    arg.add_argument('--core','--cores', dest='cores', default='1,2')
    arg.add_argument('--intensity', type=float, default=1.e11)
    arg.add_argument('--pump-width', type=float, default=30.)
    arg.add_argument('--pump-eV', type=float, default=1239.841984332 / 266.)
    arg.add_argument('--impulsive', action='store_true')
    arg.add_argument('--carrier-resolved', action='store_true', help='Include counter-rotating pump interactions.')
    arg.add_argument('--carrier-phase', type=float, default=0., help='Pump carrier phase in radians.')
    arg.add_argument('--start-fs', type=float, default=-80.)
    arg.add_argument('--delays', default='-40:140:10')
    arg.add_argument('--lag-fs', type=float, default=25.)
    arg.add_argument('--uv-lag-fs', type=float, default=160.)
    arg.add_argument('--uv-fwhm', type=float, default=.06,
                     help='Gaussian display FWHM in eV; pump-weighted cross section uses the pulse bandwidth.')
    arg.add_argument('--fwhm', type=float, default=.4, help='N-edge Gaussian FWHM in eV')
    arg.add_argument('--lifetime', type=float, default=8.)
    arg.add_argument('--bin-width', type=float, default=0., help='energy bin full width in eV')
    arg.add_argument('--energies', default='395.3,396.4')
    arg.add_argument('--unregistered', action='store_true')
    arg.add_argument('--static-dir', type=Path)
    arg.add_argument('--pump-dir', type=Path)
    arg.add_argument('--guide-dir', type=Path)
    arg.add_argument('--observability', choices=('none','valence','core','full'), default='none',
                     help='Apply trained cuts on the selected side of the probe correlation.')
    arg.add_argument('--pilot-rank', type=int, default=8)
    arg.add_argument('--guide-rank', type=int, default=8)
    arg.add_argument('--pilot-samples', type=int, default=6)
    arg.add_argument('--pilot-lags', type=int, default=25)
    args = arg.parse_args()
    if args.dt <= 0 or args.lag_fs <= 0 or args.checkpoint_steps < 1:
        arg.error('Use positive step, window and checkpoint spacing.')
    if args.impulsive and (args.temperature != 0 or args.start_fs != 0 or args.pump_axis != 'scalar'):
        arg.error('The literal impulsive comparison uses --temperature 0 --start-fs 0 --pump-axis scalar.')
    if args.pump_axis == 'scalar' and not args.impulsive:
        arg.error('Use a Cartesian pump axis for the finite-pulse experiment.')
    if args.stage == 'train' and (args.pilot_lags < 2 or args.pilot_samples < 1):
        arg.error('Fit a guide with at least two lag samples and one pilot sample.')
    args.output.mkdir(parents=True, exist_ok=True)
    model = coordinates(args)
    caps = bond_ranks(args.rank, len(model.modes))
    args.rank = caps[0] if len(set(caps)) == 1 else caps
    data = dict(variant=args.variant, temperature=args.temperature, thermal_tail=args.thermal_tail,
                modes=model.modes, dimensions=model.dimensions, ancillas=model.ancillas,
                omitted_thermal_mass=float(model.omitted_thermal_mass),
                rank=args.rank, dt=args.dt, expansion=args.expansion, krylov=args.krylov,
                method=args.method, solver_version=1)
    if args.stage == 'static':
        for band in ('nedge', 'uv') if args.band == 'both' else (args.band,):
            static_band(args, model, data, band)
        if args.band == 'both':
            with np.load(args.output / 'static-uv.npz') as uv, np.load(args.output / 'static-nedge.npz') as nedge:
                merged = {k: uv[k] for k in ('uv_eV','uv_cm2','uv_pump_cm2')}
                merged.update({k: nedge[k] for k in ('raw_nedge_eV','nedge_cm2','raw_peak_eV','shift_eV')})
                write_npz(args.output / 'static.npz', **merged)
        return
    data['optical_representation'] = 'separate-orders/v1'
    indices = grid_steps(numbers(args.delays), args.start_fs, args.dt)
    if len(set(indices)) != len(indices):
        arg.error('The delay list must be unique.')
    pump, initial, groups = pump_and_probe(args, model)
    declaration = pump_manifest(args, data)
    # Training and production ranks and integrator grids can differ in the same physical basis.
    guide_context = {k:v for k,v in declaration.items()
                     if k not in ('rank','dt','expansion','krylov','method','start_fs')}
    guide_context['core_model'] = args.variant
    if args.stage == 'train':
        shift = load_shift(args, model)
        path = args.output / f'guides-{args.pump_axis}.npz'
        cursor = OpticalCheckpoint(path, fingerprint(guide_context))
        energies = numbers(args.energies)
        setup = dict(context=guide_context, dt=args.dt, start=args.start_fs, delays=numbers(args.delays).tolist(),
                     lag=args.lag_fs, energies=energies.tolist(), shift=shift,
                     width=args.fwhm, lifetime=args.lifetime, samples=args.pilot_samples,
                     lag_samples=args.pilot_lags, pilot_rank=args.pilot_rank, guide_rank=args.guide_rank,
                     expansion=args.expansion, krylov=args.krylov, method=args.method,
                     channels={k:list(g) for k,g in groups.items()})
        if args.bin_width:
            setup['bin_width'] = args.bin_width
        training = fingerprint(setup)
        with cursor.locked():
            done = cursor.load()
            if done is not None:
                if done['training'] != training:
                    raise ValueError('The guide directory already contains a different training protocol.')
                return
            tick = perf_counter()
            valence, guides = detector_guides(pump, initial, {k:list(g.values()) for k,g in groups.items()},
                energies, indices, start_fs=args.start_fs, dt_fs=args.dt,
                lag_steps=int(grid_steps(args.lag_fs,0.,args.dt)), frame_eV=FRAME_EV, shift_eV=shift,
                fwhm_eV=args.fwhm, lifetime_fs=args.lifetime, bin_eV=args.bin_width, pilot_rank=args.pilot_rank,
                guide_rank=args.guide_rank, samples=args.pilot_samples, lag_samples=args.pilot_lags,
                options=dict(expansion=args.expansion, krylov=args.krylov, method=args.method))
            core_guides = {key:dict(zip(groups[key], guides[key])) for key in groups}
            jax.block_until_ready((valence, core_guides))
            elapsed = perf_counter()-tick
            cursor.save(dict(training=training, setup=json.dumps(setup), valence=valence,
                             cores=core_guides, wall_s=elapsed))
            write_npz(args.output / f'guides-{args.pump_axis}-cost.npz', wall_s=elapsed,
                      settings=json.dumps(setup), fingerprint=training, **compute_resources())
            print(f'guides {args.pump_axis} {elapsed:.3f} s', flush=True)
        return
    vguide, cguides, guidekey = guide_read(args, guide_context)
    if args.observability in ('valence','core'):
        declaration['observability'] = args.observability
        if args.observability == 'valence':
            cguides = {}
        else:
            vguide = None
    key = fingerprint(dict(declaration, training=guidekey))
    if args.stage == 'pump':
        prepare_pump(args, pump, initial, indices, key, vguide)
    else:
        if args.observability in ('full','core') and any(
                n not in cguides.get(k, {}) for k,g in groups.items() for n in g):
            raise ValueError('A selected core component has no trained detector guide.')
        run_probe(args, pump, initial, groups, indices, key, vguide, cguides, load_shift(args, model), data)


if __name__ == '__main__':
    main()
