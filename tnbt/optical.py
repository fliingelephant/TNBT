"""Ordered optical interactions and finite-horizon response on opaque material states."""
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import count
from pathlib import Path
from typing import NamedTuple

import jax
import numpy as np

from tnbt.checkpoint import OpticalCheckpoint, OpticalPreparation
from tnbt.observability import build_observability, provenance, quadrature


@dataclass(frozen=True)
class Pulse:
    side: str
    raise_excitation: bool


KET_UP, KET_DOWN = Pulse('ket', True), Pulse('ket', False)
BRA_UP, BRA_DOWN = Pulse('bra', True), Pulse('bra', False)


@dataclass(frozen=True)
class Pathway:
    """A phase-matched Frenkel pathway and its terminal measurement sector."""
    pump: Pulse
    wait: Pulse
    probe: Pulse
    sign: int
    ground_wait: bool
    detector: int


PATHWAYS = {
    'R1': Pathway(BRA_UP, KET_UP, BRA_DOWN, +1, False, 0),
    'R2': Pathway(BRA_UP, BRA_DOWN, KET_UP, +1, True, 0),
    'R3': Pathway(BRA_UP, KET_UP, KET_UP, -1, False, 1),
    'R4': Pathway(KET_UP, BRA_UP, BRA_DOWN, +1, False, 0),
    'R5': Pathway(KET_UP, KET_DOWN, KET_UP, +1, True, 0),
    'R6': Pathway(KET_UP, BRA_UP, KET_UP, -1, False, 1),
}


class _Sample(NamedTuple):
    state: object
    delays: tuple = (None, None, None)
    weight: float = 1.
    path: str = ''
    readout: int = -1


def _thin(samples, count):
    """Equal-mass strata of a prefix or suffix ensemble."""
    if len(samples) <= count:
        return samples
    cumulative = np.cumsum([s.weight for s in samples])
    mass = cumulative[-1] / count
    indices = np.searchsorted(cumulative, (np.arange(count) + .5) * mass)
    indices, multiplicity = np.unique(indices, return_counts=True)
    return [samples[i]._replace(weight=float(n * mass)) for i, n in zip(indices, multiplicity)]


def stream_measurements(trajectory, observe):
    """Emit host measurements and resumable cursors for an opaque material trajectory.

    The backend supplies (step, physical state, open cursor). The experiment
    supplies observe(step, state). Complete the numerical readout before
    continuing the trajectory, so outstanding device work cannot retain states.
    """
    for step, state, cursor in trajectory:
        yield step, jax.device_get(observe(step, state)), cursor


def linear_response(material, dipole, n_steps, *, arm_rank=16, back_rank=16, observability='full',
                    bundle_rank=16, dual_arm_rank=None, dual_back_rank=None, q_samples=24,
                    dual_iters=0, backbone_bt=True, return_info=False, checkpoint=None, checkpoint_stride=32):
    """Causal dipole correlation with resumable guide trajectories and measured samples."""
    material = material.with_observability(observability)
    if n_steps < 0 or material.step_fs <= 0 or min(q_samples, checkpoint_stride) < 1:
        raise ValueError('Invalid linear optical delay grid or guide budget.')
    ranks = (arm_rank, back_rank)
    pilots = (arm_rank if dual_arm_rank is None else dual_arm_rank,
              back_rank if dual_back_rank is None else dual_back_rank)
    measure = quadrature(range(n_steps+1), q_samples)
    directory = None if checkpoint is None else Path(checkpoint)
    journal = None
    key = None
    if directory is not None:
        key = provenance('linear/v1', material.fingerprint, dipole, n_steps, ranks, pilots,
                         observability, bundle_rank, q_samples, dual_iters, backbone_bt)
        journal = OpticalCheckpoint(directory / 'linear.npz', key)
    work = OpticalPreparation(directory / 'preparation' if journal else None, key, material, checkpoint_stride)
    fitted = OpticalPreparation(directory / 'prepared' if journal else None, key, material, checkpoint_stride)
    with journal.locked() if journal else nullcontext():
        progress = journal.load(array=material.restore_array) if journal else None
        if journal and progress is None:
            journal.save(dict(done=False, resume=None))
        if progress and progress['done']:
            corr, info = np.asarray(progress['corr']), progress['info']
        else:
            source = material.apply(material.boundary(), KET_UP, dipole)
            detector = material.apply(material.boundary(adjoint=True), KET_UP, dipole)
            passes = count()

            def run_pass(adjoint, guide):
                name = f'pass-{next(passes)}'

                def train():
                    frames = work.evolve(name, detector if adjoint else source, sorted(measure), pilots,
                                         adjoint=adjoint, guide=guide['factor'] if guide else None)
                    factor = material.fit([frames[t] for t in measure], list(measure.values()), bundle_rank,
                                          backbone_bt=backbone_bt, adjoint_guide=not adjoint)
                    return dict(factor=factor, info=dict(times_fs=[t*material.step_fs for t in measure],
                                weights=list(measure.values()), pilot_ranks=list(pilots), bundle_rank=bundle_rank))

                return work.result(name, train)

            future = fitted.result('guide', lambda: build_observability(
                run_pass, observability=observability, dual_iters=dual_iters))
            work.clear()
            info = future['info']
            corr = np.empty(material.ensemble_shape + (n_steps+1,), dtype=material.dtype)
            resume = None
            if progress and progress['resume'] is not None:
                previous = np.asarray(progress['corr'])
                corr[..., :previous.shape[-1]] = previous
                resume = progress['resume']
            trajectory = material.stream(source, range(n_steps+1), ranks, guide=future.get('factor'), resume=resume)
            for t, value, cursor in stream_measurements(trajectory, lambda t, state: material.inner(detector, state)):
                if not np.isfinite(value).all():
                    raise FloatingPointError(f'Nonfinite linear absorption response at {t*material.step_fs:g} fs.')
                corr[..., t] = value
                if journal and (t == n_steps or (t+1) % checkpoint_stride == 0):
                    journal.save(dict(corr=corr[..., :t+1], done=t == n_steps, info=info,
                                      resume=None if t == n_steps else cursor))
        fitted.clear()
    times = np.arange(n_steps+1, dtype=corr.real.dtype)*material.step_fs
    result = times, corr, material.frame
    if return_info:
        return (*result, dict(info, model=material.fingerprint,
                              targets=provenance(dipole), basis=getattr(material, 'basis', None)))
    return result


def response_2des(material, sources, channels, n1, n2, n3, *, arm_rank=16, back_rank=16, bundle_rank=16,
                  dual_arm_rank=None, dual_back_rank=None, observability='full', backbone_bt=True, dual_iters=1,
                  t2_save=None, t1_save=None, t3_save=None, t2_guide=None, pathways=tuple(PATHWAYS),
                  q_samples=24, t2_pilot_samples=4, t3_pilot_samples=2, sample_stride=1, t1_batch_size=16,
                  checkpoint=None, checkpoint_stride=32, return_info=False):
    """Evaluate six third-order pathways on a material with ground and excited sectors.

    The backend implements optical kicks, supported sectors, forward/adjoint
    evolution, a free ground wait, and pairings in its physical metric. It owns
    the representation of states, functionals, and fitted guides. For on-disk
    restart, those objects and the open integrator cursor use numerical trees.
    The backend's restore_array transfers their array leaves to its device.
    A different pulse sequence can use stream_measurements directly.

    Each Pump owns a first/second operator pair. Its Readouts carry third/fourth
    operators and one signed weight per output channel and phase-matching group.
    Each distinct contributing readout has equal positive mass in the guide
    objective for its pump. All output channels use the same waiting trajectory.

    checkpoint is a directory. Preparation saves open trajectory cursors every
    checkpoint_stride integrator steps and retains the frames required by the guide or readout.
    Production commits groups of checkpoint_stride observations. Restart with the
    same experiment to continue from the last committed cursor.
    """
    material = material.with_observability(observability)
    if min(n1, n2, n3, t3_pilot_samples) < 0 or min(sample_stride, t1_batch_size, q_samples,
                                                    t2_pilot_samples, checkpoint_stride) < 1:
        raise ValueError('Invalid delay grid or sampling budget.')
    if not pathways or not set(pathways) <= PATHWAYS.keys():
        raise ValueError('Select at least one of R1 through R6.')
    channels = (channels,) if isinstance(channels, str) else tuple(channels)
    if not channels or len(set(channels)) != len(channels):
        raise ValueError('Specify distinct output channel names.')

    def select(steps, grid):
        if steps is None:
            return list(grid)
        selected = sorted(set(steps))
        if not selected or any(int(i) != i or i not in grid for i in selected):
            raise ValueError('Optical delay indices must belong to the declared grid.')
        return list(map(int, selected))

    pg = range(0, n1 + 1, sample_stride)
    dg = range(0, n3 + 1, sample_stride)
    t1, t2, t3 = select(t1_save, pg), select(t2_save, range(n2+1)), select(t3_save, dg)
    wait_index = {step: index for index, step in enumerate(t2)}
    wg = t2 if t2_guide is None else select(t2_guide, range(n2+1))
    dt = material.step_fs
    ranks = (arm_rank, back_rank)
    pilots = (arm_rank if dual_arm_rank is None else dual_arm_rank,
              back_rank if dual_back_rank is None else dual_back_rank)
    active = {p: k for k, p in PATHWAYS.items() if k in pathways and material.supports_sector(p.detector+1, p.detector)}
    families = [[p for p in active if p.ground_wait == g] for g in (False, True)]
    sectors = sorted({p.detector for p in active})
    pump_times, detect_times = quadrature(pg, q_samples), quadrature(dg, q_samples)
    wait_times = quadrature(wg, t2_pilot_samples)
    wait_interior = quadrature(range(wg[-1]+1), t2_pilot_samples)
    pump_interior = quadrature(range(n1+1), t2_pilot_samples)
    detect_interior = quadrature(range(n3+1), t3_pilot_samples+1) if t3_pilot_samples else {0: 1.}
    shape = material.ensemble_shape + (len(t1), len(t2), len(t3))
    response = {name: {k: np.zeros(shape, dtype=material.dtype) for k in pathways} for name in channels}
    reports = []

    def pilot_frames(prep, name, samples, times, axis, guide, *, adjoint=False, ground=False):
        times = sorted(times)
        if times == [0]:
            frames = {0: [s.state for s in samples]}
        elif ground:
            frames = {t: prep.result(f'{name}/wait-{t}', lambda t=t: [
                material.ground(s.state, t, adjoint=adjoint, orthogonalize=True) for s in samples]) for t in times}
        elif len(samples) == 1:
            frames = {t: [x] for t, x in prep.evolve(name, samples[0].state, times, pilots,
                                                      adjoint=adjoint, guide=guide).items()}
        else:
            packed = material.pack([s.state for s in samples])
            trajectory = prep.evolve(name, packed, times, pilots, adjoint=adjoint, guide=guide, batched=True)
            frames = {t: material.unpack(state, len(samples)) for t, state in trajectory.items()}
        return {t: [s._replace(state=x, delays=(*s.delays[:axis], t, *s.delays[axis+1:]))
                    for s, x in zip(samples, states, strict=True)] for t, states in frames.items()}

    def weighted(frames, measure):
        return [s._replace(weight=s.weight*w) for t, w in measure.items() for s in frames[t]]

    def run_source(group, source):
        first, second, readouts = source
        readouts = tuple(r._replace(weights=np.asarray(r.weights)) for r in readouts)
        if any(r.weights.shape != (len(channels), 2) or not np.isfinite(r.weights).all() for r in readouts):
            raise ValueError('Each readout needs finite (channel, rephasing/nonrephasing) weights.')

        def detector(name, sector, probe, times, guide, *, samples, save_reader):
            def collect():
                x = material.apply(material.boundary(sector, adjoint=True), KET_UP, readouts[probe].fourth)
                frames = prep.evolve(name, x, times, ranks, adjoint=True, guide=guide)
                if save_reader:
                    readers[probe, sector] = products.result(f'detector-{probe}-{sector}',
                            lambda: material.detectors([frames[t] for t in t3]))
                return {t: frames[t] for t in samples}
            # Keep only the detector quadrature for the following optical pulses.
            # The durable reader bank contains the dense observation frames.
            frames = prep.result(name, collect)
            prep.clear(name)
            return frames

        def run_pass(name, adjoint, guide):
            previous = guide or {}
            segments = {}

            def fit(samples, segment):
                if not samples:
                    return None
                weights = [s.weight for s in samples]
                if return_info or checkpoint is not None:
                    segments[segment] = dict(times_fs=[[v*dt if v is not None else None for v in s.delays]
                                                      for s in samples], weights=weights, pathways=[s.path for s in samples],
                                             readouts=[s.readout for s in samples])
                return prep.result(f'{name}/fit-{segment}', lambda: material.fit(
                    [s.state for s in samples], weights, bundle_rank, backbone_bt=backbone_bt,
                    adjoint_guide=not adjoint))

            info = dict(segments=segments, pilot_ranks=list(pilots), detector_ranks=list(ranks),
                        bundle_rank=bundle_rank, pooled_readouts=len(readouts))
            if not adjoint:
                pump = prep.evolve(f'{name}/pump', pump_seed, sorted(pump_times), pilots, guide=previous.get('pump'))
                p1 = [_Sample(pump[t], (t, None, None), w) for t, w in pump_times.items()]
                p2, incoming = [], {s: [] for s in sectors}
                for paths in families:
                    if not paths:
                        continue
                    ref = paths[0]
                    seeds = [s._replace(state=material.apply(material.dagger(s.state) if ref.pump == BRA_UP else
                                                             s.state, ref.wait, second))
                             for s in _thin(p1, t2_pilot_samples)]
                    times = wait_times.keys() if ref.ground_wait else wait_times.keys() | wait_interior.keys()
                    branch = 'ground' if ref.ground_wait else 'population'
                    frames = pilot_frames(prep, f'{name}/wait-{branch}', seeds, times, 1,
                                          previous.get('wait'), ground=ref.ground_wait)
                    for path in paths:
                        def oriented(s):
                            return s._replace(state=s.state if path.pump == ref.pump else material.dagger(s.state),
                                              path=active[path])
                        if not ref.ground_wait:
                            p2.extend(oriented(s) for s in weighted(frames, wait_interior))
                        samples = _thin([oriented(s) for s in weighted(frames, wait_times)], t2_pilot_samples)
                        for j, readout in enumerate(readouts):
                            incoming[path.detector].extend(s._replace(
                                state=material.apply(s.state, path.probe, readout.third),
                                weight=s.weight/len(readouts), readout=j) for s in samples)
                detection = {}
                for s, seeds in incoming.items():
                    df = pilot_frames(prep, f'{name}/detection-{s}', seeds, detect_interior, 2,
                                      previous.get('detection', {}).get(s))
                    detection[s] = fit(weighted(df, detect_interior), f'detection_{s+1}_{s}')
                return dict(pump=fit(p1, 'pump_1_0') if n1 else None,
                            wait=fit(p2, 'wait_1_1') if wg[-1] else None, detection=detection, info=info)

            another_forward = previous and previous['info']['remaining_passes'] > 1
            det_steps = sorted(detect_times if another_forward else set(t3) | detect_times.keys())
            det_samples, q2, pump_suffixes = {s: [] for s in sectors}, [], []
            for j, readout in enumerate(readouts):
                for s in sectors:
                    frames = detector(f'{name}/detector-{j}-{s}', s, j, det_steps,
                                      previous.get('detection', {}).get(s),
                                      samples=detect_times, save_reader=not another_forward)
                    samples = [_Sample(frames[t], (None, None, t), w/len(readouts), readout=j)
                               for t, w in detect_times.items()]
                    if another_forward:
                        det_samples[s].extend(samples)
                    del frames
                    for paths in families:
                        for pulse in dict.fromkeys(p.probe for p in paths if p.detector == s):
                            seeds = [x._replace(state=material.apply(x.state, pulse, readout.third, adjoint=True))
                                     for x in samples]
                            ground = paths[0].ground_wait
                            times = wait_times.keys() if ground else wait_times.keys() | wait_interior.keys()
                            branch = 'ground' if ground else 'population'
                            suffix_name = f'{name}/wait-{j}-{s}-{branch}-{pulse.side}-{int(pulse.raise_excitation)}'
                            suffix = pilot_frames(prep, suffix_name, _thin(seeds, t2_pilot_samples), times, 1,
                                                  previous.get('wait'), adjoint=True, ground=ground)
                            for path in (p for p in paths if p.probe == pulse and p.detector == s):
                                if not ground:
                                    q2.extend(x._replace(state=x.state if path.pump == paths[0].pump else
                                                         material.dagger(x.state, adjoint=True), path=active[path])
                                              for x in weighted(suffix, wait_interior))
                                if n1:
                                    for x in _thin(weighted(suffix, wait_times), t2_pilot_samples):
                                        src = material.apply(x.state, path.wait, second, adjoint=True)
                                        pump_suffixes.append(x._replace(
                                            state=material.dagger(src, adjoint=True) if path.pump == BRA_UP else src,
                                            path=active[path]))
            wait = fit(q2, 'wait_1_1') if wg[-1] else None
            q1 = []
            if n1:
                # Each probe has its own sample mass. The same opposite-pass guide
                # acts on all of them; the positive covariance is fitted once.
                for j in range(len(readouts)):
                    subset = [s for s in pump_suffixes if s.readout == j]
                    frames = pilot_frames(prep, f'{name}/pump-{j}', subset, pump_interior, 0,
                                          previous.get('pump'), adjoint=True)
                    q1.extend(weighted(frames, pump_interior))
            info['detector_times_fs'] = [t*dt for t in detect_times]
            detection = {s: fit(det_samples[s], f'detection_{s+1}_{s}') for s in sectors} if another_forward else {}
            return dict(pump=fit(q1, 'pump_1_0') if n1 else None,
                        wait=wait, detection=detection, info=info)

        # Fingerprint operator data, physical model, and every choice affecting the
        # trajectories. Checkpoint cadence only decides how much work a retry repeats.
        journal = directory = key = None
        if checkpoint is not None:
            key = provenance('optical-2des/v3', material.fingerprint, source, channels, (n1, n2, n3),
                             t1, t2, t3, wg, ranks, pilots, pathways, bundle_rank, observability, backbone_bt,
                             dual_iters if observability == 'full' else 0, q_samples,
                             t2_pilot_samples, t3_pilot_samples, sample_stride, t1_batch_size)
            directory = Path(checkpoint) / f'source-{group}'
            journal = OpticalCheckpoint(directory / 'cursor.npz', key)

        def accumulate(block):
            begin, stop, ids = block['begin'], block['stop'], block['wait_indices']
            for (channel, path), array in block['values'].items():
                response[channels[channel]][path][..., begin:stop, ids, :] += array

        with journal.locked() if journal else nullcontext():
            progress = journal.load(array=material.restore_array) if journal else None
            if progress is None:
                progress = dict(blocks=0, begin=0, resume=None, done=False)
                if journal:
                    journal.save(progress)
            for j in range(progress['blocks']):
                accumulate(OpticalCheckpoint(directory / f'block-{j}.npz', key).load())
            if progress['done']:
                reports.append(progress['report'])
                return

            training = OpticalCheckpoint(directory / 'training.npz', key) if journal else None
            saved = training.load(array=material.restore_array) if training else None
            prep = OpticalPreparation(directory / 'preparation' if journal else None, key, material, checkpoint_stride)
            products = OpticalPreparation(directory / 'prepared' if journal else None, key, material, checkpoint_stride)
            readers = {}
            detector_keys = [(j, s) for j in range(len(readouts)) for s in sectors]
            pump_seed = material.apply(material.boundary(), KET_UP, first)
            if saved is None:
                passes = count()
                def prepare_pass(adjoint, guide):
                    name = f'pass-{next(passes)}'
                    result = prep.result(name, lambda: run_pass(name, adjoint, guide))
                    prep.clear(name)
                    return result
                guides = build_observability(prepare_pass, observability=observability, dual_iters=dual_iters)
                if observability != 'full':
                    for j, s in detector_keys:
                        detector(f'detector-{j}-{s}', s, j, t3, None, samples=(), save_reader=True)
            else:
                guides, detector_keys = saved['guides'], saved['detector_keys']
            for j, s in detector_keys:
                if (j, s) not in readers:
                    readers[j, s] = products.result(f'detector-{j}-{s}')
            pump = products.evolve('pump', pump_seed, t1, ranks, guide=guides.get('pump'))
            if training and saved is None:
                training.save(dict(guides=guides, detector_keys=detector_keys))
            prep.clear()
            report = dict(guides['info'], model=material.fingerprint, targets=provenance(source),
                          basis=getattr(material, 'basis', None), pathways=list(active.values())) if return_info or journal else {}
            reports.append(report)
            for start in range(progress['begin'], len(t1), t1_batch_size):
                width = min(len(t1), t1_batch_size)
                delays = t1[start:start+width]
                seeds = [pump[t] for t in delays+[delays[-1]]*(width-len(delays))]
                batched = width > 1
                resume = progress['resume']
                incoming = {}
                for paths in families:
                    if paths:
                        p = paths[0]
                        states = [material.apply(material.dagger(x) if p.pump == BRA_UP else x, p.wait, second)
                                  for x in seeds]
                        incoming[p.ground_wait] = material.pack(states) if batched else states[0]

                def waiting_states():
                    ground_seed = incoming.get(True)
                    if False in incoming:
                        steps = material.stream(incoming[False], t2, ranks, guide=guides.get('wait'),
                                                batched=batched, resume=None if resume is None else resume[1])
                    else:
                        steps = ((t, None, None) for t in t2 if resume is None or t > resume[0])
                    for t, population, cursor in steps:
                        # Evaluate the free propagator at the physical delay. Chaining observed
                        # gaps would make rounding depend on the save grid.
                        ground = material.ground(ground_seed, t) if t and ground_seed is not None else ground_seed
                        yield t, (population, ground), (t, cursor)

                def observe(t, states):
                    values = {}
                    population, ground = states
                    for paths in families:
                        if not paths:
                            continue
                        ref = paths[0]
                        current = ground if ref.ground_wait else population
                        flipped = material.dagger(current) if any(p.pump != ref.pump for p in paths) else None
                        for p in paths:
                            ket = current if p.pump == ref.pump else flipped
                            for j, readout in enumerate(readouts):
                                z = material.apply(ket, p.probe, readout.third)
                                row = material.read(readers[j, p.detector], z, batched=batched)
                                values[j, active[p]] = row[..., :len(delays), :] if batched else row[..., None, :]
                    return values

                pending, ids = {}, []
                for t, values, cursor in stream_measurements(waiting_states(), observe):
                    portion = {}
                    for (j, name), row in values.items():
                        p = PATHWAYS[name]
                        if not np.isfinite(row).all():
                            raise FloatingPointError(f'Nonfinite {active[p]} response at {t*dt:g} fs.')
                        weights = readouts[j].weights[:, int(p.pump == KET_UP)]
                        for c in np.flatnonzero(weights):
                            k = (int(c), active[p])
                            value = (p.sign*weights[c])*row
                            portion[k] = value if k not in portion else portion[k]+value
                    index = wait_index[t]
                    if not journal:
                        for (c, path), row in portion.items():
                            response[channels[c]][path][..., start:start+len(delays), index, :] += row
                        continue
                    ids.append(index)
                    for k, val in portion.items():
                        pending.setdefault(k, []).append(val)
                    if len(ids) == checkpoint_stride or t == t2[-1]:
                        block = dict(begin=start, stop=start+len(delays), wait_indices=ids,
                                     values={k: np.stack(v, axis=-2) for k, v in pending.items()})
                        OpticalCheckpoint(directory / f'block-{progress["blocks"]}.npz', key).save(block)
                        accumulate(block)
                        end = t == t2[-1]
                        progress = dict(blocks=progress['blocks']+1, begin=start+len(delays) if end else start,
                                        resume=None if end else cursor, done=end and start+len(delays) == len(t1),
                                        report=report)
                        journal.save(progress)
                        pending, ids = {}, []
    if active:
        for group, source in enumerate(sources):
            run_source(group, source)
    real_dtype = np.empty((), dtype=material.dtype).real.dtype
    grid = tuple(np.asarray(t, dtype=real_dtype)*dt for t in (t1, t2, t3))
    result = (*grid, response, material.frame)
    return (*result, reports) if return_info else result
