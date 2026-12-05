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
from tnbt.optical_memory import ReaderBank, pilot_batch_limit, release_host_memory
from tnbt.tn.comb import to_host as _host_tree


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


_SECTORS = ((1, 0), (1, 1), (2, 1))


def _thin(samples, count):
    """Closed-endpoint mass-preserving strata of a prefix or suffix ensemble."""
    if len(samples) <= count:
        return samples
    cumulative = np.cumsum([s.weight for s in samples])
    total = float(cumulative[-1])
    if count == 1:
        index = int(np.searchsorted(cumulative, 0.5 * total))
        return [samples[min(index, len(samples) - 1)]._replace(weight=total)]
    targets = np.linspace(0., total, count)
    indices = np.searchsorted(cumulative, targets, side='left')
    indices[0] = np.searchsorted(cumulative, 0., side='right')
    indices = np.minimum(indices, len(samples) - 1)
    step = total / (count - 1)
    masses = np.full(count, step)
    masses[0] = masses[-1] = 0.5 * step
    pooled = {}
    for i, m in zip(indices.tolist(), masses.tolist()):
        pooled[i] = pooled.get(i, 0.) + m
    return [samples[i]._replace(weight=w) for i, w in pooled.items()]


def stream_measurements(trajectory, observe):
    """Emit host measurements and resumable cursors for an opaque material trajectory.

    The backend supplies (step, physical state, open cursor). The experiment
    supplies observe(step, state). Complete the numerical readout before
    continuing the trajectory, so outstanding device work cannot retain states.
    """
    for step, state, cursor in trajectory:
        measured = jax.device_get(observe(step, state))
        state = None
        yield step, measured, cursor
        measured = cursor = None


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
            resume = progress.pop('resume', None) if progress else None
            if resume is not None:
                previous = np.asarray(progress['corr'])
                corr[..., :previous.shape[-1]] = previous
            trajectory = material.stream(source, range(n_steps+1), ranks, guide=future.get('factor'), resume=resume)
            del resume
            for t, value, cursor in stream_measurements(trajectory, lambda t, state: material.inner(detector, state)):
                if not np.isfinite(value).all():
                    raise FloatingPointError(f'Nonfinite linear absorption response at {t*material.step_fs:g} fs.')
                corr[..., t] = value
                if journal and (t == n_steps or (t+1) % checkpoint_stride == 0):
                    journal.save(dict(corr=corr[..., :t+1], done=t == n_steps, info=info,
                                      resume=None if t == n_steps else cursor))
                cursor = None
        fitted.clear()
    times = np.arange(n_steps+1, dtype=corr.real.dtype)*material.step_fs
    result = times, corr, material.frame
    if return_info:
        return (*result, dict(info, model=material.fingerprint,
                              targets=provenance(dipole), basis=getattr(material, 'basis', None)))
    return result


def response_2des(material, sources, channels, n1, n2, n3, *, arm_rank=16, back_rank=16, bundle_rank=16,
                  dual_arm_rank=None, dual_back_rank=None, sector_ranks=None, dual_sector_ranks=None,
                  observability='full', backbone_bt=True, dual_iters=1,
                  t2_save=None, t1_save=None, t3_save=None, t2_guide=None, pathways=tuple(PATHWAYS),
                  q_samples=24, t2_pilot_samples=4, t3_pilot_samples=2, sample_stride=1, t1_batch_size=16,
                  checkpoint=None, checkpoint_stride=32, keep_prepared=False, return_info=False,
                  t2_stage_stride=None, stop_at_t2=None, stop_check=None,
                  on_stage=None, on_progress=None, diagnostics=None):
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
    same experiment to continue from the last committed cursor. Completed sources clear
    disposable prepared detector banks, pump frames, and training guides unless keep_prepared=True.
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
    default_ranks = (arm_rank, back_rank)
    default_pilots = (arm_rank if dual_arm_rank is None else dual_arm_rank,
                      back_rank if dual_back_rank is None else dual_back_rank)
    if min(*default_ranks, *default_pilots, bundle_rank) < 1:
        raise ValueError('Optical arm, backbone, and bundle ranks must be positive.')

    def resolve_sector_ranks(overrides, fallback):
        resolved = {sec: fallback(sec) for sec in _SECTORS}
        if overrides is not None:
            for sec, pair in overrides.items():
                if (sec not in resolved or not isinstance(pair, (tuple, list)) or len(pair) != 2
                        or min(pair) < 1 or any(int(v) != v for v in pair)):
                    raise ValueError(f'Invalid sector rank override {sec!r}: {pair!r}.')
                resolved[sec] = (int(pair[0]), int(pair[1]))
        return resolved

    ranks = resolve_sector_ranks(sector_ranks, lambda _: default_ranks)
    pilots = resolve_sector_ranks(
        dual_sector_ranks,
        lambda sec: (ranks[sec][0] if dual_arm_rank is None else dual_arm_rank,
                     ranks[sec][1] if dual_back_rank is None else dual_back_rank),
    )
    custom_ranks = any(v != default_ranks for v in ranks.values()) or any(v != default_pilots for v in pilots.values())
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

    on_gpu = jax.default_backend() == 'gpu' and hasattr(material, 'prep')

    def _to_host(tree):
        return _host_tree(tree) if on_gpu else tree

    def _stage_host(samples, times_list):
        return on_gpu and bool(samples) and times_list != [0]

    def pilot_frames(prep, name, samples, times, axis, guide, sector_rank, *,
                     adjoint=False, ground=False, stage_host=False):
        times = sorted(times)
        host = stage_host and _stage_host(samples, times)

        def run_batch(tag, batch):
            batched = len(batch) > 1
            seed = material.pack([s.state for s in batch]) if batched else batch[0].state
            raw = prep.evolve(tag, seed, times, sector_rank, adjoint=adjoint, guide=guide, batched=batched,
                              stage_host=host)
            del seed
            if not batched:
                return {t: [_to_host(state) if host else state] for t, state in raw.items()}
            out = {}
            for t in list(raw):
                state = raw.pop(t)
                items = material.unpack(state, len(batch))
                out[t] = [_to_host(x) for x in items] if host else items
                del state, items
            return out

        if times == [0]:
            frames = {0: [s.state for s in samples]}
        elif ground:
            frames = {t: prep.result(f'{name}/wait-{t}', lambda t=t: [
                _to_host(material.ground(s.state, t, adjoint=adjoint, orthogonalize=True))
                if host else material.ground(s.state, t, adjoint=adjoint, orthogonalize=True)
                for s in samples], stage_host=host) for t in times}
        else:
            # Bucket GPU pilot seeds by bond-dimension class so rare high-bond double-kicked
            # seeds (e.g. t2=0 bond=106) do not force all other trajectories onto wide shapes.
            max_bond_fn = getattr(material, 'state_max_bond', None)
            target_back = sector_rank[1]
            buckets = {}
            if on_gpu and len(samples) > 1 and max_bond_fn is not None:
                for pos, s in enumerate(samples):
                    mb = max_bond_fn(s.state)
                    cls = 0 if mb <= target_back else (1 if mb <= 2 * target_back else (mb - 1).bit_length())
                    buckets.setdefault(cls, []).append(pos)
            else:
                buckets[0] = list(range(len(samples)))

            if len(buckets) == 1:
                only_pos = next(iter(buckets.values()))
                max_batch = (pilot_batch_limit(material, [samples[p].state for p in only_pos], sector_rank)
                             if on_gpu and len(samples) > 1 else len(samples))
                if len(samples) > max_batch:
                    n_chunks = (len(samples) + max_batch - 1) // max_batch
                    meta = [s._replace(state=None) for s in samples]
                    frames = {t: [None] * len(samples) for t in times}
                    for idx in range(n_chunks):
                        positions = range(idx, len(samples), n_chunks)
                        batch = [samples[p] for p in positions]
                        for p in positions:
                            samples[p] = meta[p]
                        traj = run_batch(f'{name}/chunks-{n_chunks}-{idx}', batch)
                        del batch
                        for t in times:
                            for p, val in zip(positions, traj[t], strict=True):
                                frames[t][p] = val
                        del traj
                else:
                    frames = run_batch(name, samples)
            else:
                meta = [s._replace(state=None) for s in samples]
                frames = {t: [None] * len(samples) for t in times}
                for cls in sorted(buckets):
                    bpos = buckets[cls]
                    b_states = [samples[p].state for p in bpos]
                    max_batch = pilot_batch_limit(material, b_states, sector_rank) if len(bpos) > 1 else 1
                    n_chunks = (len(bpos) + max_batch - 1) // max_batch
                    for idx in range(n_chunks):
                        sub_pos = bpos[idx::n_chunks]
                        batch = [samples[p] for p in sub_pos]
                        for p in sub_pos:
                            samples[p] = meta[p]
                        tag = (f'{name}/b-{cls}' if n_chunks == 1
                               else f'{name}/b-{cls}-chunks-{n_chunks}-{idx}')
                        traj = run_batch(tag, batch)
                        del batch
                        for t in times:
                            for p, val in zip(sub_pos, traj[t], strict=True):
                                frames[t][p] = val
                        del traj
        return {t: [s._replace(state=x, delays=(*s.delays[:axis], t, *s.delays[axis+1:]))
                    for s, x in zip(samples, states, strict=True)] for t, states in frames.items()}

    def weighted(frames, measure):
        return [s._replace(weight=s.weight*w) for t, w in measure.items() for s in frames[t]]

    def run_source(group, source):
        first, second, readouts = source
        readouts = tuple(r._replace(weights=np.asarray(r.weights)) for r in readouts)
        if any(r.weights.shape != (len(channels), 2) or not np.isfinite(r.weights).all() for r in readouts):
            raise ValueError('Each readout needs finite (channel, rephasing/nonrephasing) weights.')

        def detectors_for_sector(prefix, sector, times, guide, *, samples, save_reader):
            frames_by_probe = [None] * len(readouts)
            missing, missing_readers = [], set()
            for j in range(len(readouts)):
                saved_frames = prep.load(f'{prefix}-{j}-{sector}', stage_host=on_gpu) if samples else None
                has_reader = reader_bank.exists((j, sector)) if save_reader else True
                if not has_reader:
                    missing_readers.add(j)
                if (saved_frames is not None or not samples) and has_reader:
                    frames_by_probe[j] = {} if saved_frames is None else saved_frames
                else:
                    missing.append(j)
            if not missing:
                return frames_by_probe

            # Resume probes with an existing per-probe cursor (e.g. 18e58d7 checkpoints)
            # individually; batch remaining missing probes together.
            resumed = [j for j in missing if prep.has_cursor(f'{prefix}-{j}-{sector}')]
            batched_missing = [j for j in missing if j not in resumed]

            def commit_probe(j, probe_frames):
                sample_frames = {t: _to_host(probe_frames[t]) for t in samples}
                if save_reader and j in missing_readers:
                    bank = _to_host(material.detectors([probe_frames[t] for t in t3]))
                    probe_frames.clear()
                    reader_bank.put((j, sector), bank)
                    del bank
                else:
                    probe_frames.clear()
                prep.save(f'{prefix}-{j}-{sector}', sample_frames)
                prep.clear(f'{prefix}-{j}-{sector}')
                frames_by_probe[j] = sample_frames

            det_ranks = ranks[sector + 1, sector] if save_reader else pilots[sector + 1, sector]
            for j in resumed:
                seed = material.apply(material.boundary(sector, adjoint=True), KET_UP, readouts[j].fourth)
                probe_frames = prep.evolve(f'{prefix}-{j}-{sector}', seed, times, det_ranks,
                                           adjoint=True, guide=guide, stage_host=on_gpu)
                commit_probe(j, probe_frames)
                del probe_frames, seed

            if batched_missing:
                seeds = [material.apply(material.boundary(sector, adjoint=True), KET_UP, readouts[j].fourth)
                         for j in batched_missing]
                if len(batched_missing) == 1:
                    j = batched_missing[0]
                    probe_frames = prep.evolve(f'{prefix}-{j}-{sector}', seeds[0], times, det_ranks,
                                               adjoint=True, guide=guide, stage_host=on_gpu)
                    commit_probe(j, probe_frames)
                    del probe_frames, seeds
                else:
                    batch_name = f'{prefix}-{"_".join(map(str, sorted(batched_missing)))}-{sector}'
                    packed = material.pack(seeds)
                    traj = prep.evolve(batch_name, packed, times, det_ranks, adjoint=True, guide=guide,
                                       batched=True, stage_host=on_gpu)
                    by_probe = [{t: None for t in times} for _ in batched_missing]
                    for t in list(traj):
                        st = traj.pop(t)
                        items = material.unpack(st, len(batched_missing))
                        for k, item in enumerate(items):
                            by_probe[k][t] = item
                        del st, items
                    del packed, traj, seeds
                    for k, j in enumerate(batched_missing):
                        commit_probe(j, by_probe[k])
                        by_probe[k] = None
                    prep.clear(batch_name)
            return frames_by_probe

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
                return prep.result(f'{name}/fit-{segment}', lambda: _to_host(material.fit(
                    [s.state for s in samples], weights, bundle_rank, backbone_bt=backbone_bt,
                    adjoint_guide=not adjoint)), stage_host=on_gpu)

            info = dict(segments=segments, pilot_ranks=list(default_pilots), detector_ranks=list(default_ranks),
                        bundle_rank=bundle_rank, pooled_readouts=len(readouts))
            if custom_ranks:
                info['sector_ranks'] = {f'{k}_{b}': list(ranks[k, b]) for k, b in _SECTORS}
                info['dual_sector_ranks'] = {f'{k}_{b}': list(pilots[k, b]) for k, b in _SECTORS}
            if not adjoint:
                pump_frames = prep.evolve(f'{name}/pump', pump_seed, sorted(pump_times), pilots[1, 0],
                                          guide=previous.get('pump'), stage_host=on_gpu)
                p1 = [_Sample(pump_frames[t], (t, None, None), w) for t, w in pump_times.items()]
                del pump_frames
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
                                          previous.get('wait'), pilots[1, 1], ground=ref.ground_wait, stage_host=True)
                    flipped = ({t: [s._replace(state=_to_host(material.dagger(s.state))) for s in xs]
                                for t, xs in frames.items()}
                               if any(p.pump != ref.pump for p in paths) else None)
                    for path in paths:
                        source_frames = frames if path.pump == ref.pump else flipped
                        if not ref.ground_wait:
                            p2.extend(s._replace(path=active[path]) for s in weighted(source_frames, wait_interior))
                        samples = _thin([s._replace(path=active[path])
                                         for s in weighted(source_frames, wait_times)], t2_pilot_samples)
                        for j, readout in enumerate(readouts):
                            incoming[path.detector].extend(s._replace(
                                state=_to_host(material.apply(s.state, path.probe, readout.third)),
                                weight=s.weight/len(readouts), readout=j) for s in samples)
                    del frames, flipped
                pump_fit = fit(p1, 'pump_1_0') if n1 else None
                p1.clear()
                wait_fit = fit(p2, 'wait_1_1') if wg[-1] else None
                p2.clear()
                if on_gpu:
                    release_host_memory()
                detection = {}
                for s in sectors:
                    seeds = incoming.pop(s)
                    seg = f'detection_{s+1}_{s}'
                    if seeds and prep.exists(f'{name}/fit-{seg}'):
                        det_w = [x._replace(state=None, delays=(*x.delays[:2], t), weight=x.weight * w)
                                 for t, w in detect_interior.items() for x in seeds]
                        del seeds
                    else:
                        df = pilot_frames(prep, f'{name}/detection-{s}', seeds, detect_interior, 2,
                                          previous.get('detection', {}).get(s), pilots[s + 1, s], stage_host=True)
                        del seeds
                        det_w = weighted(df, detect_interior)
                        del df
                    detection[s] = fit(det_w, seg)
                    del det_w
                    if on_gpu:
                        release_host_memory()
                    prep.clear(f'{name}/detection-{s}')
                return dict(pump=pump_fit, wait=wait_fit, detection=detection, info=info)

            another_forward = previous and previous['info']['remaining_passes'] > 1
            det_steps = sorted(detect_times if another_forward else set(t3) | detect_times.keys())
            det_samples = {s: [] for s in sectors}
            # Batch detectors across all readouts per sector, then immediately thin wait seeds.
            wait_seeds = {}
            for s in sectors:
                frames_by_probe = detectors_for_sector(
                    f'{name}/detector', s, det_steps, previous.get('detection', {}).get(s),
                    samples=detect_times, save_reader=not another_forward)
                for j, readout in enumerate(readouts):
                    frames = frames_by_probe[j]
                    samples = [_Sample(frames[t], (None, None, t), w/len(readouts), readout=j)
                               for t, w in detect_times.items()]
                    if another_forward:
                        det_samples[s].extend(samples)
                    thinned = _thin(samples, t2_pilot_samples)
                    for f_idx, paths in enumerate(families):
                        for pulse in dict.fromkeys(p.probe for p in paths if p.detector == s):
                            wait_seeds[j, s, f_idx, pulse] = [
                                x._replace(state=_to_host(material.apply(x.state, pulse, readout.third, adjoint=True)))
                                for x in thinned
                            ]
                    frames = samples = thinned = None
                del frames_by_probe

            # Merge all non-ground (1,1) adjoint wait seeds across sectors and readouts into one
            # batched wait call; hash full ordered lane membership into the tag to prevent collisions.
            pop_batches, pop_merged, pop_slices, merged_members = {}, [], {}, []
            for j in range(len(readouts)):
                for s in sectors:
                    for f_idx, paths in enumerate(families):
                        if paths and not paths[0].ground_wait:
                            for pulse in dict.fromkeys(p.probe for p in paths if p.detector == s):
                                key_w = (j, s, f_idx, pulse)
                                probe_tag = f'{name}/wait-{j}-{s}-population-{pulse.side}-{int(pulse.raise_excitation)}'
                                sector_tag = f'{name}/wait-{s}-population-{pulse.side}-{int(pulse.raise_excitation)}'
                                if prep.has_cursor(probe_tag):
                                    seeds = wait_seeds.pop(key_w)
                                    pop_batches[probe_tag] = seeds
                                    pop_slices[key_w] = (probe_tag, 0, len(seeds))
                                elif prep.has_cursor(sector_tag):
                                    grp = pop_batches.setdefault(sector_tag, [])
                                    start_i = len(grp)
                                    grp.extend(wait_seeds.pop(key_w))
                                    pop_slices[key_w] = (sector_tag, start_i, len(grp))
                                else:
                                    seeds = wait_seeds.pop(key_w)
                                    start_i = len(pop_merged)
                                    pop_merged.extend(seeds)
                                    pop_slices[key_w] = ('merged', start_i, len(pop_merged))
                                    merged_members.extend(
                                        (j, s, pulse.side, int(pulse.raise_excitation), x.delays) for x in seeds
                                    )
            if pop_merged:
                cohort = provenance(*merged_members)[:12]
                merged_tag = f'{name}/wait-population-{cohort}-{len(pop_merged)}'
                pop_batches[merged_tag] = pop_merged
                pop_slices = {k: (merged_tag if g == 'merged' else g, lo, hi)
                              for k, (g, lo, hi) in pop_slices.items()}
                pop_merged = []
            pop_frames = {}
            if pop_batches:
                pop_times = sorted(wait_times.keys() | wait_interior.keys())
                for tag in list(pop_batches):
                    pop_frames[tag] = pilot_frames(
                        prep, tag, pop_batches.pop(tag), pop_times, 1, previous.get('wait'), pilots[1, 1],
                        adjoint=True, stage_host=True)

            q2, pump_suffixes = [], []
            for j in range(len(readouts)):
                for s in sectors:
                    for f_idx, paths in enumerate(families):
                        ground = paths and paths[0].ground_wait
                        for pulse in dict.fromkeys(p.probe for p in paths if p.detector == s):
                            key_w = (j, s, f_idx, pulse)
                            if ground:
                                suffix_name = f'{name}/wait-{j}-{s}-ground-{pulse.side}-{int(pulse.raise_excitation)}'
                                suffix = pilot_frames(prep, suffix_name, wait_seeds.pop(key_w), wait_times.keys(), 1,
                                                      previous.get('wait'), pilots[1, 1],
                                                      adjoint=True, ground=True, stage_host=True)
                            else:
                                gkey, lo, hi = pop_slices[key_w]
                                suffix = {t: xs[lo:hi] for t, xs in pop_frames[gkey].items()}
                            for path in (p for p in paths if p.probe == pulse and p.detector == s):
                                if not ground:
                                    for x in weighted(suffix, wait_interior):
                                        st = x.state if path.pump == paths[0].pump else _to_host(
                                            material.dagger(x.state, adjoint=True))
                                        q2.append(x._replace(state=st, path=active[path]))
                                if n1:
                                    for x in _thin(weighted(suffix, wait_times), t2_pilot_samples):
                                        src = material.apply(x.state, path.wait, second, adjoint=True)
                                        st = material.dagger(src, adjoint=True) if path.pump == BRA_UP else src
                                        pump_suffixes.append(x._replace(state=_to_host(st), path=active[path]))
                            suffix = None
            del pop_frames, wait_seeds
            wait = fit(q2, 'wait_1_1') if wg[-1] else None
            q2.clear()
            if on_gpu:
                release_host_memory()
            q1 = []
            if n1:
                # Batch all readouts' adjoint pump trajectories together while preserving exact
                # per-readout sample order for the positive covariance fit; reuse any existing
                # per-probe checkpoint cursor individually and key the merged cohort by membership.
                ordered, pump_slices, pump_single, pump_members = [], [], {}, []
                for j in range(len(readouts)):
                    subset = [s for s in pump_suffixes if s.readout == j]
                    if not subset:
                        continue
                    legacy = f'{name}/pump-{j}'
                    if prep.has_cursor(legacy):
                        pump_single[j] = pilot_frames(prep, legacy, subset, pump_interior, 0,
                                                      previous.get('pump'), pilots[1, 0], adjoint=True, stage_host=True)
                    else:
                        lo = len(ordered)
                        ordered.extend(subset)
                        pump_slices.append((j, lo, len(ordered)))
                        pump_members.extend((j, x.path, x.delays) for x in subset)
                    subset = None
                pump_suffixes.clear()
                if ordered:
                    pump_tag = (f'{name}/pump' if not pump_single
                                else f'{name}/pump-{provenance(*pump_members)[:12]}-{len(ordered)}')
                    frames = pilot_frames(prep, pump_tag, ordered, pump_interior, 0,
                                          previous.get('pump'), pilots[1, 0], adjoint=True, stage_host=True)
                    ordered.clear()
                    for j, lo, hi in pump_slices:
                        pump_single[j] = {t: xs[lo:hi] for t, xs in frames.items()}
                    del frames
                for j in range(len(readouts)):
                    if j in pump_single:
                        q1.extend(weighted(pump_single.pop(j), pump_interior))
            info['detector_times_fs'] = [t*dt for t in detect_times]
            detection = {s: fit(det_samples[s], f'detection_{s+1}_{s}') for s in sectors} if another_forward else {}
            det_samples.clear()
            pump = fit(q1, 'pump_1_0') if n1 else None
            q1.clear()
            if on_gpu:
                release_host_memory()
            return dict(pump=pump, wait=wait, detection=detection, info=info)

        batch_starts = list(range(0, len(t1), t1_batch_size))
        n_batches = len(batch_starts)
        staged = t2_stage_stride is not None and n_batches > 1
        if t2_stage_stride is not None and t2_stage_stride < 1:
            raise ValueError('t2_stage_stride must be a positive integer.')
        if stop_at_t2 is not None and n_batches > 1 and t2_stage_stride is None:
            raise ValueError('stop_at_t2 with multiple t1 batches requires t2_stage_stride.')
        stop_limit = (next((i + 1 for i, step in enumerate(t2) if step >= stop_at_t2), len(t2))
                      if stop_at_t2 is not None else len(t2))
        collect_diag = diagnostics is not None and hasattr(material, 'waiting_observables')
        has_t1_zero = 0 in t1
        diag_rho = (np.full((*material.ensemble_shape, len(t1), len(t2), material.n_sites), np.nan, dtype=material.dtype)
                    if collect_diag else None)
        diag_rdm0 = (np.full((*material.ensemble_shape, len(t2), material.n_sites, material.n_sites), np.nan, dtype=material.dtype)
                     if collect_diag else None)
        if collect_diag:
            diagnostics.setdefault('sources', {})

        def _diag_ready(n):
            return (collect_diag and n > 0 and bool(np.isfinite(diag_rho[..., :n, :]).all())
                    and (not has_t1_zero or bool(np.isfinite(diag_rdm0[..., :n, :, :]).all())))

        def _notify(phase, **kw):
            if on_progress is not None:
                on_progress(group=group, phase=phase, **kw)

        # Fingerprint operator data, physical model, and every choice affecting the
        # trajectories. Checkpoint cadence only decides how much work a retry repeats.
        journal = directory = key = None
        if checkpoint is not None:
            extra_key = ((tuple((s, ranks[s]) for s in _SECTORS), tuple((s, pilots[s]) for s in _SECTORS))
                         if custom_ranks else ())
            version = 'optical-2des/v6' if staged else 'optical-2des/v4'
            key = provenance(version, material.fingerprint, source, channels, (n1, n2, n3),
                             t1, t2, t3, wg, default_ranks, default_pilots, pathways, bundle_rank, observability,
                             backbone_bt, dual_iters if observability == 'full' else 0, q_samples,
                             t2_pilot_samples, t3_pilot_samples, sample_stride, t1_batch_size, *extra_key)
            directory = Path(checkpoint) / f'source-{group}'
            journal = OpticalCheckpoint(directory / 'cursor.npz', key)

        def accumulate(block):
            begin, stop, ids = block['begin'], block['stop'], block['wait_indices']
            for (channel, path), array in block['values'].items():
                response[channels[channel]][path][..., begin:stop, ids, :] += array
            if collect_diag:
                if 'rho_diag' in block and block['rho_diag'] is not None:
                    diag_rho[..., begin:stop, ids, :] = block['rho_diag']
                if 'rdm0' in block and block['rdm0'] is not None:
                    diag_rdm0[..., ids, :, :] = block['rdm0']

        with journal.locked() if journal else nullcontext():
            progress = journal.load(array=material.restore_array) if journal else None
            if progress is None:
                progress = dict(blocks=0, begin=0, w_start=0, w_end=None, batch_idx=0, complete_t2=0, done=False)
                if journal:
                    journal.save(dict(progress, resume=None))
            progress.setdefault('w_start', 0)
            progress.setdefault('w_end', None)
            progress.setdefault('batch_idx', 0)
            progress.setdefault('complete_t2', len(t2) if progress.get('done') else 0)
            for j in range(progress['blocks']):
                accumulate(OpticalCheckpoint(directory / f'block-{j}.npz', key).load())
            training = OpticalCheckpoint(directory / 'training.npz', key) if journal else None
            products = OpticalPreparation(directory / 'prepared' if journal else None, key, material, checkpoint_stride)

            def cleanup_prepared():
                if journal and not keep_prepared:
                    products.clear()
                    training.clear()
                    for p in directory.glob('batch-*-cursor*.npz*'):
                        p.unlink(missing_ok=True)

            if progress['done'] or (stop_at_t2 is not None and progress['complete_t2'] >= stop_limit):
                if progress['done']:
                    cleanup_prepared()
                done_n = int(progress['complete_t2'])
                rep = dict(progress.get('report', {}), complete_t2=done_n, stopped_early=not progress['done'])
                if _diag_ready(done_n):
                    diagnostics['sources'][group] = dict(
                        rho_diag=diag_rho[..., :done_n, :], rdm_t1_0=diag_rdm0[..., :done_n, :, :],
                        complete_t2=done_n)
                reports.append(rep)
                return

            prep = OpticalPreparation(directory / 'preparation' if journal else None, key, material, checkpoint_stride)
            saved = training.load(array=np.asarray if on_gpu else material.restore_array) if training else None
            reader_bank = ReaderBank(products, material, on_gpu=on_gpu)
            detector_keys = [(j, s) for j in range(len(readouts)) for s in sectors]
            pump_seed = material.apply(material.boundary(), KET_UP, first)
            if saved is None:
                passes = count()
                def prepare_pass(adjoint, guide):
                    name = f'pass-{next(passes)}'
                    _notify(f'{name}.start', adjoint=adjoint)
                    result = prep.result(name, lambda: run_pass(name, adjoint, guide), stage_host=on_gpu)
                    prep.clear(name)
                    _notify(f'{name}.done', adjoint=adjoint)
                    return result
                guides = build_observability(prepare_pass, observability=observability, dual_iters=dual_iters)
                if observability != 'full':
                    for s in sectors:
                        detectors_for_sector('detector', s, t3, None, samples=(), save_reader=True)
            else:
                guides, detector_keys = saved['guides'], saved['detector_keys']
            _notify('pump_production.start')
            pump = products.evolve('pump', pump_seed, t1, ranks[1, 0], guide=guides.get('pump'), stage_host=on_gpu)
            _notify('pump_production.done')
            if training and saved is None:
                training.save(dict(guides=guides, detector_keys=detector_keys))
            prep.clear()
            stopped_early = bool(stop_check is not None and stop_check())
            if not stopped_early:
                wait_reserve = 0
                if on_gpu:
                    wait_width = min(len(t1), t1_batch_size)
                    ws_sizer = getattr(material, 'pilot_workspace_bytes', None)
                    st_sizer = getattr(material, 'state_bytes', None)
                    if ws_sizer is not None:
                        sample_t1 = pump[t1[-1]]
                        if families[0]:
                            p0 = families[0][0]
                            pop_sample = material.apply(
                                material.dagger(sample_t1) if p0.pump == BRA_UP else sample_t1, p0.wait, second)
                            wait_reserve += wait_width * ws_sizer(pop_sample, ranks[1, 1])
                            del pop_sample
                        if families[1] and st_sizer is not None:
                            p1 = families[1][0]
                            gnd_sample = material.apply(
                                material.dagger(sample_t1) if p1.pump == BRA_UP else sample_t1, p1.wait, second)
                            wait_reserve += 2 * wait_width * st_sizer(gnd_sample, (ranks[1, 0][0], 1))
                            del gnd_sample
                reader_bank.prepare_production(detector_keys, reserve_bytes=wait_reserve)
            reader_mode = ('gpu_resident' if reader_bank._gpu_resident
                           else ('host_cached' if len(reader_bank._store) == len(detector_keys) else 'disk_streamed'))
            if not stopped_early:
                _notify('reader_bank.ready', mode=reader_mode,
                        reader_gb=sum(reader_bank._sizes.values()) / 1e9)
            report = dict(guides['info'], model=material.fingerprint, targets=provenance(source),
                          basis=getattr(material, 'basis', None), pathways=list(active.values()),
                          reader_mode=reader_mode) if return_info or journal or on_progress else {}
            reports.append(report)
            batch_cursors = [None] * n_batches
            try:
                w_start = progress['w_start'] if staged else 0
                w_end_resume = progress['w_end'] if staged else None
                b_begin = (progress['batch_idx'] if staged
                           else (batch_starts.index(progress['begin']) if progress['begin'] in batch_starts else 0))
                while not stopped_early and (w_start < stop_limit if staged else True):
                    w0 = w_start
                    w1 = (w_end_resume or min(stop_limit, w0 + t2_stage_stride)) if staged else len(t2)
                    w_end_resume = None
                    stage_t2 = t2[w0:w1]
                    for b_idx in range(b_begin, n_batches):
                        start = batch_starts[b_idx]
                        width = min(len(t1), t1_batch_size)
                        delays = t1[start:start+width]
                        seeds = [pump[t] for t in delays+[delays[-1]]*(width-len(delays))]
                        batched = width > 1
                        resume = progress.pop('resume', None)
                        if staged and resume is None and w0 > 0:
                            if journal:
                                resume = OpticalCheckpoint(directory / f'batch-{b_idx}-cursor-w{w0}.npz', key).load(
                                    array=material.restore_array)
                            else:
                                resume = batch_cursors[b_idx]
                        resume_step = None if resume is None else resume[0]
                        resume_pop = None if resume is None else resume[1]
                        resume = None
                        incoming = {}
                        for paths in families:
                            if paths:
                                p = paths[0]
                                states = [material.apply(material.dagger(x) if p.pump == BRA_UP else x, p.wait, second)
                                          for x in seeds]
                                incoming[p.ground_wait] = material.pack(states) if batched else states[0]

                        def waiting_states():
                            nonlocal resume_pop
                            ground_seed = incoming.pop(True, None)
                            if False in incoming:
                                pop_seed = incoming.pop(False)
                                pop_resume, resume_pop = resume_pop, None
                                steps = material.stream(pop_seed, stage_t2, ranks[1, 1], guide=guides.get('wait'),
                                                        batched=batched, resume=pop_resume)
                                del pop_seed, pop_resume
                            else:
                                resume_pop = None
                                steps = ((t, None, None) for t in stage_t2 if resume_step is None or t > resume_step)
                            for t, population, cursor in steps:
                                # Evaluate the free propagator at the physical delay. Chaining observed
                                # gaps would make rounding depend on the save grid.
                                ground = material.ground(ground_seed, t) if t and ground_seed is not None else ground_seed
                                yield t, (population, ground, cursor), (t, cursor)
                                population = ground = cursor = None

                        use_read_many = hasattr(material, 'read_many') and hasattr(material, 'dagger_roots')

                        def observe(t, states):
                            values = {}
                            population, ground, cur_inner = states
                            diag_step = (material.waiting_observables(
                                population, cur_inner, batched=batched, width=len(delays),
                                rdm_index=delays.index(0) if 0 in delays else None) if collect_diag else None)
                            if use_read_many:
                                # Conjugate roots only (zero arm copies) and batch all kets per (j, sector) bank.
                                requests = {}
                                for paths in families:
                                    if not paths:
                                        continue
                                    ref = paths[0]
                                    current = ground if ref.ground_wait else population
                                    flipped = material.dagger_roots(current) if any(p.pump != ref.pump for p in paths) else None
                                    for p in paths:
                                        is_conj = p.pump != ref.pump
                                        ket = flipped if is_conj else current
                                        for j in range(len(readouts)):
                                            requests.setdefault((j, p.detector), []).append((p, ket, is_conj))
                                for (j, sector), items in requests.items():
                                    kets = []
                                    for p, ket, is_conj in items:
                                        k_roots, k_arms = material.apply(ket, p.probe, readouts[j].third)
                                        kets.append((active[p], k_roots, k_arms, is_conj))
                                    for name_p, row in reader_bank.read_many((j, sector), kets,
                                                                             batched=batched, width=len(delays)).items():
                                        values[j, name_p] = row
                                return values, diag_step
                            requests = {}
                            for paths in families:
                                if not paths:
                                    continue
                                ref = paths[0]
                                current = ground if ref.ground_wait else population
                                flipped = material.dagger(current) if any(p.pump != ref.pump for p in paths) else None
                                for p in paths:
                                    ket = current if p.pump == ref.pump else flipped
                                    for j in range(len(readouts)):
                                        requests.setdefault((j, p.detector), []).append((p, ket))
                            for (j, sector), items in requests.items():
                                kets = [(active[p], material.apply(ket, p.probe, readouts[j].third)) for p, ket in items]
                                for name_p, row in reader_bank.read((j, sector), kets,
                                                                    batched=batched, width=len(delays)).items():
                                    values[j, name_p] = row
                            return values, diag_step

                        pending, ids, pending_rho, pending_rdm0 = {}, [], [], []
                        for t, (values, diag_step), cursor in stream_measurements(waiting_states(), observe):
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
                            stage_end_hit = (t == stage_t2[-1])
                            hit_stop_t2 = (not staged and n_batches == 1 and stop_at_t2 is not None
                                           and index + 1 == stop_limit and not stage_end_hit)
                            hit_stop_sig = (stop_check is not None and bool(stop_check()) and not (stage_end_hit and b_idx == n_batches - 1 and w1 == len(t2)))
                            if not journal:
                                for (c, path), row in portion.items():
                                    response[channels[c]][path][..., start:start+len(delays), index, :] += row
                                if collect_diag and diag_step is not None:
                                    rd, r0 = diag_step
                                    diag_rho[..., start:start+len(delays), index, :] = rd
                                    if r0 is not None:
                                        diag_rdm0[..., index, :, :] = r0
                                if stage_end_hit and staged and w1 < len(t2):
                                    batch_cursors[b_idx] = cursor
                                if n_batches == 1 and ((index + 1) % checkpoint_stride == 0 or stage_end_hit or hit_stop_t2 or hit_stop_sig):
                                    progress['complete_t2'] = index + 1
                                    _notify('production.step', batch=b_idx, n_batches=n_batches, t2_fs=float(t * dt),
                                            complete_t2=index + 1, total_t2=len(t2))
                                    if on_stage is not None:
                                        diag_pub = (dict(rho_diag=diag_rho, rdm_t1_0=diag_rdm0)
                                                    if _diag_ready(index + 1) else None)
                                        on_stage(index + 1, response, diag_pub, index + 1 == len(t2))
                                if hit_stop_t2 or hit_stop_sig:
                                    stopped_early = True
                                    cursor = None
                                    break
                                cursor = None
                                continue
                            ids.append(index)
                            for k, val in portion.items():
                                pending.setdefault(k, []).append(val)
                            if collect_diag and diag_step is not None:
                                rd, r0 = diag_step
                                pending_rho.append(rd)
                                if r0 is not None:
                                    pending_rdm0.append(r0)
                            if len(ids) == checkpoint_stride or stage_end_hit or hit_stop_t2 or hit_stop_sig:
                                block = dict(begin=start, stop=start+len(delays), wait_indices=ids,
                                             values={k: np.stack(v, axis=-2) for k, v in pending.items()})
                                if pending_rho:
                                    block['rho_diag'] = np.stack(pending_rho, axis=-2)
                                if pending_rdm0:
                                    block['rdm0'] = np.stack(pending_rdm0, axis=-3)
                                OpticalCheckpoint(directory / f'block-{progress["blocks"]}.npz', key).save(block)
                                accumulate(block)
                                if stage_end_hit and staged and w1 < len(t2):
                                    OpticalCheckpoint(directory / f'batch-{b_idx}-cursor-w{w1}.npz', key).save(cursor)
                                is_last_batch = (b_idx == n_batches - 1)
                                new_complete = progress['complete_t2']
                                if n_batches == 1:
                                    new_complete = max(new_complete, index + 1)
                                elif stage_end_hit and is_last_batch:
                                    new_complete = max(new_complete, w1)
                                next_w_start = w1 if (staged and stage_end_hit and is_last_batch) else w0
                                next_w_end = None if (not staged or (stage_end_hit and is_last_batch)) else w1
                                next_batch = (0 if (stage_end_hit and is_last_batch)
                                              else (b_idx + 1 if stage_end_hit else b_idx))
                                next_begin = (start + len(delays) if (not staged and stage_end_hit) else start)
                                done_now = (new_complete == len(t2))
                                progress = dict(
                                    blocks=progress['blocks'] + 1,
                                    begin=next_begin,
                                    w_start=next_w_start,
                                    w_end=next_w_end,
                                    batch_idx=next_batch,
                                    complete_t2=new_complete,
                                    done=done_now,
                                    report=report,
                                )
                                journal.save(dict(progress, resume=None if stage_end_hit else cursor))
                                cursor = None
                                if stage_end_hit and staged and w0 > 0:
                                    old_cur = directory / f'batch-{b_idx}-cursor-w{w0}.npz'
                                    old_cur.unlink(missing_ok=True)
                                    Path(f'{old_cur}.lock').unlink(missing_ok=True)
                                _notify('production.block', block=progress['blocks'],
                                        batch=b_idx, n_batches=n_batches, t2_fs=float(t * dt),
                                        complete_t2=new_complete, total_t2=len(t2), done=done_now)
                                pending, ids, pending_rho, pending_rdm0 = {}, [], [], []
                                if (n_batches == 1 or (stage_end_hit and is_last_batch)) and on_stage is not None:
                                    diag_pub = (dict(rho_diag=diag_rho, rdm_t1_0=diag_rdm0)
                                                if _diag_ready(new_complete) else None)
                                    on_stage(new_complete, response, diag_pub, done_now)
                                if hit_stop_t2 or hit_stop_sig:
                                    stopped_early = True
                                    break
                            cursor = None
                        if stopped_early:
                            break
                    b_begin = 0
                    if stopped_early:
                        break
                    if not staged:
                        break
                    w_start = w1
                    if not journal:
                        progress['complete_t2'] = w1
                        if on_stage is not None:
                            diag_pub = (dict(rho_diag=diag_rho, rdm_t1_0=diag_rdm0)
                                        if _diag_ready(w1) else None)
                            on_stage(w1, response, diag_pub, w1 == len(t2))
                    if w_start >= stop_limit and w_start < len(t2):
                        stopped_early = True
                        break
            finally:
                reader_bank.release()
            final_complete = len(t2) if (not journal and not stopped_early) else progress['complete_t2']
            report['complete_t2'] = int(final_complete)
            report['stopped_early'] = bool(stopped_early)
            if _diag_ready(final_complete):
                tr_t = diag_rho[..., :final_complete, :].sum(axis=-1)
                tr0 = tr_t[..., :1]
                denom = np.maximum(np.abs(tr0), 1e-30)
                tr_drift = float(np.max(np.abs(tr_t - tr0) / denom))
                report['max_rel_trace_drift'] = tr_drift
                diagnostics['sources'][group] = dict(
                    rho_diag=diag_rho[..., :final_complete, :],
                    rdm_t1_0=diag_rdm0[..., :final_complete, :, :],
                    complete_t2=int(final_complete),
                    max_rel_trace_drift=tr_drift,
                )
            if progress['done']:
                cleanup_prepared()
    if active:
        for group, source in enumerate(sources):
            run_source(group, source)
    real_dtype = np.empty((), dtype=material.dtype).real.dtype
    grid = tuple(np.asarray(t, dtype=real_dtype)*dt for t in (t1, t2, t3))
    result = (*grid, response, material.frame)
    return (*result, reports) if return_info else result
