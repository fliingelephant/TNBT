"""Finite-horizon dipole response and isotropic optical spectra."""
from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from tnbt import bath as bath_mod
from tnbt.observability import build_observability, exact_constraint, provenance, quadrature
from tnbt.basis import dual_map
from tnbt.tn import comb_multi


_PHI = 0.5 * (1.0 + np.sqrt(5.0))
ICOSAHEDRON_POLARIZATIONS = np.array([
    [0.0, 1.0, _PHI], [0.0, -1.0, _PHI],
    [1.0, _PHI, 0.0], [-1.0, _PHI, 0.0],
    [_PHI, 0.0, 1.0], [_PHI, 0.0, -1.0],
], dtype=np.float64) / np.sqrt(1.0 + _PHI ** 2)
DODECAHEDRON_POLARIZATIONS = np.array([
    [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [-1.0, -1.0, 1.0],
    [0.0, 1.0 / _PHI, _PHI], [0.0, -1.0 / _PHI, _PHI],
    [1.0 / _PHI, _PHI, 0.0], [-1.0 / _PHI, _PHI, 0.0],
    [_PHI, 0.0, 1.0 / _PHI], [-_PHI, 0.0, 1.0 / _PHI],
], dtype=np.float64) / np.sqrt(3.0)

def _shift_hamiltonian(h, frame_freq, *coefficient_dtypes):
    raw = np.asarray(h)
    h = raw.astype(np.result_type(raw, 1.0, *coefficient_dtypes), copy=False)
    if frame_freq is None:
        frame_freq = float(np.trace(h).real / h.shape[0])
    return h - frame_freq * np.eye(h.shape[0], dtype=h.dtype), float(frame_freq)


class _Snapshot(NamedTuple):
    state: tuple
    delays: tuple = (None, None, None)
    weight: float = 1.
    path: str = ''


def _thin(samples, count):
    """Equal-probability strata of a prefix/suffix ensemble, retaining its total mass."""
    if len(samples) <= count:
        return samples
    cumulative = np.cumsum([sample.weight for sample in samples])
    mass = cumulative[-1] / count
    selected = np.searchsorted(cumulative, (np.arange(count) + .5) * mass)
    indices, multiplicity = np.unique(selected, return_counts=True)
    return [samples[i]._replace(weight=float(n * mass)) for i, n in zip(indices, multiplicity)]


def linear_absorption(
    hamiltonian, bath, dipole, n_steps, step_fs, *,
    degree=6, arm_rank=16, back_rank=16, k_exp=2, krylov_dim=6,
    frame_freq=None, observability='full', bundle_rank=16,
    dual_arm_rank=None, dual_back_rank=None, q_samples=24, basis='bargmann',
    custom_metric=None, dual_iters=0, backbone_bt=True, return_info=False, _cache=None,
):
    """Linear optical response I(t) with the bath norm specified by basis or custom_metric."""
    exact_flag = None if exact_constraint(observability) is None else 'auto'
    d_arm = arm_rank if dual_arm_rank is None else dual_arm_rank
    d_back = back_rank if dual_back_rank is None else dual_back_rank
    mu = np.asarray(dipole)
    h_rot, w_ref = _shift_hamiltonian(hamiltonian, frame_freq, mu.real.dtype)
    n_sites = h_rot.shape[0]
    prep = _reuse(_cache, 'model', True, lambda: comb_multi.prepare_propagator(
        h_rot, bath, step_fs, degree=degree, basis=basis,
        custom_metric=custom_metric, dtype=jnp.result_type(h_rot, mu, 0j),
    ))

    init_a, init_a_bwd = prep['boundaries']
    vac_r = comb_multi.vacuum_network(n_sites, dtype=init_a[0].dtype)
    init_r = comb_multi.kick_ket(vac_r, mu, create=True)

    if n_steps < 0 or step_fs <= 0 or q_samples < 1:
        raise ValueError('Invalid linear optical delay grid or guide budget.')
    measure = quadrature(range(n_steps + 1), q_samples)

    def run_pass(adjoint, guide):
        snapshots = comb_multi.evolve_state(
            init_r, init_a_bwd if adjoint else init_a, h_rot, bath, max(measure), step_fs,
            degree=degree, arm_rank=d_arm, back_rank=d_back,
            k_exp=k_exp, krylov_dim=krylov_dim, adjoint=adjoint, save_steps=measure,
            prebuilt=prep, basis=basis, exact='auto', fut=guide,
        )
        fitted = comb_multi.build_observability_from_states(
            [snapshots[k] for k in measure], prep['mode_counts'], weights=list(measure.values()),
            bundle_rank=bundle_rank, backbone_bt=backbone_bt, backbone_bundle_rank=bundle_rank,
            leg_metrics=prep['leg_metrics'], adjoint_guide=not adjoint,
        )
        fitted['info'] = dict(times_fs=[k * step_fs for k in measure], weights=list(measure.values()),
                              pilot_ranks=[d_arm, d_back], bundle_rank=bundle_rank)
        return fitted

    fut = build_observability(run_pass, observability=observability, dual_iters=dual_iters)
    corr = []

    def _record(_, r_cur, a_cur):
        corr.append(comb_multi.comb_inner(
            init_r, init_a_bwd, r_cur, a_cur, pair_mats=prep['pair_mats'], log_scales=prep['log_scales'],
        ))

    comb_multi.evolve_state(
        init_r, init_a, h_rot, bath, n_steps, step_fs,
        degree=degree, arm_rank=arm_rank, back_rank=back_rank,
        k_exp=k_exp, krylov_dim=krylov_dim, adjoint=False, fut=fut,
        save_steps=range(n_steps + 1), on_save=_record, prebuilt=prep, basis=basis, exact=exact_flag,
    )
    times = np.arange(n_steps + 1, dtype=init_a[0].real.dtype) * step_fs
    corr = np.asarray(jnp.stack(corr))
    if not np.isfinite(corr).all():
        raise FloatingPointError('Nonfinite linear absorption response.')
    if return_info:
        model = _reuse(_cache, 'model_digest', True, lambda: provenance(h_rot, bath, w_ref))
        return times, corr, w_ref, dict(fut['info'], model=model, targets=provenance(mu), basis=basis)
    return times, corr, w_ref


def isotropic_linear(hamiltonian, bath, dipole_vectors, n_steps, step_fs, **kwargs):
    """Orientational average of linear absorption over 3 Cartesian axes."""
    vecs = np.asarray(dipole_vectors)
    if vecs.shape != (len(hamiltonian), 3):
        raise ValueError(f"Expected one 3D dipole per site, got {vecs.shape}.")
    corr_avg, orientations, cache = None, [], {}
    for axis in range(3):
        times, corr, w_ref, *info = linear_absorption(hamiltonian, bath, vecs[:, axis], n_steps, step_fs, _cache=cache, **kwargs)
        corr_avg = corr / 3.0 if corr_avg is None else corr_avg + corr / 3.0
        orientations.extend(info)
    result = (times, corr_avg, w_ref)
    return (*result, dict(orientations=orientations)) if orientations else result


@dataclass(frozen=True)
class Pulse:
    """One dipole action on the ket or bra excitation number."""
    side: str
    raise_excitation: bool

    def apply(self, state, dipole, *, adjoint=False):
        roots, arms = state
        action = comb_multi.kick_ket if self.side == 'ket' else comb_multi.kick_bra
        return action(roots, dipole, create=self.raise_excitation != adjoint), arms


KET_UP, KET_DOWN = Pulse('ket', True), Pulse('ket', False)
BRA_UP, BRA_DOWN = Pulse('bra', True), Pulse('bra', False)


@dataclass(frozen=True)
class Pathway:
    pump: Pulse
    wait: Pulse
    probe: Pulse
    sign: int

    @property
    def ground_wait(self):
        return not self.wait.raise_excitation

    @property
    def detector(self):
        # Number of excitations on the bra during detection: eg=0, fe=1.
        return int(self.probe == KET_UP and not self.ground_wait)


PATHWAYS = {
    'R1': Pathway(BRA_UP, KET_UP, BRA_DOWN, +1),
    'R2': Pathway(BRA_UP, BRA_DOWN, KET_UP, +1),
    'R3': Pathway(BRA_UP, KET_UP, KET_UP, -1),
    'R4': Pathway(KET_UP, BRA_UP, BRA_DOWN, +1),
    'R5': Pathway(KET_UP, KET_DOWN, KET_UP, +1),
    'R6': Pathway(KET_UP, BRA_UP, KET_UP, -1),
}


def _reuse(cache, key, eligible, compute):
    if cache is None or not eligible:
        return compute()
    if key not in cache:
        cache[key] = compute()
    return cache[key]


def solve_2des(
    hamiltonian, bath, dipoles, n1, n2, n3, step_fs, *,
    degree=6, arm_rank=16, back_rank=16, bundle_rank=16,
    dual_arm_rank=None, dual_back_rank=None,
    k_exp=2, krylov_dim=6, observability='full', backbone_bt=True,
    dual_iters=0, frame_freq=None, t2_save=None, t1_save=None, t3_save=None, t2_guide=None,
    pathways=tuple(PATHWAYS), q_samples=24, t2_pilot_samples=4, t3_pilot_samples=2,
    sample_stride=1, t1_batch_size=16, basis='bargmann', custom_metric=None,
    site_energy_shifts=None, return_info=False, _cache=None,
):
    """Third-order dipole responses on the pump, waiting and detection grids.

    For a primal–dual guide, t3_pilot_samples controls how many positive
    detection times to sample in addition to the pulse-3 boundary state.
    A zero budget uses only that boundary. Pulses are applied losslessly.
    Each pass uses the previous opposite-direction guide in the same segment and
    charge sector. return_info appends the actual times, weights and ranks for each fit.

    t1_save, t2_save and t3_save select the output tile in integer time steps.
    The pump and detection pilot grids use the full declared coherence windows.
    Set t2_guide to the same waiting grid on all tiles to keep the fitted objective fixed.

    custom_metric supplies the bath norm and boundaries in LocalMetric coordinates.

    site_energy_shifts[draw, site] adds real diagonal disorder in cm⁻¹.
    Each draw has independent guides and returns its own (t1, t2, t3)
    response. All draws use the rotating frame of the base Hamiltonian.
    """
    cache = _cache
    exact = None if exact_constraint(observability) is None else 'auto'
    if min(n1, n2, n3, t3_pilot_samples) < 0 or min(sample_stride, t1_batch_size, q_samples, t2_pilot_samples) < 1:
        raise ValueError('Invalid delay grid or optical sampling budget.')
    if not pathways or not set(pathways) <= PATHWAYS.keys():
        raise ValueError('Select at least one of R1 through R6.')
    mu = np.asarray(dipoles)
    n_sites = len(hamiltonian)
    shifts = None if site_energy_shifts is None else jnp.asarray(site_energy_shifts)
    if shifts is not None and (shifts.ndim != 2 or not len(shifts) or
                               shifts.shape[1] != n_sites or jnp.iscomplexobj(shifts)):
        raise ValueError(f'site_energy_shifts must be a nonempty real array of shape (draws, {n_sites}).')
    energy_dtype = mu.real.dtype if shifts is None else np.result_type(mu.real.dtype, shifts.dtype)
    h, w_ref = _shift_hamiltonian(hamiltonian, frame_freq, energy_dtype)
    if mu.shape == (n_sites,):
        mu = np.broadcast_to(mu, (4, n_sites))
    if mu.shape != (4, n_sites):
        raise ValueError(f'Dipoles must contain one or four vectors of length {n_sites}.')
    mu1, mu2, mu3, mu4 = mu
    def select(steps, grid):
        if steps is None:
            return list(grid)
        selected = sorted(set(steps))
        if not selected or any(int(i) != i or i not in grid for i in selected):
            raise ValueError('Optical delay indices must belong to the declared grid.')
        return selected

    pump_grid, wait_grid, detect_grid = range(0, n1 + 1, sample_stride), range(n2 + 1), range(0, n3 + 1, sample_stride)
    t1, t2, t3 = select(t1_save, pump_grid), select(t2_save, wait_grid), select(t3_save, detect_grid)
    wait_grid = t2 if t2_guide is None else select(t2_guide, wait_grid)

    active = {k: p for k, p in PATHWAYS.items() if k in pathways and p.detector < n_sites}
    families = [[p for p in active.values() if p.ground_wait == g] for g in (False, True)]
    sectors = sorted({p.detector for p in active.values()})
    ranks = (arm_rank, back_rank)
    pilots = (arm_rank if dual_arm_rank is None else dual_arm_rank,
              back_rank if dual_back_rank is None else dual_back_rank)

    def prepare():
        pre = comb_multi.prepare_propagator(h, bath, step_fs, degree, basis, custom_metric=custom_metric,
                                            site_energy_shifts=shifts, dtype=jnp.result_type(h, mu, 0j))
        metrics = pre['leg_metrics']
        vacuum = comb_multi.vacuum_network(n_sites, dtype=pre['boundaries'][0][0].dtype)
        # Native bath coefficients conjugate componentwise. Duals are stored in
        # the orthonormal frame z = S^{-H} z_native, so their dagger is S^{-H} S^T K.
        conjugations = {s: m.from_ortho.conj().swapaxes(-1, -2) @ m.to_ortho.swapaxes(-1, -2)
                        for s, m in enumerate(metrics)
                        if pre['mode_counts'][s] and not m.is_ortho and jnp.iscomplexobj(m.to_ortho)}
        @lru_cache(maxsize=2)
        def ground(t, backward):
            # Store only the free channel. Repeated pigment classes share maps and
            # retain independent bath states. Long waiting grids remain bounded.
            gates = {i: bath_mod.free_mode_gates(pre['site_params'][i], t * step_fs, degree, basis)
                     for i in set(pre['bath_classes'])}
            return {s: dual_map(gates[i], metrics[s]) if backward else gates[i]
                    for s, i in enumerate(pre['bath_classes']) if pre['mode_counts'][s]}

        return pre, vacuum, conjugations, ground

    prep, vacuum, conjugations, ground = _reuse(cache, 'model', True, prepare)
    primal_arms, dual_arms = prep['boundaries']
    metrics = prep['leg_metrics']
    ensemble = () if shifts is None else (len(shifts),)
    shape = (*ensemble, len(t1), len(t2), len(t3))
    response = {k: np.zeros(shape, dtype=primal_arms[0].dtype) for k in pathways}

    def per_draw(fn, *args, axes=0):
        """Keep delay kets, detector times and all guide samples inside their own draw."""
        return jax.vmap(fn, in_axes=axes, axis_name='draw')(*args) if ensemble else fn(*args)

    def initial(roots, arms):
        return jax.tree.map(lambda a: jnp.broadcast_to(a, (*ensemble, *a.shape)), (roots, arms))

    def unpack(state, size):
        lead = (slice(None),) * len(ensemble)
        return [jax.tree.map(lambda a: a[(*lead, i)], state) for i in range(size)]

    def flip(state, primal):
        r, a = comb_multi.adjoint_state(*state)
        if not primal:
            for s, mat in conjugations.items():
                a[s] = jnp.einsum('...pq,...lqr->...lpr', mat, a[s])
        return r, a

    def evolve(state, steps, budgets, *, backward=False, guide=None, batched=False):
        def propagate(x, future, mpo):
            return comb_multi.evolve_state(*x, h, bath, max(steps), step_fs,
                arm_rank=budgets[0], back_rank=budgets[1], k_exp=k_exp, krylov_dim=krylov_dim,
                save_steps=steps, adjoint=backward, exact=exact, fut=future, prebuilt=prep | {'mpo': mpo},
                batched=batched, outer_axes=('draw',) if ensemble else ())
        return per_draw(propagate, state, guide, prep['mpo'], axes=(0, 0, prep['mpo_axes']))

    def sample_evolution(seeds, steps, *, backward, guide):
        size = len(seeds)
        if size == 1:
            frames = evolve(seeds[0], steps, pilots, backward=backward, guide=guide)
            return {t: [state] for t, state in frames.items()}
        packed = per_draw(lambda xs: comb_multi.stack_states(xs, pilots[0], back_rank=pilots[1] if max(steps) else 0), seeds)
        frames = evolve(packed, steps, pilots, backward=backward, guide=guide, batched=True)
        return {t: unpack(state, size) for t, state in frames.items()}

    def ground_interval(state, t, *, backward, training_sample):
        r, a = state
        a = list(a)
        for s, g in (ground(t, backward).items() if t else ()):
            a[s] = jnp.einsum('mpq,...mlqr->...mlpr', g, a[s])
        # A direct final contraction accepts a noncanonical state. Sampling a marginal
        # requires right-isometric sibling arms, including the primary vacuum scale.
        if training_sample:
            return per_draw(lambda x, y: comb_multi.reorthogonalize_arms(
                x, y, leg_metrics=metrics, primal=not backward), r, a)
        return r, a

    def detector(sector, guide, times):
        def run():
            seed = comb_multi.identity_network(n_sites, sector, dtype=dual_arms[0].dtype) if sector else vacuum
            return evolve(KET_UP.apply(initial(seed, dual_arms), mu4), times, ranks, backward=True, guide=guide)
        return _reuse(cache, ('detector', sector, mu4.tobytes(), tuple(times)), guide is None, run)

    def pump(times, budgets, guide, use_cache):
        return _reuse(cache, ('pump', mu1.tobytes()), use_cache and guide is None,
            lambda: evolve(KET_UP.apply(initial(vacuum, primal_arms), mu1), times, budgets, guide=guide))

    def prefixes(seeds, budgets, guide, *, key):
        """Share the pump and conjugate waiting histories at production rank."""
        for paths in families:
            if not paths:
                continue
            ref = paths[0]
            batched = len(seeds) > 1
            def enter_wait():
                states = [ref.wait.apply(flip(x, True) if ref.pump == BRA_UP else x, mu2) for x in seeds]
                source = (per_draw(lambda xs: comb_multi.stack_states(
                    xs, budgets[0], back_rank=budgets[1] if not ref.ground_wait and max(t2) else 0,
                    canonicalize_seeds=not ref.ground_wait), states) if batched else states[0])
                if ref.ground_wait:
                    return {t: ground_interval(source, t, backward=False, training_sample=False) for t in t2}
                return evolve(source, t2, budgets, guide=guide, batched=batched)
            frames = _reuse(cache, ('waiting', mu1.tobytes(), mu2.tobytes(), ref.wait, key),
                            observability != 'full' and not ref.ground_wait, enter_wait)
            for t, frame in frames.items():
                for path in paths:
                    waiting = frame if path.pump == ref.pump else flip(frame, True)
                    yield path, t, path.probe.apply(waiting, mu3)

    # Quadrature of each physical delay and equal weights for individual pathways.
    pump_times = quadrature(pump_grid, q_samples)
    wait_times = quadrature(wait_grid, t2_pilot_samples)
    wait_interior = quadrature(range(wait_grid[-1] + 1), t2_pilot_samples)
    detect_times = quadrature(detect_grid, q_samples)
    detect_interior = quadrature(range(detect_grid[-1] + 1), t3_pilot_samples + 1) if t3_pilot_samples else {0: 1.}
    pump_interior = quadrature(range(pump_grid[-1] + 1), t2_pilot_samples)
    path_names = {path: name for name, path in active.items()}

    def pilot_frames(samples, times, axis, previous, *, backward=False, ground_wait=False):
        """Propagate a batch with its own sector guide, preserving prefix/suffix weights."""
        times = sorted(set(times))
        if times == [0]:
            frames = {0: [s.state for s in samples]}
        elif ground_wait:
            frames = {t: [ground_interval(s.state, t, backward=backward, training_sample=True)
                          for s in samples] for t in times}
        else:
            frames = sample_evolution([s.state for s in samples], times, backward=backward, guide=previous)
        return {t: [s._replace(state=x, delays=(*s.delays[:axis], t, *s.delays[axis + 1:]))
                    for s, x in zip(samples, xs, strict=True)] for t, xs in frames.items()}

    def weighted(frames, measure):
        return [s._replace(weight=s.weight * w) for t, w in measure.items() for s in frames[t]]

    def run_pass(adjoint, guide):
        previous = guide or {}
        segments = {}
        def fit(samples, name):
            if not samples:
                return None
            weights = [s.weight for s in samples]
            if return_info:
                segments[name] = dict(times_fs=[[v * step_fs if v is not None else None for v in s.delays]
                                                for s in samples], weights=weights, pathways=[s.path for s in samples])
            return per_draw(lambda xs: comb_multi.build_observability_from_states(
                xs, prep['mode_counts'], weights=weights, bundle_rank=bundle_rank, backbone_bt=backbone_bt,
                backbone_bundle_rank=bundle_rank, leg_metrics=metrics, adjoint_guide=not adjoint,
            ), [s.state for s in samples])

        info = dict(segments=segments, pilot_ranks=list(pilots), detector_ranks=list(ranks), bundle_rank=bundle_rank)
        if not adjoint:
            pump_frames = pump(sorted(pump_times), pilots, previous.get('pump'), False)
            p1 = [_Snapshot(pump_frames[t], (t, None, None), w) for t, w in pump_times.items()]
            p2, incoming = [], {s: [] for s in sectors}
            for paths in families:
                if not paths:
                    continue
                ref = paths[0]
                seeds = [s._replace(state=ref.wait.apply(flip(s.state, True) if ref.pump == BRA_UP else s.state, mu2))
                         for s in _thin(p1, t2_pilot_samples)]
                times = wait_times if ref.ground_wait else wait_times.keys() | wait_interior.keys()
                frames = pilot_frames(seeds, times, 1, previous.get('wait'), ground_wait=ref.ground_wait)
                for path in paths:
                    def orient(s):
                        return s._replace(state=s.state if path.pump == ref.pump else flip(s.state, True),
                                          path=path_names[path])
                    if not ref.ground_wait:
                        p2.extend(orient(s) for s in weighted(frames, wait_interior))
                    transition = [s._replace(state=path.probe.apply(s.state, mu3))
                                  for s in map(orient, weighted(frames, wait_times))]
                    # Choose representative incoming histories per pathway before t3 propagation.
                    incoming[path.detector].extend(_thin(transition, t2_pilot_samples))
            detection = {}
            for s, seeds in incoming.items():
                df = pilot_frames(seeds, detect_interior, 2, previous.get('detection', {}).get(s))
                detection[s] = fit(weighted(df, detect_interior), f'detection_{s+1}_{s}')
            return dict(pump=fit(p1, 'pump_1_0') if pump_grid[-1] else None,
                        wait=fit(p2, 'wait_1_1') if wait_grid[-1] else None, detection=detection, info=info)

        pg = previous.get('detection', {})
        det_steps = sorted(set(t3) | detect_times.keys())
        det = {s: detector(s, pg.get(s), det_steps) for s in sectors}
        q3 = {s: [_Snapshot(det[s][t], (None, None, t), w) for t, w in detect_times.items()] for s in sectors}
        def waiting_suffixes():
            q2, q1 = [], []
            for ground_wait in (False, True):
                paths = families[int(ground_wait)]
                suffixes = dict.fromkeys((p.probe, p.detector) for p in paths)
                for pulse, sector in suffixes:
                    seeds = [s._replace(state=pulse.apply(s.state, mu3, adjoint=True)) for s in q3[sector]]
                    times = wait_times if ground_wait else wait_times.keys() | wait_interior.keys()
                    frames = pilot_frames(_thin(seeds, t2_pilot_samples), times, 1, previous.get('wait'),
                                          backward=True, ground_wait=ground_wait)
                    for path in (p for p in paths if (p.probe, p.detector) == (pulse, sector)):
                        if not ground_wait:
                            q2.extend(s._replace(state=s.state if path.pump == paths[0].pump else flip(s.state, False),
                                                 path=path_names[path]) for s in weighted(frames, wait_interior))
                        q1.append((path, weighted(frames, wait_times)))
            return q1, q2

        # mu2 only acts after the adjoint waiting interval. Cache its input across orientations.
        q1, q2 = _reuse(cache, ('suffix', mu3.tobytes(), mu4.tobytes()), not previous, waiting_suffixes)
        wait_guide = fit(q2, 'wait_1_1') if wait_grid[-1] else None
        pump_samples = []
        if pump_grid[-1]:
            seeds = []
            for path, suffix in q1:
                for s in _thin(suffix, t2_pilot_samples):
                    x = path.wait.apply(s.state, mu2, adjoint=True)
                    seeds.append(s._replace(state=flip(x, False) if path.pump == BRA_UP else x, path=path_names[path]))
            pump_samples = weighted(pilot_frames(seeds, pump_interior, 0, previous.get('pump'),
                                                 backward=True), pump_interior)
        info['detector_times_fs'] = [t * step_fs for t in detect_times]
        # Final detector trajectories are themselves the t3 readout. Compress an
        # additional copy into cut weights only when a later forward pass consumes it.
        another_forward = previous and previous['info']['remaining_passes'] > 1
        detection = {s: fit(q3[s], f'detection_{s+1}_{s}') for s in sectors} if another_forward else {}
        return dict(detectors=det, pump=fit(pump_samples, 'pump_1_0'), wait=wait_guide,
                    detection=detection, info=info)

    if active:
        guides = build_observability(run_pass, observability=observability, dual_iters=dual_iters)
        packed = {}
        for sector in sectors:
            def pack():
                det = guides['detectors'][sector] if 'detectors' in guides else detector(sector, None, t3)
                return per_draw(lambda xs: comb_multi.prepare_bra_batch(
                    xs, prep['pair_mats'], prep['log_scales']), [det[t] for t in t3])
            packed[sector] = _reuse(cache, ('readout', sector, mu4.tobytes()), not dual_iters or observability != 'full', pack)
        frames = pump(t1, ranks, guides.get('pump'), observability != 'full')
        names = {p: k for k, p in active.items()}
        indices = {t: i for i, t in enumerate(t2)}
        for start in range(0, len(t1), t1_batch_size):
            delays = t1[start:start + t1_batch_size]
            width = min(len(t1), t1_batch_size)
            seeds = [frames[t] for t in delays + [delays[-1]] * (width - len(delays))]
            chunk = {}
            for path, t, state in prefixes(seeds, ranks, guides.get('wait'), key=start):
                values = per_draw(lambda bra, ket: comb_multi.detector_inner(bra, *ket, batched=width > 1),
                                  packed[path.detector], state)
                rows = values if width > 1 else values[..., None, :]
                chunk[names[path], indices[t]] = rows
            for (name, time_index), rows in jax.device_get(chunk).items():
                rows = rows[..., :len(delays), :]
                if not np.isfinite(rows).all():
                    raise FloatingPointError(f'Nonfinite {name} response at waiting time {t2[time_index] * step_fs:g} fs.')
                response[name][..., start:start + len(delays), time_index, :] = PATHWAYS[name].sign * rows
    result = (*(np.asarray(times, dtype=primal_arms[0].real.dtype) * step_fs for times in (t1, t2, t3)), response, w_ref)
    if return_info:
        info = guides['info'] if active else dict(passes=[], dual_iters=0, observability=observability)
        model = _reuse(cache, 'model_digest', True, lambda: provenance(h, bath, shifts, w_ref))
        return (*result, dict(info, model=model, targets=provenance(mu),
                              basis=basis, pathways=list(active)))
    return result


def isotropic_2des(hamiltonian, bath, dipole_vectors, n1, n2, n3, step_fs, *, polarization='parallel', **kwargs):
    """Fourth-moment SO(3) average for parallel, magic-angle or crossed pulses.

    With site_energy_shifts, average the orientations within each disorder draw.
    """
    vecs = np.asarray(dipole_vectors)
    if vecs.ndim != 2 or vecs.shape[1] != 3:
        raise ValueError(f'dipole_vectors must have shape (N, 3), got {vecs.shape}.')
    if polarization not in ('parallel', 'magic_angle', 'cross'):
        raise ValueError(f"polarization must be 'parallel', 'magic_angle', or 'cross', got {polarization!r}.")

    axes = ICOSAHEDRON_POLARIZATIONS.astype(np.result_type(vecs.real, 1.0), copy=False)
    if polarization == 'parallel':
        terms = [(1.0 / len(axes), vecs @ u) for u in axes]
    elif polarization == 'magic_angle':
        terms = [(1.0 / 9.0, (a, a, b, b)) for a in vecs.T for b in vecs.T]
    else:
        # Conditional on pump u, the transverse probe second moment is (I − uuᵀ)/2.
        terms = []
        for u in axes:
            v = (u == 0).astype(axes.dtype)
            pump = vecs @ u
            for direction in (v, np.cross(u, v)):
                probe = vecs @ direction
                terms.append((0.5 / len(axes), (pump, pump, probe, probe)))

    def _nonzero(dip):
        return (all(np.any(m != 0.0) for m in dip)
                if isinstance(dip, tuple) else bool(np.any(dip != 0.0)))

    active = [t for t in terms if _nonzero(t[1])] or terms[:1]
    cache = {}
    out_avg, orientations = None, []
    for weight, dip in active:
        t1, t2, t3, res, w_ref, *info = solve_2des(
            hamiltonian, bath, dip, n1, n2, n3, step_fs, _cache=cache, **kwargs,
        )
        if info:
            orientations.append(dict(weight=weight, **info[0]))
        if out_avg is None:
            out_avg = {k: weight * v for k, v in res.items()}
        else:
            for k in out_avg:
                out_avg[k] += weight * res[k]
    result = (t1, t2, t3, out_avg, w_ref)
    return (*result, dict(orientations=orientations)) if orientations else result


def spectrum_2des(t1, t3, responses, w_ref=0.0, *, pad_factor=4, gamma_fs=0.0):
    """Fourier transform the pump and probe axes of responses shaped (..., t1, t2, t3)."""
    dt1 = float(t1[1] - t1[0]) if len(t1) > 1 else (float(t3[1] - t3[0]) if len(t3) > 1 else 1.0)
    dt3 = float(t3[1] - t3[0]) if len(t3) > 1 else dt1
    n1, n3 = len(t1), len(t3)
    m1 = int(2 ** np.ceil(np.log2(max(2, n1 * pad_factor))))
    m3 = int(2 ** np.ceil(np.log2(max(2, n3 * pad_factor))))
    if not responses or not set(responses) <= PATHWAYS.keys():
        raise ValueError("Supply at least one named optical response from R1 through R6.")
    zero = np.zeros_like(next(iter(responses.values())))
    dtype = np.result_type(zero.real, 1.0)
    w1_win = np.ones(n1, dtype=dtype)
    w1_win[0] = 0.5
    w3_win = np.ones(n3, dtype=dtype)
    w3_win[0] = 0.5
    if gamma_fs > 0.0:
        w1_win *= np.exp(-t1 / gamma_fs)
        w3_win *= np.exp(-t3 / gamma_fs)
    r_reph = sum((v for k, v in responses.items() if PATHWAYS[k].pump == BRA_UP), zero)
    r_nr = sum((v for k, v in responses.items() if PATHWAYS[k].pump == KET_UP), zero)
    win = w1_win[:, None, None] * w3_win[None, None, :]
    s_reph = np.fft.fftshift(np.fft.ifft(np.fft.fft(r_reph * win, n=m1, axis=-3), n=m3, axis=-1) * (m3 * dt1 * dt3), axes=(-3, -1))
    s_nr = np.fft.fftshift(np.fft.ifft(np.fft.ifft(r_nr * win, n=m1, axis=-3), n=m3, axis=-1) * (m1 * m3 * dt1 * dt3), axes=(-3, -1))
    w1_cm = np.fft.fftshift(np.fft.fftfreq(m1, d=dt1)) * (2.0 * np.pi / bath_mod.CM_TO_RAD_FS) + w_ref
    w3_cm = np.fft.fftshift(np.fft.fftfreq(m3, d=dt3)) * (2.0 * np.pi / bath_mod.CM_TO_RAD_FS) + w_ref
    return w1_cm, w3_cm, (s_reph + s_nr).real, s_reph, s_nr


